// SPDX-License-Identifier: MIT
//! Reads prompts on the Neural Engine, through Core ML's public API and without crates.
//!
//! The GGUF becomes an ML Program that turns 512 embeddings into the keys and values of every
//! layer. They go into the Metal cache, and the GPU does the last token and writes the answer.
//! The Neural Engine computes in 16 bits, in fixed shapes. It likes images, so a row of
//! activations is [1, channels, 1, tokens] and a matrix is a 1x1 convolution. Splitting the
//! feed-forward layer into parts that fit its on-chip memory comes from torch-ane (MIT).
//! The file format is described in apple/coremltools: MIL.proto, Model.proto, StorageFormat.hpp.
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use super::*;
use crate::quant::{dequantize_row, f32_slice_to_f16_fast};

#[link(name = "CoreML", kind = "framework")]
unsafe extern "C" {}
unsafe extern "C" {
    fn dlsym(handle: Id, name: *const c_char) -> Id;
}

/// Tokens per block.
pub(super) const N: usize = PREFILL;
/// Earlier positions a block can look back on; one function in the Core ML file for each. Only two,
/// because macOS keeps the weights in memory once per function. Later positions are for the GPU.
const PASTS: [usize; 2] = [0, 1536];
/// From this many tokens on, each of them is faster than Metal. Every block takes the same time,
/// however few tokens are in it. shortcut: these and `SMALLEST` are measured on an M4 only, with
/// models of 0.5B to 1.2B; time both at the start if other chips turn out to differ.
pub(super) const WORTH_IT: [usize; 2] = [288, 448];
/// The GPU is faster for models with less than this in 16-bit weights, such as SmolLM2 135M.
const SMALLEST: u64 = 500_000_000;
/// Raise it when the graph changes, so that old files are not used.
const VERSION: u32 = 1;
/// Largest part of a feed-forward layer.
const FFN_PART: usize = 2048;
const BLOCKED: f32 = -4e4;

// ---- Protocol buffers ----

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A number.
fn num(field: u64, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(field << 3, &mut out);
    varint(v, &mut out);
    out
}

/// A string, a message or packed numbers.
fn sub(field: u64, body: impl AsRef<[u8]>) -> Vec<u8> {
    let (body, mut out) = (body.as_ref(), Vec::new());
    varint(field << 3 | 2, &mut out);
    varint(body.len() as u64, &mut out);
    out.extend_from_slice(body);
    out
}

fn entry(field: u64, key: &str, value: impl AsRef<[u8]>) -> Vec<u8> {
    sub(field, [sub(1, key), sub(2, value)].concat())
}

// ---- Values of an ML Program ----

type Shape = [usize; 4];
const BOOL: u64 = 1;
const STRING: u64 = 2;
const HALF: u64 = 10;
const INT: u64 = 23;

fn tensor_type(kind: u64, shape: &[usize]) -> Vec<u8> {
    let dims = shape.iter().flat_map(|&d| sub(3, sub(1, num(1, d as u64))));
    sub(1, [num(1, kind), num(2, shape.len() as u64)].concat().into_iter().chain(dims).collect::<Vec<_>>())
}

/// A constant; `field` is the member of `TensorValue` for its type.
fn constant(kind: u64, shape: &[usize], field: u64, values: Vec<u8>) -> Vec<u8> {
    [sub(2, tensor_type(kind, shape)), sub(3, sub(1, sub(field, sub(1, values))))].concat()
}
fn text(s: &str) -> Vec<u8> {
    constant(STRING, &[], 4, s.into())
}
fn flag(b: bool) -> Vec<u8> {
    constant(BOOL, &[], 3, vec![b as u8])
}
fn half(v: f32) -> Vec<u8> {
    constant(HALF, &[], 7, crate::quant::f32_to_f16(v).to_le_bytes().into())
}
fn packed(v: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    v.iter().for_each(|&x| varint(x as u64, &mut out));
    out
}
fn int(v: i64) -> Vec<u8> {
    constant(INT, &[], 2, packed(&[v]))
}
fn ints(v: &[i64]) -> Vec<u8> {
    constant(INT, &[v.len()], 2, packed(v))
}

/// A tensor in the graph.
#[derive(Clone)]
struct T {
    name: String,
    shape: Shape,
}

enum Arg<'a> {
    T(&'a T),
    Many(Vec<&'a T>),
    Const(Vec<u8>),
}
use Arg::{Const, Many};

/// `weight.bin`: a header, then every blob with its own header, all on multiples of 64 bytes.
struct Weights {
    file: BufWriter<File>,
    at: u64,
    places: HashMap<String, u64>,
}

impl Weights {
    fn create(path: &Path) -> std::io::Result<Self> {
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        file.write_all(&[0; 64])?;
        Ok(Self { file, at: 64, places: HashMap::new() })
    }

    fn add(&mut self, key: &str, data: &[f32]) -> std::io::Result<()> {
        let mut halves = vec![0u16; data.len()];
        f32_slice_to_f16_fast(data, &mut halves);
        let mut head = [0u8; 64];
        head[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        head[4..8].copy_from_slice(&1u32.to_le_bytes()); // 16-bit float
        head[8..16].copy_from_slice(&(halves.len() as u64 * 2).to_le_bytes());
        head[16..24].copy_from_slice(&(self.at + 64).to_le_bytes());
        self.file.write_all(&head)?;
        self.file.write_all(unsafe { std::slice::from_raw_parts(halves.as_ptr().cast(), halves.len() * 2) })?;
        let end = halves.len() * 2;
        self.file.write_all(&[0; 64][..end.next_multiple_of(64) - end])?;
        self.places.insert(key.into(), self.at);
        self.at += 64 + end.next_multiple_of(64) as u64;
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&(self.places.len() as u32).to_le_bytes())?;
        self.file.write_all(&2u32.to_le_bytes())?;
        self.file.into_inner()?.sync_all()
    }
}

/// One function of the program.
struct Graph<'a> {
    m: &'a HostModel,
    weights: &'a mut Weights,
    ops: Vec<u8>,
    count: usize,
}

type Made = Result<T, String>;

impl Graph<'_> {
    fn push(&mut self, kind: &str, args: &[(&str, Arg)], names: &[String], shape: Shape) {
        let bind = |t: &T| sub(1, sub(1, &t.name));
        let mut op = sub(1, kind);
        for (key, a) in args {
            op.extend(entry(2, key, match a {
                Arg::T(t) => bind(t),
                Many(ts) => ts.iter().flat_map(|t| bind(t)).collect(),
                Const(v) => sub(1, sub(2, v)),
            }));
        }
        for n in names {
            op.extend(sub(3, [sub(1, n), sub(2, tensor_type(HALF, &shape))].concat()));
        }
        op.extend(entry(5, "name", text(&names[0])));
        self.ops.extend(sub(3, op));
    }
    fn name(&mut self) -> String {
        self.count += 1;
        format!("t{}", self.count)
    }
    fn op(&mut self, kind: &str, args: &[(&str, Arg)], shape: Shape) -> T {
        let name = self.name();
        self.push(kind, args, std::slice::from_ref(&name), shape);
        T { name, shape }
    }
    fn unary(&mut self, kind: &str, x: &T) -> T {
        self.op(kind, &[("x", Arg::T(x))], x.shape)
    }
    fn bin(&mut self, kind: &str, x: &T, y: &T) -> T {
        self.op(kind, &[("x", Arg::T(x)), ("y", Arg::T(y))], std::array::from_fn(|i| x.shape[i].max(y.shape[i])))
    }
    fn by(&mut self, kind: &str, x: &T, y: f32) -> T {
        self.op(kind, &[("x", Arg::T(x)), ("y", Const(half(y)))], x.shape)
    }
    fn reshape(&mut self, x: &T, shape: Shape) -> T {
        self.op("reshape", &[("x", Arg::T(x)), ("shape", Const(ints(&shape.map(|d| d as i64))))], shape)
    }
    /// Swaps the last two dimensions.
    fn flip(&mut self, x: &T) -> T {
        let [a, b, c, d] = x.shape;
        self.op("transpose", &[("x", Arg::T(x)), ("perm", Const(ints(&[0, 1, 3, 2])))], [a, b, d, c])
    }
    fn concat(&mut self, xs: Vec<&T>, axis: usize) -> T {
        let mut shape = xs[0].shape;
        shape[axis] = xs.iter().map(|x| x.shape[axis]).sum();
        self.op("concat", &[("values", Many(xs)), ("axis", Const(int(axis as i64))), ("interleave", Const(flag(false)))], shape)
    }
    fn matmul(&mut self, x: &T, y: &T, flip_y: bool) -> T {
        let last = if flip_y { y.shape[2] } else { y.shape[3] };
        let args = [("x", Arg::T(x)), ("y", Arg::T(y)), ("transpose_x", Const(flag(false))), ("transpose_y", Const(flag(flip_y)))];
        self.op("matmul", &args, [x.shape[0], x.shape[1], x.shape[2], last])
    }
    fn reduce(&mut self, kind: &str, x: &T, axis: usize) -> T {
        let mut shape = x.shape;
        shape[axis] = 1;
        self.op(kind, &[("x", Arg::T(x)), ("axes", Const(ints(&[axis as i64]))), ("keep_dims", Const(flag(true)))], shape)
    }

    /// A weight from the file; every function shares the same copy.
    fn weight(&mut self, key: &str, shape: Shape, data: impl FnOnce() -> Vec<f32>) -> Made {
        if !self.weights.places.contains_key(key) {
            self.weights.add(key, &data()).map_err(|e| format!("cannot write the weights: {e}"))?;
        }
        let blob = sub(5, [sub(1, "@model_path/weights/weight.bin"), num(2, self.weights.places[key])].concat());
        let name = self.name();
        let mut op = [sub(1, "const"), sub(3, [sub(1, &name), sub(2, tensor_type(HALF, &shape))].concat())].concat();
        op.extend(entry(5, "name", text(&name)));
        op.extend(entry(5, "val", [sub(2, tensor_type(HALF, &shape)), blob].concat()));
        self.ops.extend(sub(3, op));
        Ok(T { name, shape })
    }
    fn conv(&mut self, x: &T, w: &T) -> T {
        let args = [
            ("x", Arg::T(x)),
            ("weight", Arg::T(w)),
            ("strides", Const(ints(&[1, 1]))),
            ("pad_type", Const(text("valid"))),
            ("pad", Const(ints(&[0; 4]))),
            ("dilations", Const(ints(&[1, 1]))),
            ("groups", Const(int(1))),
        ];
        self.op("conv", &args, [1, w.shape[0], 1, x.shape[3]])
    }
    fn matrix(&mut self, x: &T, t: &TensorInfo, bias: Option<&TensorInfo>) -> Made {
        let m = self.m;
        let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = self.weight(&t.name, [n, k, 1, 1], || floats(&m.gguf, t))?;
        let y = self.conv(x, &w);
        let Some(b) = bias else { return Ok(y) };
        let b = self.weight(&b.name, [1, n, 1, 1], || floats(&m.gguf, b))?;
        Ok(self.bin("add", &y, &b))
    }

    /// RMSNorm. Divides by the largest value first, because squares would not fit in 16 bits.
    fn norm(&mut self, x: &T, w: &TensorInfo, axis: usize) -> Made {
        let m = self.m;
        let top = self.unary("abs", x);
        let top = self.reduce("reduce_max", &top, axis);
        let scale = self.op("inverse", &[("x", Arg::T(&top)), ("epsilon", Const(half(1e-4)))], top.shape);
        let y = self.bin("mul", x, &scale);
        // `square` and not `mul`: the Neural Engine of the M4 returns twice (a * c) * (a * c).
        let sq = self.unary("square", &y);
        let mean = self.reduce("reduce_mean", &sq, axis);
        let eps = self.by("mul", &scale, m.cfg.rms_eps.sqrt());
        let eps = self.unary("square", &eps);
        let sum = self.bin("add", &mean, &eps);
        let r = self.op("rsqrt", &[("x", Arg::T(&sum)), ("epsilon", Const(half(1e-7)))], sum.shape);
        let y = self.bin("mul", &y, &r);
        let mut shape = [1; 4];
        shape[axis] = x.shape[axis];
        let w = self.weight(&w.name, shape, || floats(&m.gguf, w))?;
        Ok(self.bin("mul", &y, &w))
    }

    /// Rotates [1, heads, tokens, size]. The result always has the halves of the pairs apart.
    fn rotate(&mut self, x: &T, cos: &T, sin: &T) -> T {
        let [_, h, n, hd] = x.shape;
        let mut x = x.clone();
        if self.m.cfg.rope_mode == 1 {
            let y = self.reshape(&x, [h, n, hd / 2, 2]);
            let y = self.flip(&y);
            x = self.reshape(&y, [1, h, n, hd]);
        }
        let names = [self.name(), self.name()];
        let shape = [1, h, n, hd / 2];
        self.push("split", &[("x", Arg::T(&x)), ("num_splits", Const(int(2))), ("axis", Const(int(3)))], &names, shape);
        let [a, b] = names.map(|name| T { name, shape });
        let (ac, bs, a_s, bc) = (self.bin("mul", &a, cos), self.bin("mul", &b, sin), self.bin("mul", &a, sin), self.bin("mul", &b, cos));
        let (l, r) = (self.bin("sub", &ac, &bs), self.bin("add", &a_s, &bc));
        self.concat(vec![&l, &r], 3)
    }

    fn swiglu(&mut self, x: &T, gate: &TensorInfo, up: &TensorInfo, down: &TensorInfo) -> Made {
        let m = self.m;
        let (dim, ffn) = (m.cfg.dim, m.cfg.ffn_dim);
        let rows = |t: &TensorInfo, from: usize, n: usize| {
            let row = t.ggml_type.row_bytes(dim);
            let mut v = vec![0.0; n * dim];
            for (i, o) in v.chunks_exact_mut(dim).enumerate() {
                dequantize_row(t.ggml_type, &m.gguf.tensor_bytes(t)[(from + i) * row..][..row], o);
            }
            v
        };
        let mut all = None;
        let mut total: Option<T> = None;
        for from in (0..ffn).step_by(FFN_PART) {
            let n = FFN_PART.min(ffn - from);
            let key = |t: &TensorInfo| format!("{}/{from}", t.name);
            let g = self.weight(&key(gate), [n, dim, 1, 1], || rows(gate, from, n))?;
            let u = self.weight(&key(up), [n, dim, 1, 1], || rows(up, from, n))?;
            let d = self.weight(&key(down), [dim, n, 1, 1], || {
                let all: &Vec<f32> = all.get_or_insert_with(|| floats(&m.gguf, down));
                all.chunks_exact(ffn).flat_map(|r| &r[from..from + n]).copied().collect()
            })?;
            // SiLU as x/2 * (1 + tanh(x/2)): the engine's own `silu` is twice as far off.
            let g = self.conv(x, &g);
            let g = self.by("mul", &g, 0.5);
            let t = self.unary("tanh", &g);
            let t = self.by("add", &t, 1.0);
            let g = self.bin("mul", &g, &t);
            let u = self.conv(x, &u);
            let y = self.bin("mul", &g, &u);
            let y = self.conv(&y, &d);
            total = Some(match total {
                Some(t) => self.bin("add", &t, &y),
                None => y,
            });
        }
        Ok(total.unwrap())
    }

    /// The whole model up to the last layer's keys and values.
    fn build(&mut self, past: usize) -> Result<(), String> {
        let m = self.m;
        let c = &m.cfg;
        let (hd, kv, group) = (c.head_dim, c.n_kv_heads, c.n_heads / c.n_kv_heads);
        let input = |name: String, shape| T { name, shape };
        let mut x = input("x".into(), [1, c.dim, 1, N]);
        let (cos, sin) = (input("cos".into(), [1, 1, N, hd / 2]), input("sin".into(), [1, 1, N, hd / 2]));
        let mut mask = input("mask".into(), [1, 1, N, past + N]);
        if group > 1 {
            mask = self.concat(vec![&mask; group], 2);
        }
        for (i, l) in m.layers.iter().enumerate() {
            let Ffn::Dense { gate, up, down } = &l.ffn else { return Err("mixture-of-experts models are not supported".into()) };
            let h = self.norm(&x, &l.attn_norm, 1)?;
            let heads = |g: &mut Self, w, bias: &Option<TensorInfo>, norm: &Option<TensorInfo>, n| -> Made {
                let y = g.matrix(&h, w, bias.as_ref())?;
                let y = g.reshape(&y, [1, n, hd, N]);
                let y = g.flip(&y);
                norm.as_ref().map_or(Ok(y.clone()), |w| g.norm(&y, w, 3))
            };
            let k = heads(self, &l.k, &l.k_bias, &l.k_norm, kv)?;
            let mut k = self.rotate(&k, &cos, &sin);
            let mut v = heads(self, &l.v, &l.v_bias, &None, kv)?;
            for (t, name) in [(&k, "k"), (&v, "v")] {
                self.push("identity", &[("x", Arg::T(t))], &[format!("{name}{i}")], t.shape);
            }
            if i + 1 == m.layers.len() {
                break;
            }
            if past > 0 {
                let old = |n: &str| input(format!("past_{n}{i}"), [1, kv, past, hd]);
                k = self.concat(vec![&old("k"), &k], 2);
                v = self.concat(vec![&old("v"), &v], 2);
            }
            let q = heads(self, &l.q, &l.q_bias, &l.q_norm, c.n_heads)?;
            let q = self.rotate(&q, &cos, &sin);
            let q = self.by("mul", &q, c.attn_scale);
            // Heads that share keys and values go below each other.
            let q = self.reshape(&q, [1, kv, group * N, hd]);
            let a = self.matmul(&q, &k, true);
            let a = self.bin("add", &a, &mask);
            let a = self.op("softmax", &[("x", Arg::T(&a)), ("axis", Const(int(-1)))], a.shape);
            let a = self.matmul(&a, &v, false);
            let a = self.reshape(&a, [1, c.n_heads, N, hd]);
            let a = self.flip(&a);
            let a = self.reshape(&a, [1, c.n_heads * hd, 1, N]);
            let a = self.matrix(&a, &l.o, None)?;
            x = self.bin("add", &x, &a);
            let h = self.norm(&x, &l.ffn_norm, 1)?;
            let y = self.swiglu(&h, gate, up, down)?;
            x = self.bin("add", &x, &y);
        }
        Ok(())
    }
}

/// Names and shapes of a function's inputs; keys and values of earlier positions come last.
fn inputs(m: &HostModel, past: usize) -> Vec<(String, Shape)> {
    let c = &m.cfg;
    let rope = [1, 1, N, c.head_dim / 2];
    let mut all = vec![
        ("x".into(), [1, c.dim, 1, N]),
        ("cos".into(), rope),
        ("sin".into(), rope),
        ("mask".into(), [1, 1, N, past + N]),
    ];
    if past > 0 {
        // The last layer only makes keys and values, so it needs no earlier ones.
        all.extend(cache_names(c.n_layers - 1).map(|n| (format!("past_{n}"), [1, c.n_kv_heads, past, c.head_dim])));
    }
    all
}

/// In the order of `MetalModel::caches`.
fn cache_names(layers: usize) -> impl Iterator<Item = String> {
    (0..layers).flat_map(|l| [format!("k{l}"), format!("v{l}")])
}

fn function_name(past: usize) -> String {
    format!("after{past}")
}

/// Writes the model as an `.mlpackage`.
fn write_package(m: &HostModel, dir: &Path) -> Result<(), String> {
    let data = dir.join("Data/com.apple.CoreML");
    let fail = |e: std::io::Error| format!("cannot write {}: {e}", dir.display());
    fs::create_dir_all(data.join("weights")).map_err(fail)?;
    let mut weights = Weights::create(&data.join("weights/weight.bin")).map_err(fail)?;
    let c = &m.cfg;
    let kv: Vec<_> = cache_names(c.n_layers).map(|n| (n, [1, c.n_kv_heads, N, c.head_dim])).collect();
    let (mut program, mut description) = (num(1, 1), Vec::new());
    for past in PASTS {
        let ins = inputs(m, past);
        let mut g = Graph { m, weights: &mut weights, ops: Vec::new(), count: 0 };
        g.build(past)?;
        let mut block: Vec<u8> = kv.iter().flat_map(|(n, _)| sub(2, n)).collect();
        block.extend(g.ops);
        let mut function: Vec<u8> = ins.iter().flat_map(|(n, s)| sub(1, [sub(1, n), sub(2, tensor_type(HALF, s))].concat())).collect();
        function.extend(sub(2, "CoreML8"));
        function.extend(entry(3, "CoreML8", block));
        program.extend(entry(2, &function_name(past), function));

        let feature = |field, (n, s): &(String, Shape)| {
            let array = [sub(1, packed(&s.map(|d| d as i64))), num(2, HALF_ARRAY as u64)].concat();
            sub(field, [sub(1, n), sub(3, sub(5, array))].concat())
        };
        let mut f = sub(1, function_name(past));
        f.extend(ins.iter().flat_map(|i| feature(2, i)));
        f.extend(kv.iter().flat_map(|o| feature(3, o)));
        description.extend(sub(20, f));
    }
    weights.finish().map_err(fail)?;
    description.extend(sub(21, function_name(0)));
    let model = [num(1, 9), sub(2, description), sub(502, program)].concat();
    fs::write(data.join("model.mlmodel"), model).map_err(fail)?;
    let item = |id: &str, name: &str| {
        format!(r#""{id}":{{"author":"com.apple.CoreML","description":"{name}","name":"{name}","path":"com.apple.CoreML/{name}"}}"#)
    };
    let id = "62727574-616C-4C4D-8000-000000000001";
    let manifest = format!(
        r#"{{"fileFormatVersion":"1.0.0","itemInfoEntries":{{{},{}}},"rootModelIdentifier":"{id}"}}"#,
        item(id, "model.mlmodel"),
        item("62727574-616C-4C4D-8000-000000000002", "weights")
    );
    fs::write(dir.join("Manifest.json"), manifest).map_err(fail)
}

// ---- Core ML ----

const HALF_ARRAY: isize = 65552;

fn url(path: &Path) -> Id {
    msg![Id; class(c"NSURL"), "fileURLWithPath:"; ns_string(&path.to_string_lossy()) => Id]
}

fn numbers(v: &[usize]) -> Id {
    let a = msg![Id; class(c"NSMutableArray"), "array"];
    for &x in v {
        msg![(); a, "addObject:"; msg![Id; class(c"NSNumber"), "numberWithUnsignedInteger:"; x => usize] => Id];
    }
    a
}

/// Whether Core ML can use a Neural Engine here, and if not, why.
fn check_engine() -> Result<(), String> {
    const ANYWHERE: Id = -2isize as Id;
    let devices = unsafe { dlsym(ANYWHERE, c"MLAllComputeDevices".as_ptr()) };
    let config = msg![Id; msg![Id; class(c"MLModelConfiguration"), "new"], "autorelease"];
    let sel = unsafe { sel_registerName(c"setFunctionName:".as_ptr()) };
    if devices.is_null() || !msg![bool; config, "respondsToSelector:"; sel => Id] {
        return Err("needs macOS 15 or newer".into());
    }
    let devices: extern "C" fn() -> Id = unsafe { std::mem::transmute(devices) };
    let all = devices();
    let engine = class(c"MLNeuralEngineComputeDevice");
    let found = (0..msg![usize; all, "count"]).any(|i| {
        let d = msg![Id; all, "objectAtIndex:"; i => usize];
        msg![bool; d, "isKindOfClass:"; engine => Id]
    });
    if found { Ok(()) } else { Err("this Mac has no Neural Engine that Core ML can use".into()) }
}

fn free_disk(dir: &Path) -> u64 {
    let files = msg![Id; class(c"NSFileManager"), "defaultManager"];
    let d = msg![Id; files, "attributesOfFileSystemForPath:error:"; ns_string(&dir.to_string_lossy()) => Id, NIL => Id];
    let n = msg![Id; d, "objectForKey:"; ns_string("NSFileSystemFreeSize") => Id];
    if n.is_null() { 0 } else { msg![u64; n, "unsignedLongLongValue"] }
}

/// An `MLMultiArray` of halves, [1, channels, rows, row size].
struct Halves {
    id: Id,
    ptr: *mut u16,
    /// Core ML may leave room between rows.
    step: [usize; 2],
    len: usize,
}

impl Halves {
    fn new(shape: Shape) -> Result<Self, String> {
        let mut err = NIL;
        let raw = msg![Id; class(c"MLMultiArray"), "alloc"];
        let a = msg![Id; raw, "initWithShape:dataType:error:"; numbers(&shape) => Id, HALF_ARRAY => isize, &mut err => *mut Id];
        if a.is_null() { Err(error_text(err)) } else { Ok(Self::of(a)) }
    }
    fn of(id: Id) -> Self {
        let at = |a: Id, i: usize| msg![usize; msg![Id; a, "objectAtIndex:"; i => usize], "unsignedIntegerValue"];
        let (shape, steps) = (msg![Id; id, "shape"], msg![Id; id, "strides"]);
        Self { id, ptr: msg![*mut u16; id, "dataPointer"], step: [at(steps, 1), at(steps, 2)], len: at(shape, 3) }
    }
    #[allow(clippy::mut_from_ref)]
    /// Callers stay inside the shape, and only touch it while no prediction is running.
    fn row(&self, channel: usize, row: usize) -> &mut [u16] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(channel * self.step[0] + row * self.step[1]), self.len) }
    }
}

/// One function, ready to run.
struct Part {
    past: usize,
    model: Id,
    /// The input arrays by name, as Core ML wants them.
    features: Id,
    inputs: Vec<Halves>,
}

impl Part {
    fn load(m: &HostModel, file: &Path, past: usize) -> Result<Self, String> {
        const CPU_AND_NEURAL_ENGINE: isize = 3;
        let _pool = Pool::new();
        let config = msg![Id; msg![Id; class(c"MLModelConfiguration"), "new"], "autorelease"];
        msg![(); config, "setComputeUnits:"; CPU_AND_NEURAL_ENGINE => isize];
        msg![(); config, "setFunctionName:"; ns_string(&function_name(past)) => Id];
        let mut err = NIL;
        let model = msg![Id; class(c"MLModel"), "modelWithContentsOfURL:configuration:error:"; url(file) => Id, config => Id, &mut err => *mut Id];
        if model.is_null() {
            return Err(error_text(err));
        }
        let values = msg![Id; class(c"NSMutableDictionary"), "dictionary"];
        let mut arrays = Vec::new();
        for (name, shape) in inputs(m, past) {
            let a = Halves::new(shape)?;
            let v = msg![Id; class(c"MLFeatureValue"), "featureValueWithMultiArray:"; a.id => Id];
            msg![(); values, "setObject:forKey:"; v => Id, ns_string(&name) => Id];
            msg![(); a.id, "release"];
            arrays.push(a);
        }
        let raw = msg![Id; class(c"MLDictionaryFeatureProvider"), "alloc"];
        let features = msg![Id; raw, "initWithDictionary:error:"; values => Id, &mut err => *mut Id];
        if features.is_null() {
            return Err(error_text(err));
        }
        Ok(Self { past, model: msg![Id; model, "retain"], features, inputs: arrays })
    }

    /// Autoreleased outputs.
    fn predict(&self) -> Result<Id, String> {
        let mut err = NIL;
        let out = msg![Id; self.model, "predictionFromFeatures:error:"; self.features => Id, &mut err => *mut Id];
        if out.is_null() { Err(error_text(err)) } else { Ok(out) }
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        unsafe {
            objc_release(self.model);
            objc_release(self.features);
        }
    }
}

pub struct Reader(Vec<Part>);
// Core ML objects may move between threads; only one uses them at a time.
unsafe impl Send for Reader {}

impl Reader {
    fn load(m: &HostModel, file: &Path) -> Result<Self, String> {
        let mut parts = Vec::new();
        for (i, past) in PASTS.into_iter().enumerate() {
            if i > 0 && m.cfg.max_seq_len <= N + WORTH_IT[i] {
                break;
            }
            let part = Part::load(m, file, past)?;
            let _pool = Pool::new();
            part.predict()?; // the first run is slower
            parts.push(part);
        }
        Ok(Self(parts))
    }

    /// Puts the keys and values of `tokens`, which start at `pos`, in the cache. Row `first(head)`
    /// of a buffer in `caches` is position 0 of that head. False if the GPU is faster.
    pub(super) fn read(&self, m: &HostModel, tokens: &[u32], pos: usize, caches: &[&Buf], first: impl Fn(usize) -> usize) -> Result<bool, String> {
        let Some(i) = self.0.iter().position(|p| p.past >= pos).filter(|&i| tokens.len() >= WORTH_IT[i]) else { return Ok(false) };
        let part = &self.0[i];
        let _pool = Pool::new();
        let (n, dim, hd, past) = (tokens.len(), m.cfg.dim, m.cfg.head_dim, part.past);
        let half = crate::quant::f32_to_f16;
        let [x, cos, sin, mask, old @ ..] = &part.inputs[..] else { unreachable!() };

        let mut rows = vec![0.0; n * dim];
        m.embed(tokens, &mut rows)?;
        for c in 0..dim {
            x.row(c, 0)[..n].iter_mut().enumerate().for_each(|(t, o)| *o = half(rows[t * dim + c]));
        }
        let mut rope = vec![0.0; n * hd];
        m.rope_table(pos, n, &mut rope);
        for (t, r) in rope.chunks_exact(hd).enumerate() {
            for (i, cs) in r.chunks_exact(2).enumerate() {
                cos.row(0, t)[i] = half(cs[0]);
                sin.row(0, t)[i] = half(cs[1]);
            }
        }
        for t in 0..N {
            let row = mask.row(0, t);
            row.fill(half(BLOCKED));
            row[..pos].fill(0);
            row[past..=past + t].fill(0);
        }
        // Keys of models that rotate neighbours have the halves of each pair next to each other.
        let paired = |i: usize| m.cfg.rope_mode == 1 && i % 2 == 0;
        for (i, (to, from)) in old.iter().zip(caches).enumerate() {
            for (h, p) in (0..m.cfg.n_kv_heads).flat_map(|h| (0..pos).map(move |p| (h, p))) {
                let (to, from) = (to.row(h, p), &from.slice::<u16>()[(first(h) + p) * hd..][..hd]);
                if paired(i) {
                    let (a, b) = to.split_at_mut(hd / 2);
                    a.iter_mut().zip(b).zip(from.chunks_exact(2)).for_each(|((a, b), f)| (*a, *b) = (f[0], f[1]));
                } else {
                    to.copy_from_slice(from);
                }
            }
        }

        let out = part.predict()?;
        let made: Vec<Halves> = cache_names(m.cfg.n_layers)
            .map(|name| Halves::of(msg![Id; msg![Id; out, "featureValueForName:"; ns_string(&name) => Id], "multiArrayValue"]))
            .collect();
        // Too large for 16 bits somewhere: it always reaches the last layer.
        let broken = |v: &u16| v & 0x7c00 == 0x7c00;
        if made[made.len() - 2..].iter().any(|a| (0..m.cfg.n_kv_heads).any(|h| (0..n).any(|t| a.row(h, t).iter().any(broken)))) {
            return Err("this model needs more than 16 bits".into());
        }
        for (i, (from, to)) in made.iter().zip(caches).enumerate() {
            for (h, t) in (0..m.cfg.n_kv_heads).flat_map(|h| (0..n).map(move |t| (h, t))) {
                let (from, to) = (from.row(h, t), &mut to.slice::<u16>()[(first(h) + pos + t) * hd..][..hd]);
                if paired(i) {
                    let (a, b) = from.split_at(hd / 2);
                    a.iter().zip(b).zip(to.chunks_exact_mut(2)).for_each(|((a, b), o)| (o[0], o[1]) = (*a, *b));
                } else {
                    to.copy_from_slice(from);
                }
            }
        }
        Ok(true)
    }
}

/// Size of the weights in 16 bits.
fn halves(m: &HostModel) -> u64 {
    m.layers.iter().flat_map(|l| l.mats()).map(|t| 2 * t.dims.iter().product::<u64>()).sum()
}

/// One program at a time converts or loads: Core ML fails when two load a new model together. The
/// lock goes when the program stops, however that happens.
fn lock(dir: &Path) -> Result<File, String> {
    let open = || {
        fs::create_dir_all(dir)?;
        let f = File::create(dir.join("lock"))?;
        f.lock()?;
        Ok(f)
    };
    open().map_err(|e: std::io::Error| format!("cannot use {}: {e}", dir.display()))
}

/// Converts and compiles the model into `file`.
fn convert(m: &HostModel, file: &Path) -> Result<(), String> {
    let dir = file.parent().unwrap();
    // The compiled model, and what macOS keeps for every function.
    let need = (1 + PASTS.len() as u64) * halves(m) + (2 << 30);
    if free_disk(dir) < need {
        return Err(format!("converting this model needs {:.1} GiB of free disk space", need as f64 / GIB));
    }
    let package = dir.join("new.mlpackage");
    let _ = fs::remove_dir_all(&package); // of a conversion that was interrupted
    let _pool = Pool::new();
    let made = write_package(m, &package).and_then(|()| {
        let mut err = NIL;
        let made = msg![Id; class(c"MLModel"), "compileModelAtURL:error:"; url(&package) => Id, &mut err => *mut Id];
        if made.is_null() {
            return Err(error_text(err));
        }
        let made = unsafe { CStr::from_ptr(msg![*const c_char; made, "fileSystemRepresentation"]) }.to_string_lossy().into_owned();
        fs::rename(&made, file).map_err(|e| {
            let _ = fs::remove_dir_all(&made);
            format!("cannot write {}: {e}", file.display())
        })
    });
    let _ = fs::remove_dir_all(&package);
    made
}

/// The Neural Engine's side of a `MetalModel`.
pub struct Ane {
    reader: Option<Reader>,
    job: Option<JoinHandle<Option<Reader>>>,
}

impl Ane {
    /// Gets the model ready in the background.
    pub fn start(m: &HostModel) -> Result<Self, String> {
        let _pool = Pool::new();
        check_engine()?;
        if m.is_moe() {
            return Err("mixture-of-experts models are not supported".into());
        }
        if halves(m) < SMALLEST {
            return Err("this model is so small that the GPU is faster".into());
        }
        let need = PASTS.len() as u64 * halves(m) + (1 << 30);
        if get_system_ram_bytes().0 < need {
            return Err(format!("this model needs {:.1} GiB of free memory on the Neural Engine", need as f64 / GIB));
        }
        let home = std::env::var_os("HOME").ok_or("HOME is not set")?;
        let id = crate::kvfile::fingerprint(&m.gguf.path).map_err(|e| e.to_string())?;
        let file = PathBuf::from(home).join(format!("Library/Caches/brutal-llm/ane/{id:016x}-v{VERSION}.mlmodelc"));
        if !file.exists() {
            eprintln!("[ane] converting the model for the Neural Engine; until that is done the GPU reads the prompts");
        }
        let (path, ctx) = (m.gguf.path.to_string_lossy().into_owned(), m.cfg.max_seq_len);
        let prepare = move || {
            let m = HostModel::open(&path, ctx)?;
            let _lock = lock(file.parent().unwrap())?;
            if !file.exists() {
                convert(&m, &file)?;
            }
            let t0 = Instant::now();
            let reader = Reader::load(&m, &file)?;
            eprintln!("[ane] ready, loaded in {:.1} s", dur_s(t0.elapsed()));
            Ok(reader)
        };
        let report = |e: String| eprintln!("[ane] {e}; the GPU reads the prompts");
        Ok(Self { reader: None, job: Some(std::thread::spawn(move || prepare().map_err(report).ok())) })
    }

    /// The reader, once it is there. The GPU is faster than waiting for it.
    pub fn reader(&mut self) -> Option<&Reader> {
        if self.job.as_ref().is_some_and(|j| j.is_finished()) {
            self.reader = self.job.take()?.join().ok().flatten();
        }
        self.reader.as_ref()
    }

    pub fn give_up(&mut self, why: &str) {
        eprintln!("[ane] {why}; the GPU reads the prompts");
        self.reader = None;
    }
}

impl Drop for Ane {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            if !job.is_finished() {
                eprintln!("[ane] finishing the conversion for the next time (Ctrl-C to skip)");
            }
            let _ = job.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_and_messages_follow_the_file_format() {
        assert_eq!(sub(2, num(1, 300)), [0x12, 3, 0x08, 0xAC, 0x02]);
        assert_eq!(packed(&[-1]).len(), 10, "negative numbers take ten bytes");
        let path = std::env::temp_dir().join(format!("brutal-ane-{}.bin", std::process::id()));
        let mut w = Weights::create(&path).unwrap();
        w.add("a", &[1.0; 33]).unwrap();
        w.add("b", &[-2.0; 32]).unwrap();
        assert_eq!((w.places["a"], w.places["b"]), (64, 256));
        w.finish().unwrap();
        let b = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let word = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        assert_eq!((word(0), b.len()), (2 << 32 | 2, 384));
        assert_eq!((word(256), word(264), word(272)), (1 << 32 | 0xDEAD_BEEF, 64, 320));
        assert_eq!(b[320..322], 0xC000u16.to_le_bytes());
    }

    /// Reads the same 2048 tokens on the GPU and on the Neural Engine, and compares time, keys,
    /// values and the next token. Skips on a machine without a Neural Engine.
    /// `BRUTAL_TEST_MODEL=model.gguf cargo test --release neural -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a model file"]
    fn neural_engine_agrees_with_metal() {
        if let Err(e) = check_engine() {
            return eprintln!("skipped: {e}");
        }
        let path = std::env::var("BRUTAL_TEST_MODEL").unwrap();
        let opts = LoadOptions { max_ctx: 2048, slots: 2, ..Default::default() };
        let mut m = MetalModel::load(HostModel::open(&path, 2048).unwrap(), &opts).unwrap();
        m.use_slot(1);
        let text = include_str!("../README.md");
        let mut tokens = m.tokenizer().encode(text, None);
        tokens.truncate(2040);
        let read = |m: &mut MetalModel, size: usize| {
            m.reset_cache().unwrap();
            let mut stats = RunStats::default();
            tokens.chunks(size).map(|part| {
                let t0 = Instant::now();
                let next = m.forward_tokens(part, false, false, &mut stats).unwrap().0.unwrap();
                (dur_s(t0.elapsed()) * 1e3, next)
            }).collect::<Vec<_>>()
        };
        read(&mut m, 512);
        let gpu = read(&mut m, 512);
        let kv = m.save_kv(tokens.len()).unwrap();
        m.use_ane().unwrap();
        while m.ane.as_mut().unwrap().reader().is_none() {
            assert!(m.ane.as_ref().unwrap().job.is_some(), "no reader");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        // (kept, total): only a short start of a long prompt is read again.
        assert_eq!([(4, 2000), (4, 200), (600, 2000), (1990, 2000)].map(|(k, t)| m.rather_restart(k, t)), [true, false, false, false]);
        read(&mut m, 512);
        let ane = read(&mut m, 512);
        assert!(m.ane.as_ref().unwrap().reader.is_some(), "it gave up");
        for (g, a) in gpu.iter().zip(&ane) {
            eprintln!("GPU {:.0} ms, Neural Engine {:.0} ms, same next token: {}", g.0, a.0, g.1 == a.1);
        }
        let got = m.save_kv(tokens.len()).unwrap();
        assert!(kv != got, "the Neural Engine did nothing");
        let values = |b: &[u8]| b.chunks_exact(2).map(|b| crate::quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect::<Vec<_>>();
        let part = kv.len() / m.m.cfg.n_layers / 2;
        let mut worst = 0.0f64;
        for (a, b) in kv.chunks_exact(part).zip(got.chunks_exact(part)) {
            let (a, b) = (values(a), values(b));
            let far: f64 = a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum();
            worst = worst.max((far / a.iter().map(|a| a * a).sum::<f64>()).sqrt());
        }
        eprintln!("largest difference in keys or values: {:.1}%", worst * 100.0);
        assert!(worst < 0.1);
    }
}
