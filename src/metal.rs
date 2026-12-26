//! Apple GPU backend: direct Objective-C runtime calls, no crates.
//!
//! The Mac has one memory pool, so the three tiers of the CUDA engine become two: experts in
//! shared memory and experts on the SSD. If the model fits, the GPU reads weights straight from
//! the file mapping and a decode step is one command buffer. If it does not, the dense weights
//! are copied, the experts go through `RamExpertCache`, and each layer waits for its misses.
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::time::Instant;

use crate::engine::Engine;
use crate::gguf::TensorInfo;
use crate::host::{Ffn, HostModel, argmax, check_batch, floats};
use crate::model::LoadOptions;
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::GgmlType;
use crate::tiered::{DirectNvmeReader, DirectReadRaw, ExpertKey, MAX_QD, RamExpertCache};
use crate::tokenizer::Tokenizer;

type Id = *mut c_void;
const NIL: Id = std::ptr::null_mut();

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
    fn objc_release(obj: Id);
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Size(usize, usize, usize);

/// `msg![ReturnType; object, "selector:"; argument => Type, ...]`
macro_rules! msg {
    ($r:ty; $obj:expr, $sel:literal $(; $($a:expr => $t:ty),+)?) => {{
        static SEL: AtomicPtr<c_void> = AtomicPtr::new(NIL);
        let mut sel = SEL.load(Ordering::Relaxed);
        #[allow(unused_unsafe, clippy::missing_transmute_annotations)]
        unsafe {
            if sel.is_null() {
                sel = sel_registerName(concat!($sel, "\0").as_ptr().cast());
                SEL.store(sel, Ordering::Relaxed);
            }
            let f: unsafe extern "C" fn(Id, Id $($(, $t)+)?) -> $r = std::mem::transmute(objc_msgSend as *const ());
            f($obj, sel $($(, $a)+)?)
        }
    }};
}

// Below the macro and inside this module, because it uses the helpers here.
#[path = "ane.rs"]
mod ane;

fn class(name: &CStr) -> Id {
    unsafe { objc_getClass(name.as_ptr()) }
}

/// Autoreleased NSString.
fn ns_string(s: &str) -> Id {
    let raw = msg![Id; class(c"NSString"), "alloc"];
    let obj = msg![Id; raw, "initWithBytes:length:encoding:"; s.as_ptr() => *const u8, s.len() => usize, 4 => usize];
    msg![Id; obj, "autorelease"]
}

fn error_text(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".into();
    }
    let s = msg![Id; err, "localizedDescription"];
    let p = msg![*const c_char; s, "UTF8String"];
    if p.is_null() { "unknown Metal error".into() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

struct Pool(Id);
impl Pool {
    fn new() -> Self {
        Pool(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

/// A shared-memory buffer the CPU and the GPU both see.
struct Buf {
    id: Id,
    ptr: *mut u8,
    len: usize,
}

impl Buf {
    #[allow(clippy::mut_from_ref)]
    /// Callers only touch it while no command buffer is running.
    fn slice<T>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len / size_of::<T>()) }
    }
    fn at(&self, off: usize) -> At {
        At(self.id, off)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { objc_release(self.id) }
    }
}

/// A place in a buffer.
#[derive(Clone, Copy)]
struct At(Id, usize);

/// Kernel names of a weight format.
#[derive(Clone, Copy)]
struct Format {
    mv: &'static str,
    mv_id: &'static str,
    mm: &'static str,
    /// Up to this many vectors, `mv` takes four weight rows per simdgroup, and with more two.
    /// Measured with `mv_bandwidth` on an M4; the results are the same.
    four_rows: usize,
}

fn format_of(ty: GgmlType) -> Option<Format> {
    macro_rules! f {
        ($n:literal) => {
            f!($n, 8)
        };
        ($n:literal, $four:literal) => {
            Some(Format { mv: concat!("mv_", $n), mv_id: concat!("mv_id_", $n), mm: concat!("mm_", $n), four_rows: $four })
        };
    }
    match ty {
        GgmlType::Q2K => f!("q2k", 2),
        GgmlType::Q3K => f!("q3k"),
        GgmlType::Q4K => f!("q4k"),
        GgmlType::Q5K => f!("q5k"),
        GgmlType::Q6K => f!("q6k"),
        GgmlType::Q8_0 => f!("q8_0", 2),
        GgmlType::Q4_0 => f!("q4_0"),
        GgmlType::Q4_1 => f!("q4_1"),
        GgmlType::Q5_0 => f!("q5_0"),
        GgmlType::Q5_1 => f!("q5_1"),
        GgmlType::F16 => f!("f16"),
        GgmlType::F32 => f!("f32"),
        _ => None,
    }
}

/// The single-query attention kernel for a head size.
fn attn_vec(head_dim: usize) -> Option<&'static str> {
    Some(match head_dim {
        32 => "attn_vec_32",
        64 => "attn_vec_64",
        96 => "attn_vec_96",
        128 => "attn_vec_128",
        192 => "attn_vec_192",
        256 => "attn_vec_256",
        _ => return None,
    })
}

type PipeKey = (&'static str, [i32; 3]);

struct Gpu {
    device: Id,
    queue: Id,
    library: Id,
    /// Signalled by the GPU and the CPU in turn while experts are streamed.
    event: Id,
    pipes: RefCell<HashMap<PipeKey, Id>>,
}

impl Gpu {
    fn new() -> Result<Self, String> {
        let _pool = Pool::new();
        let device = unsafe { MTLCreateSystemDefaultDevice() };
        if device.is_null() {
            return Err("no Metal device".into());
        }
        const APPLE7: isize = 1007;
        if !msg![bool; device, "supportsFamily:"; APPLE7 => isize] {
            return Err("this GPU is older than Apple silicon (M1)".into());
        }
        let opts = msg![Id; msg![Id; class(c"MTLCompileOptions"), "new"], "autorelease"];
        // Safe math: the compiler may not reorder sums, so results never depend on the batch size.
        let sel = unsafe { sel_registerName(c"setMathMode:".as_ptr()) };
        if msg![bool; opts, "respondsToSelector:"; sel => Id] {
            msg![(); opts, "setMathMode:"; 0 => isize];
        } else {
            msg![(); opts, "setFastMathEnabled:"; false => bool];
        }
        let mut err = NIL;
        let src = ns_string(include_str!("../kernels/brutal.metal"));
        let library = msg![Id; device, "newLibraryWithSource:options:error:"; src => Id, opts => Id, &mut err => *mut Id];
        if library.is_null() {
            return Err(format!("Metal kernels did not compile: {}", error_text(err)));
        }
        let queue = msg![Id; device, "newCommandQueue"];
        let event = msg![Id; device, "newSharedEvent"];
        Ok(Self { device, queue, library, event, pipes: RefCell::default() })
    }

    fn name(&self) -> String {
        let s = msg![Id; self.device, "name"];
        unsafe { CStr::from_ptr(msg![*const c_char; s, "UTF8String"]) }.to_string_lossy().into_owned()
    }

    fn working_set(&self) -> usize {
        msg![u64; self.device, "recommendedMaxWorkingSetSize"] as usize
    }

    /// Bytes this process has on the GPU now, such as a draft model loaded earlier.
    fn allocated(&self) -> usize {
        msg![usize; self.device, "currentAllocatedSize"]
    }

    fn max_buffer(&self) -> usize {
        msg![usize; self.device, "maxBufferLength"]
    }

    /// Zero-filled.
    fn alloc(&self, bytes: usize) -> Result<Buf, String> {
        let len = bytes.max(16).next_multiple_of(16);
        let id = msg![Id; self.device, "newBufferWithLength:options:"; len => usize, 0 => usize];
        if id.is_null() {
            return Err(format!("Metal could not allocate {:.0} MiB", len as f64 / 1048576.0));
        }
        Ok(Buf { id, ptr: msg![*mut u8; id, "contents"], len })
    }

    fn alloc_f32(&self, v: &[f32]) -> Result<Buf, String> {
        let b = self.alloc(v.len() * 4)?;
        b.slice::<f32>()[..v.len()].copy_from_slice(v);
        Ok(b)
    }

    /// Wrap page-aligned memory that outlives the buffer.
    fn wrap(&self, ptr: *mut u8, bytes: usize) -> Result<Buf, String> {
        let len = bytes.next_multiple_of(PAGE);
        let id = msg![Id; self.device, "newBufferWithBytesNoCopy:length:options:deallocator:";
            ptr => *mut u8, len => usize, 0 => usize, NIL => Id];
        if id.is_null() {
            return Err(format!("Metal could not map {:.0} MiB", len as f64 / 1048576.0));
        }
        Ok(Buf { id, ptr, len })
    }

    fn pipe(&self, key: PipeKey) -> Id {
        if let Some(&p) = self.pipes.borrow().get(&key) {
            return p;
        }
        let _pool = Pool::new();
        let consts = msg![Id; msg![Id; class(c"MTLFunctionConstantValues"), "new"], "autorelease"];
        for (i, v) in key.1.iter().enumerate() {
            const INT: usize = 29;
            msg![(); consts, "setConstantValue:type:atIndex:"; v => *const i32, INT => usize, i => usize];
        }
        let mut err = NIL;
        let f = msg![Id; self.library, "newFunctionWithName:constantValues:error:";
            ns_string(key.0) => Id, consts => Id, &mut err => *mut Id];
        // The kernels ship inside the binary, so a failure here is a bug and not bad input.
        assert!(!f.is_null(), "Metal kernel {key:?}: {}", error_text(err));
        let p = msg![Id; self.device, "newComputePipelineStateWithFunction:error:"; f => Id, &mut err => *mut Id];
        assert!(!p.is_null(), "Metal pipeline {key:?}: {}", error_text(err));
        unsafe { objc_release(f) };
        self.pipes.borrow_mut().insert(key, p);
        p
    }

    fn begin(&self) -> Pass<'_> {
        let pool = Pool::new();
        let cb = msg![Id; self.queue, "commandBuffer"];
        let enc = msg![Id; cb, "computeCommandEncoderWithDispatchType:"; CONCURRENT => usize];
        Pass { gpu: self, cb, enc, _pool: pool }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            for &p in self.pipes.borrow().values() {
                objc_release(p);
            }
            objc_release(self.event);
            objc_release(self.library);
            objc_release(self.queue);
            objc_release(self.device);
        }
    }
}

const CONCURRENT: usize = 1;
const PAGE: usize = 16384;
/// Largest batch the `mv` kernels take; above it `mm` is used, and only for prompts.
const MV_MAX: usize = 16;
const PREFILL: usize = 512;
/// Threadgroup memory of `attn_mat`: four simdgroups with 448 floats each.
const ATTN_MAT_BYTES: usize = 4 * 448 * 4;

#[repr(C)]
struct MulArgs {
    n: i32,
    k: i32,
    b: i32,
    row_bytes: i32,
}
#[repr(C)]
struct RowArgs {
    n: i32,
    eps: f32,
}
/// Where a row of a batch lives in the KV cache.
#[repr(C)]
#[derive(Clone, Copy)]
struct Seat {
    pos: i32,
    /// First place of its slot, in positions.
    base: i32,
}
#[repr(C)]
struct HeadArgs {
    heads: i32,
    hd: i32,
    cap: i32,
    eps: f32,
}
#[repr(C)]
struct AttnArgs {
    heads: i32,
    group: i32,
    hd: i32,
    pos0: i32,
    b: i32,
    cap: i32,
    scale: f32,
}
#[repr(C)]
struct TopkArgs {
    n: i32,
    k: i32,
}

/// One command buffer. Dispatches run concurrently unless a `barrier` separates them.
struct Pass<'a> {
    gpu: &'a Gpu,
    cb: Id,
    enc: Id,
    _pool: Pool,
}

impl Pass<'_> {
    fn bind(&self, key: PipeKey, args: *const c_void, args_len: usize, bufs: &[At]) -> Id {
        let p = self.gpu.pipe(key);
        msg![(); self.enc, "setComputePipelineState:"; p => Id];
        let first = (args_len > 0) as usize;
        if first == 1 {
            msg![(); self.enc, "setBytes:length:atIndex:"; args => *const c_void, args_len => usize, 0 => usize];
        }
        for (i, b) in bufs.iter().enumerate() {
            msg![(); self.enc, "setBuffer:offset:atIndex:"; b.0 => Id, b.1 => usize, first + i => usize];
        }
        p
    }

    /// `x` by `y` threadgroups of `per` threads, with `tg` bytes of threadgroup memory.
    fn groups<T>(&self, key: PipeKey, args: &T, bufs: &[At], tg: &[usize], x: usize, y: usize, per: usize) {
        let p = self.bind(key, (&raw const *args).cast(), size_of::<T>(), bufs);
        let max = msg![usize; p, "maxTotalThreadsPerThreadgroup"];
        assert!(per <= max, "Metal kernel {key:?} allows {max} threads per group, needs {per}");
        for (i, &bytes) in tg.iter().enumerate() {
            msg![(); self.enc, "setThreadgroupMemoryLength:atIndex:"; bytes => usize, i => usize];
        }
        msg![(); self.enc, "dispatchThreadgroups:threadsPerThreadgroup:"; Size(x, y, 1) => Size, Size(per, 1, 1) => Size];
    }

    /// One thread per element of an `x` by `y` grid.
    fn threads<T>(&self, key: PipeKey, args: &T, bufs: &[At], x: usize, y: usize) {
        self.bind(key, (&raw const *args).cast(), size_of::<T>(), bufs);
        msg![(); self.enc, "dispatchThreads:threadsPerThreadgroup:"; Size(x, y, 1) => Size, Size(x.min(256), 1, 1) => Size];
    }

    fn barrier(&self) {
        const BUFFERS: usize = 1;
        msg![(); self.enc, "memoryBarrierWithScope:"; BUFFERS => usize];
    }

    /// Run everything encoded so far and wait for it.
    fn finish(self) -> Result<(), String> {
        self.commit();
        self.wait()
    }

    fn commit(&self) {
        msg![(); self.enc, "endEncoding"];
        msg![(); self.cb, "commit"];
    }

    fn wait(&self) -> Result<(), String> {
        msg![(); self.cb, "waitUntilCompleted"];
        if self.failed() {
            return Err(format!("Metal command failed: {}", error_text(msg![Id; self.cb, "error"])));
        }
        Ok(())
    }

    fn failed(&self) -> bool {
        const ERROR: usize = 5;
        msg![usize; self.cb, "status"] == ERROR
    }

    /// Hand over to the CPU: signal `value`, then hold the GPU until the CPU sets `value + 1`.
    /// Far cheaper than ending the command buffer, which lets the GPU go idle.
    fn hand_over(&mut self, value: u64) {
        let event = self.gpu.event;
        msg![(); self.enc, "endEncoding"];
        msg![(); self.cb, "encodeSignalEvent:value:"; event => Id, value => u64];
        msg![(); self.cb, "encodeWaitForEvent:value:"; event => Id, value + 1 => u64];
        self.enc = msg![Id; self.cb, "computeCommandEncoderWithDispatchType:"; CONCURRENT => usize];
    }
}

/// A weight matrix on the GPU: `n` rows of `k` columns.
#[derive(Clone, Copy)]
struct Mat {
    at: At,
    f: Format,
    n: usize,
    k: usize,
    row_bytes: usize,
}

impl Mat {
    fn args(&self, b: usize) -> MulArgs {
        MulArgs { n: self.n as i32, k: self.k as i32, b: b as i32, row_bytes: self.row_bytes as i32 }
    }

    fn mul(&self, p: &Pass, w: At, x: At, y: At, b: usize) {
        if b <= MV_MAX {
            // More than eight vectors at once run out of registers.
            for at in (0..b).step_by(8) {
                let n = (b - at).min(8);
                let bufs = [w, At(x.0, x.1 + at * self.k * 4), At(y.0, y.1 + at * self.n * 4)];
                let rows = if n <= self.f.four_rows { 4 } else { 2 };
                p.groups((self.f.mv, [n as i32, 0, rows as i32]), &self.args(n), &bufs, &[], self.n.div_ceil(4 * rows), 1, 128);
            }
        } else {
            p.groups((self.f.mm, [0; 3]), &self.args(b), &[w, x, y], &[8192], b.div_ceil(32), self.n.div_ceil(64), 128);
        }
    }

    /// Row `i` of the output uses expert `ids[i]` and input row `i / per_row`.
    fn mul_id(&self, p: &Pass, x: At, y: At, ids: At, offs: At, rows: usize, per_row: usize) {
        let key = (self.f.mv_id, [0, per_row as i32, 4]);
        p.groups(key, &self.args(1), &[self.at, x, y, ids, offs], &[], self.n.div_ceil(16), rows, 128);
    }
}

/// The three matrices of a layer's experts.
struct Experts {
    /// Row geometry of gate, up and down; `at` is the first expert when all weights are mapped.
    mats: [Mat; 3],
    /// Bytes per expert.
    bytes: [usize; 3],
    /// Place in the file of expert 0.
    file: [u64; 3],
    /// Offset of every expert from the first, for gate, up and down.
    offs: Buf,
}

enum Mlp {
    Dense([Mat; 3]),
    Moe { route: Mat, ex: Experts },
}

struct Layer {
    attn_norm: Buf,
    ffn_norm: Buf,
    q_norm: Option<Buf>,
    k_norm: Option<Buf>,
    /// Bias of q, k and v.
    bias: [Option<Buf>; 3],
    qkv: [Mat; 3],
    o: Mat,
    k_cache: Buf,
    v_cache: Buf,
    mlp: Mlp,
}

/// Experts streamed from the SSD into one shared slab. The least recently used one goes first: on
/// a trace of six unrelated prompts that missed 5% of the time, against 14% for the frequency
/// counts of the CUDA path, which hold on to the experts of earlier topics.
struct Stream {
    // Before `ram`: the Metal view must go first.
    buf: Buf,
    ram: RamExpertCache,
    reader: DirectNvmeReader,
}

impl Stream {
    /// Make `experts` of layer `l` resident; returns the slab offsets of gate, up and down.
    fn fetch(&mut self, l: usize, ex: &Experts, experts: &[usize], stats: &mut RunStats, count: bool) -> Result<Vec<[u64; 3]>, String> {
        let key = |e: usize| ExpertKey { layer: l as u16, expert: e as u16 };
        let mut slots = Vec::with_capacity(experts.len());
        let mut missing = Vec::new();
        for &e in experts {
            slots.push(self.ram.touch(key(e)));
        }
        let mut held: Vec<usize> = slots.iter().flatten().copied().collect();
        for (&e, slot) in experts.iter().zip(&mut slots) {
            if slot.is_none() {
                let s = self.ram.alloc_slot(key(e), &held);
                held.push(s);
                missing.push((e, s));
                *slot = Some(s);
            }
        }
        let t0 = Instant::now();
        for wave in missing.chunks(MAX_QD / 3) {
            if let Err(e) = Self::read(&mut self.ram, &mut self.reader, ex, wave) {
                // Those slots hold no valid weights.
                for &(e, _) in &missing {
                    self.ram.remove(key(e));
                }
                return Err(e);
            }
        }
        if count {
            stats.t_nvme_io_s += dur_s(t0.elapsed());
            stats.tier1_ram_hits += (experts.len() - missing.len()) as u64;
            stats.tier2_nvme_misses += missing.len() as u64;
            stats.nvme_bytes_read += (missing.len() * ex.bytes.iter().sum::<usize>()) as u64;
        }
        let base = self.buf.ptr as usize;
        Ok(slots
            .into_iter()
            .map(|s| {
                let (g, u, d) = self.ram.slot_slices(s.unwrap());
                [g, u, d].map(|p| (p.as_ptr() as usize - base) as u64)
            })
            .collect())
    }

    fn read(ram: &mut RamExpertCache, reader: &mut DirectNvmeReader, ex: &Experts, wave: &[(usize, usize)]) -> Result<(), String> {
        let reqs: Vec<DirectReadRaw> = wave
            .iter()
            .flat_map(|&(e, s)| {
                let (g, gc, u, uc, d, dc) = ram.slot_direct_raw_ptrs(s);
                [(g, gc), (u, uc), (d, dc)].into_iter().enumerate().map(move |(i, (raw_dst, raw_cap))| DirectReadRaw {
                    file_offset: ex.file[i] + (e * ex.bytes[i]) as u64,
                    raw_dst,
                    raw_cap,
                    exact_len: ex.bytes[i],
                })
            })
            .collect();
        let (_, skips) = reader.submit_direct_wave(&reqs)?;
        reader.finish_direct_wave()?;
        for (i, &(_, s)) in wave.iter().enumerate() {
            ram.set_head_skips(s, [skips[3 * i], skips[3 * i + 1], skips[3 * i + 2]]);
        }
        Ok(())
    }
}

struct Scratch {
    x: Buf,
    h: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// Queries as halves, for the matrix attention kernel.
    qh: Buf,
    a: Buf,
    t: Buf,
    g: Buf,
    u: Buf,
    rope: Buf,
    /// One `Seat` per row.
    seats: Buf,
    logits: Buf,
    // Mixture of experts
    router: Buf,
    ids: Buf,
    weight: Buf,
    out: Buf,
    gathered: Buf,
    rows: Buf,
    slot: Buf,
    /// 0, 1, 2, ...
    identity: Buf,
    /// Byte offsets for `mv_id`: three runs (gate, up, down).
    offs: Buf,
}

pub struct MetalModel {
    layers: Vec<Layer>,
    out_norm: Buf,
    out: Mat,
    stream: Option<RefCell<Stream>>,
    s: Scratch,
    /// Positions in use, per slot.
    pos: Vec<usize>,
    /// The slot that everything but `forward_slots` works on.
    slot: usize,
    /// Last value of the shared event.
    tick: u64,
    max_batch: usize,
    kv_cap: usize,
    bytes: usize,
    /// Buffers the `Mat`s point into.
    _weights: Vec<Buf>,
    gpu: Gpu,
    ane: Option<ane::Ane>,
    // Last: the buffers above map its file.
    m: HostModel,
}

impl MetalModel {
    pub fn load(m: HostModel, opts: &LoadOptions) -> Result<Self, String> {
        let _pool = Pool::new();
        let c = m.cfg.clone();
        for t in m.layers.iter().flat_map(|l| l.mats()).chain([&m.out]) {
            if format_of(t.ggml_type).is_none() {
                return Err(format!("the Metal kernels do not cover {} ({})", t.ggml_type.name(), t.name));
            }
        }
        if attn_vec(c.head_dim).is_none() || c.rope_dim != c.head_dim || c.dim % 32 != 0 {
            return Err(format!("the Metal kernels do not cover head_dim={} rope_dim={} dim={}", c.head_dim, c.rope_dim, c.dim));
        }
        let gpu = Gpu::new()?;
        let used_before = gpu.allocated();
        let b = PREFILL.min(c.max_seq_len).next_multiple_of(32);
        let kv_cap = c.max_seq_len.next_multiple_of(32);
        let (q_dim, kv_dim) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        let moe = m.is_moe();
        let z = if moe { b * c.n_experts_used } else { 0 };
        let ffn = b * c.ffn_dim * m.layers.iter().any(|l| matches!(l.ffn, Ffn::Dense { .. })) as usize;
        let ffn = ffn.max(z * c.expert_ffn_dim);
        let f = |n: usize| gpu.alloc(n * 4);
        let s = Scratch {
            x: f(b * c.dim)?,
            h: f(b * c.dim)?,
            q: f(b * q_dim)?,
            k: f(b * kv_dim)?,
            v: f(b * kv_dim)?,
            qh: gpu.alloc(b * q_dim * 2)?,
            a: f(b * q_dim)?,
            t: f(b * c.dim)?,
            g: f(ffn)?,
            u: f(ffn)?,
            rope: f(b * c.head_dim)?,
            seats: gpu.alloc(b * size_of::<Seat>())?,
            logits: f(MV_MAX * c.vocab_size)?,
            router: f(b * c.n_experts)?,
            ids: f(z)?,
            weight: f(z)?,
            out: f(z * c.dim)?,
            gathered: f(z * c.dim)?,
            rows: f(z)?,
            slot: f(z)?,
            identity: f(z)?,
            offs: gpu.alloc(3 * 8 * MV_MAX * c.n_experts_used)?,
        };
        for (i, v) in s.identity.slice::<i32>().iter_mut().enumerate() {
            *v = i as i32;
        }

        // Weights: mapped in place when everything fits, otherwise dense copied and experts streamed.
        let expert_bytes: usize = m.layers.iter().map(|l| expert_tensors(&l.ffn).iter().map(|t| t.nbytes).sum::<usize>()).sum();
        let total: usize = m.gguf.tensors.values().map(|t| t.nbytes).sum();
        let kv_bytes = c.n_layers * kv_cap * kv_dim * 4;
        let other = total - expert_bytes + kv_bytes + (gpu_bytes(&s));
        // Everything goes in place while it stays inside what Apple recommends for the GPU.
        let limit = (gpu.working_set() / 100 * 97).saturating_sub(other + used_before);
        let budget = if opts.ram_cache_mb > 0 {
            opts.ram_cache_mb << 20
        } else if expert_bytes <= limit {
            limit
        } else {
            // A streaming cache may use what is free now, minus 2 GiB for macOS and other programs.
            limit.min((get_system_ram_bytes().0 as usize).saturating_sub(other + (2 << 30)))
        };
        let streamed = moe && expert_bytes > budget;
        let slots = match opts.slots {
            _ if streamed => 1,
            // Half of what is left next to the weights, up to eight conversations.
            0 => {
                let free = (get_system_ram_bytes().0 as usize).saturating_sub(2 << 30).min(gpu.working_set() / 100 * 97);
                (free.saturating_sub(total + gpu_bytes(&s) + used_before) / 2 / kv_bytes).clamp(1, 8)
            }
            n => n.min(MV_MAX),
        };
        let other = other + (slots - 1) * kv_bytes;
        let mut weights = Vec::new();
        let mut places: HashMap<String, At> = HashMap::new();
        let mut stream = None;
        if !streamed {
            map_file(&gpu, &m, &mut weights, &mut places)?;
        } else {
            let mut dense: Vec<&TensorInfo> = m.layers.iter().flat_map(|l| l.mats()).filter(|t| t.dims.len() < 3).collect();
            dense.push(&m.out);
            for t in dense {
                let buf = gpu.alloc(t.nbytes)?;
                buf.slice::<u8>()[..t.nbytes].copy_from_slice(m.gguf.tensor_bytes(t));
                places.insert(t.name.clone(), buf.at(0));
                weights.push(buf);
            }
            let mut most = [0usize; 3];
            for l in &m.layers {
                for (m, t) in most.iter_mut().zip(expert_tensors(&l.ffn)) {
                    *m = (*m).max(t.nbytes / c.n_experts);
                }
            }
            // One layer's experts must fit at once. shortcut: one buffer holds the cache, so it is
            // capped at the device's buffer limit; split it if a Mac with more memory needs that.
            let floor = c.n_experts * (most.iter().sum::<usize>() + 3 * 8192);
            let size = budget.min(gpu.max_buffer() - PAGE).max(floor);
            let ram = RamExpertCache::new(size, most[0], most[1], most[2], c.n_experts * c.n_layers)?;
            stream = Some(Stream {
                buf: gpu.wrap(ram.slot_direct_raw_ptrs(0).0, ram.total_bytes())?,
                reader: DirectNvmeReader::open(&m.gguf.path, 0)?,
                ram,
            });
        }
        let mat = |t: &TensorInfo| Mat {
            at: places.get(&t.name).copied().unwrap_or(At(NIL, 0)),
            f: format_of(t.ggml_type).unwrap(),
            k: t.dims[0] as usize,
            n: t.dims[1] as usize,
            row_bytes: t.ggml_type.row_bytes(t.dims[0] as usize),
        };
        let vec = |t: &TensorInfo| gpu.alloc_f32(&floats(&m.gguf, t));
        let opt = |t: &Option<TensorInfo>| t.as_ref().map(vec).transpose();
        let mut layers = Vec::with_capacity(c.n_layers);
        for l in &m.layers {
            layers.push(Layer {
                attn_norm: vec(&l.attn_norm)?,
                ffn_norm: vec(&l.ffn_norm)?,
                q_norm: opt(&l.q_norm)?,
                k_norm: opt(&l.k_norm)?,
                bias: [opt(&l.q_bias)?, opt(&l.k_bias)?, opt(&l.v_bias)?],
                qkv: [mat(&l.q), mat(&l.k), mat(&l.v)],
                o: mat(&l.o),
                k_cache: gpu.alloc(slots * kv_cap * kv_dim * 2)?,
                v_cache: gpu.alloc(slots * kv_cap * kv_dim * 2)?,
                mlp: match &l.ffn {
                    Ffn::Dense { gate, up, down } => Mlp::Dense([mat(gate), mat(up), mat(down)]),
                    Ffn::Moe { route, gate, up, down } => {
                        let t = [gate, up, down];
                        let offs = gpu.alloc(3 * 8 * c.n_experts)?;
                        for (i, o) in offs.slice::<u64>()[..3 * c.n_experts].iter_mut().enumerate() {
                            *o = (i % c.n_experts * (t[i / c.n_experts].nbytes / c.n_experts)) as u64;
                        }
                        Mlp::Moe {
                            route: mat(route),
                            ex: Experts {
                                mats: t.map(mat),
                                bytes: t.map(|t| t.nbytes / c.n_experts),
                                file: t.map(|t| t.file_offset),
                                offs,
                            },
                        }
                    }
                },
            });
        }
        let cached = stream.as_ref().map(|s| s.ram.total_bytes());
        eprintln!(
            "[metal] {} | {} | {:.2} GiB weights{}",
            gpu.name(),
            m.gguf.arch(),
            total as f64 / GIB,
            cached.map_or(String::new(), |b| format!(
                ", {:.2} GiB expert cache for {:.2} GiB of experts on the SSD",
                b as f64 / GIB,
                expert_bytes as f64 / GIB
            ))
        );
        Ok(Self {
            out_norm: vec(&m.out_norm)?,
            out: mat(&m.out),
            bytes: other + cached.unwrap_or(expert_bytes),
            _weights: weights,
            layers,
            stream: stream.map(RefCell::new),
            s,
            pos: vec![0; slots],
            slot: 0,
            tick: 0,
            max_batch: b.min(c.max_seq_len),
            kv_cap,
            gpu,
            ane: None,
            m,
        })
    }

    /// From now on the Neural Engine reads long prompts.
    pub fn use_ane(&mut self) -> Result<(), String> {
        self.ane = Some(ane::Ane::start(&self.m)?);
        Ok(())
    }

    /// Reads all but the last token on the Neural Engine, if that is faster. Returns how many it did.
    fn read_ahead(&mut self, tokens: &[u32], pos: usize) -> usize {
        let n = tokens.len() - 1;
        let Some(ane) = &mut self.ane else { return 0 };
        let Some(reader) = ane.reader() else { return 0 };
        let caches: Vec<&Buf> = self.layers.iter().flat_map(|l| [&l.k_cache, &l.v_cache]).collect();
        let base = self.slot * self.m.cfg.n_kv_heads * self.kv_cap;
        match reader.read(&self.m, &tokens[..n], pos, &caches, |h| base + h * self.kv_cap) {
            Ok(done) => n * done as usize,
            Err(e) => {
                ane.give_up(&e);
                0
            }
        }
    }

    fn norm(&self, p: &Pass, x: At, g: &Buf, y: At, rows: usize) {
        let a = RowArgs { n: self.m.cfg.dim as i32, eps: self.m.cfg.rms_eps };
        p.groups(("rms_norm", [0; 3]), &a, &[x, g.at(0), y], &[], rows, 1, 32);
    }

    /// First place of the current slot in the KV cache, in positions.
    fn base(&self, slot: usize) -> usize {
        slot * self.m.cfg.n_kv_heads * self.kv_cap
    }

    /// Keys and values for all `b` rows, the output only for the last `n`.
    fn attention(&self, p: &Pass, l: &Layer, b: usize, n: usize) {
        let (c, s) = (&self.m.cfg, &self.s);
        let matrix = n > MV_MAX;
        let skip = b - n;
        self.norm(p, s.x.at(0), &l.attn_norm, s.h.at(0), b);
        p.barrier();
        for (w, y, skip) in [(&l.qkv[0], &s.q, skip), (&l.qkv[1], &s.k, 0), (&l.qkv[2], &s.v, 0)] {
            w.mul(p, w.at, s.h.at(skip * c.dim * 4), y.at(0), b - skip);
        }
        p.barrier();
        if l.bias.iter().any(|b| b.is_some()) {
            for ((w, y), bias) in l.qkv.iter().zip([&s.q, &s.k, &s.v]).zip(&l.bias) {
                if let Some(bias) = bias {
                    p.threads(("add_bias", [0; 3]), &(w.n as i32), &[y.at(0), bias.at(0)], w.n * b, 1);
                }
            }
            p.barrier();
        }
        let seats = |skip: usize| s.seats.at(skip * size_of::<Seat>());
        let head = |x: &Buf, heads: usize, norm: Option<&Buf>, rope: bool, out: Option<&Buf>, kv: bool| {
            let skip = if kv { 0 } else { skip };
            let a = HeadArgs { heads: heads as i32, hd: c.head_dim as i32, cap: self.kv_cap as i32, eps: c.rms_eps };
            let rope = if rope { 1 + c.rope_mode } else { 0 };
            let key = ("head_store", [norm.is_some() as i32, rope, if kv { 2 } else { out.is_some() as i32 }]);
            // Unused slots still need a valid buffer.
            let rope = s.rope.at(skip * c.head_dim * 4);
            let bufs = [x.at(0), norm.unwrap_or(x).at(0), rope, out.unwrap_or(x).at(0), seats(skip)];
            p.groups(key, &a, &bufs, &[], heads, b - skip, 32);
        };
        head(&s.q, c.n_heads, l.q_norm.as_ref(), true, matrix.then_some(&s.qh), false);
        head(&s.k, c.n_kv_heads, l.k_norm.as_ref(), true, Some(&l.k_cache), true);
        head(&s.v, c.n_kv_heads, None, false, Some(&l.v_cache), true);
        p.barrier();
        let a = AttnArgs {
            heads: c.n_heads as i32,
            group: (c.n_heads / c.n_kv_heads) as i32,
            hd: c.head_dim as i32,
            pos0: self.pos[self.slot] as i32,
            b: n as i32,
            cap: self.kv_cap as i32,
            scale: c.attn_scale,
        };
        let (kc, vc, out) = (l.k_cache.at(0), l.v_cache.at(0), s.a.at(0));
        if matrix {
            let key = ("attn_mat", [c.head_dim as i32 / 8, 0, 0]);
            let slot = self.base(self.slot) * c.head_dim * 2;
            let (kc, vc) = (l.k_cache.at(slot), l.v_cache.at(slot));
            p.groups(key, &a, &[s.qh.at(0), kc, vc, out], &[ATTN_MAT_BYTES], c.n_heads, n.div_ceil(32), 128);
        } else {
            let mem = (32 + 16 * c.head_dim) * 4;
            p.groups((attn_vec(c.head_dim).unwrap(), [0; 3]), &a, &[s.q.at(0), kc, vc, out, seats(skip)], &[mem], c.n_heads, n, 512);
        }
        p.barrier();
        l.o.mul(p, l.o.at, out, s.t.at(0), n);
        p.barrier();
        self.add(p, self.row(skip), n);
    }

    /// Row `i` of the residual stream.
    fn row(&self, i: usize) -> At {
        self.s.x.at(i * self.m.cfg.dim * 4)
    }

    fn add(&self, p: &Pass, x: At, b: usize) {
        p.bind(("add", [0; 3]), std::ptr::null(), 0, &[x, self.s.t.at(0)]);
        let n = b * self.m.cfg.dim / 4;
        msg![(); p.enc, "dispatchThreads:threadsPerThreadgroup:"; Size(n, 1, 1) => Size, Size(n.min(256), 1, 1) => Size];
        p.barrier();
    }

    fn swiglu(&self, p: &Pass, floats: usize) {
        p.barrier();
        p.bind(("swiglu", [0; 3]), std::ptr::null(), 0, &[self.s.g.at(0), self.s.u.at(0)]);
        let n = floats.div_ceil(4);
        msg![(); p.enc, "dispatchThreads:threadsPerThreadgroup:"; Size(n, 1, 1) => Size, Size(n.min(256), 1, 1) => Size];
        p.barrier();
    }

    /// Router scores, chosen experts and their weights for the normalized rows in `h`.
    fn route(&self, p: &Pass, r: &Mat, b: usize) {
        let (c, s) = (&self.m.cfg, &self.s);
        r.mul(p, r.at, s.h.at(0), s.router.at(0), b);
        p.barrier();
        let a = TopkArgs { n: c.n_experts as i32, k: c.n_experts_used as i32 };
        p.groups(("moe_topk", [0; 3]), &a, &[s.router.at(0), s.ids.at(0), s.weight.at(0)], &[], b, 1, 32);
        p.barrier();
    }

    /// Weighted expert outputs into `x`; output row `slot[i]` belongs to choice `i`.
    fn moe_sum(&self, p: &Pass, x: At, slot: &Buf, b: usize) {
        let (c, s) = (&self.m.cfg, &self.s);
        let n4 = c.dim as i32 / 4;
        let bufs = [x, s.out.at(0), s.weight.at(0), slot.at(0)];
        p.threads(("moe_sum", [c.n_experts_used as i32, 0, 0]), &n4, &bufs, n4 as usize, b);
        p.barrier();
    }

    /// Every (token, choice) pair as its own row. `ids` index the three runs of `stride` in `offs`.
    fn experts_by_row(&self, p: &Pass, x: At, ex: &Experts, ids: &Buf, offs: &Buf, stride: usize, b: usize) {
        let (c, s) = (&self.m.cfg, &self.s);
        let (k, z) = (c.n_experts_used, b * c.n_experts_used);
        let offs = |i: usize| offs.at(i * stride * 8);
        let mats = self.stream.as_ref().map_or(ex.mats, |st| ex.mats.map(|m| Mat { at: st.borrow().buf.at(0), ..m }));
        mats[0].mul_id(p, s.h.at(0), s.g.at(0), ids.at(0), offs(0), z, k);
        mats[1].mul_id(p, s.h.at(0), s.u.at(0), ids.at(0), offs(1), z, k);
        self.swiglu(p, z * c.expert_ffn_dim);
        mats[2].mul_id(p, s.g.at(0), s.out.at(0), ids.at(0), offs(2), z, 1);
        p.barrier();
        self.moe_sum(p, x, &s.identity, b);
    }

    /// Prompt batches: rows are grouped by expert so each expert is one matrix product.
    fn experts_by_group(&self, p: &Pass, ex: &Experts, groups: &[(usize, usize)], places: &[[u64; 3]], b: usize) {
        let (c, s) = (&self.m.cfg, &self.s);
        let (dim, ffn, z) = (c.dim, c.expert_ffn_dim, b * c.n_experts_used);
        p.threads(("gather", [0; 3]), &(dim as i32 / 4), &[s.h.at(0), s.rows.at(0), s.gathered.at(0)], dim / 4, z);
        p.barrier();
        let w = |i: usize, g: usize| match &self.stream {
            Some(st) => st.borrow().buf.at(places[g][i] as usize),
            None => At(ex.mats[i].at.0, ex.mats[i].at.1 + groups[g].0 * ex.bytes[i]),
        };
        let each = |f: &dyn Fn(usize, usize, usize)| {
            let mut first = 0;
            for (g, &(_, n)) in groups.iter().enumerate() {
                f(g, first, n);
                first += n;
            }
        };
        each(&|g, at, n| {
            let x = s.gathered.at(at * dim * 4);
            ex.mats[0].mul(p, w(0, g), x, s.g.at(at * ffn * 4), n);
            ex.mats[1].mul(p, w(1, g), x, s.u.at(at * ffn * 4), n);
        });
        self.swiglu(p, z * ffn);
        each(&|g, at, n| ex.mats[2].mul(p, w(2, g), s.g.at(at * ffn * 4), s.out.at(at * dim * 4), n));
        p.barrier();
        self.moe_sum(p, self.row(0), &s.slot, b);
    }

    /// Reads the routing result and sorts it by expert: (expert, rows) in ascending order.
    fn group_rows(&self, b: usize) -> Vec<(usize, usize)> {
        let (c, s) = (&self.m.cfg, &self.s);
        let k = c.n_experts_used;
        let ids = &s.ids.slice::<i32>()[..b * k];
        let mut count = vec![0usize; c.n_experts];
        for &e in ids {
            count[e as usize] += 1;
        }
        let mut next = vec![0usize; c.n_experts];
        for e in 1..c.n_experts {
            next[e] = next[e - 1] + count[e - 1];
        }
        let (rows, slot) = (s.rows.slice::<i32>(), s.slot.slice::<i32>());
        for (i, &e) in ids.iter().enumerate() {
            let at = &mut next[e as usize];
            rows[*at] = (i / k) as i32;
            slot[i] = *at as i32;
            *at += 1;
        }
        count.into_iter().enumerate().filter(|g| g.1 > 0).collect()
    }

    /// `seats` gives slot and position of every token. Batches above `MV_MAX` stay in one slot.
    fn run(&mut self, tokens: &[u32], seats: &[(usize, usize)], is_decode: bool, stats: &mut RunStats) -> Result<usize, String> {
        let (b, dim, hd) = (tokens.len(), self.m.cfg.dim, self.m.cfg.head_dim);
        self.m.embed(tokens, &mut self.s.x.slice::<f32>()[..b * dim])?;
        for (i, &(slot, pos)) in seats.iter().enumerate() {
            self.m.rope_table(pos, 1, &mut self.s.rope.slice()[i * hd..(i + 1) * hd]);
            self.s.seats.slice::<Seat>()[i] = Seat { pos: pos as i32, base: self.base(slot) as i32 };
        }
        let stream = self.stream.is_some();
        let mut p = self.gpu.begin();
        let all = b;
        for (i, l) in self.layers.iter().enumerate() {
            // Of a prompt only the last row is read, so the last layer computes just that one.
            // The GPU and `serve_misses` agree on the batch size, so streaming keeps all rows.
            let b = if is_decode || stream || i + 1 < self.layers.len() { all } else { 1 };
            let x = self.row(all - b);
            self.attention(&p, l, all, b);
            self.norm(&p, x, &l.ffn_norm, self.s.h.at(0), b);
            p.barrier();
            match &l.mlp {
                Mlp::Dense([gate, up, down]) => {
                    let s = &self.s;
                    gate.mul(&p, gate.at, s.h.at(0), s.g.at(0), b);
                    up.mul(&p, up.at, s.h.at(0), s.u.at(0), b);
                    self.swiglu(&p, b * gate.n);
                    down.mul(&p, down.at, s.g.at(0), s.t.at(0), b);
                    p.barrier();
                    self.add(&p, x, b);
                }
                Mlp::Moe { route, ex } if stream && b <= MV_MAX => {
                    self.route(&p, route, b);
                    p.hand_over(self.tick + 2 * i as u64 + 1);
                    self.experts_by_row(&p, x, ex, &self.s.identity, &self.s.offs, MV_MAX * self.m.cfg.n_experts_used, b);
                }
                Mlp::Moe { route, ex } => p = self.moe(p, x, i, route, ex, b, is_decode, stats)?,
            }
        }
        let rows = if is_decode { b } else { 1 };
        self.norm(&p, self.s.x.at((b - rows) * dim * 4), &self.out_norm, self.s.h.at(0), rows);
        p.barrier();
        self.out.mul(&p, self.out.at, self.s.h.at(0), self.s.logits.at(0), rows);
        p.commit();
        let served = if stream && b <= MV_MAX { self.serve_misses(&p, b, is_decode, stats) } else { Ok(()) };
        let ran = p.wait();
        drop(p);
        // Also after an error: the event has moved on.
        self.tick += 2 * self.layers.len() as u64;
        ran?;
        served?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe<'a>(&'a self, p: Pass<'a>, x: At, l: usize, route: &Mat, ex: &Experts, b: usize, decode: bool, stats: &mut RunStats) -> Result<Pass<'a>, String> {
        let n = self.m.cfg.n_experts;
        self.route(&p, route, b);
        if b <= MV_MAX && self.stream.is_none() {
            self.experts_by_row(&p, x, ex, &self.s.ids, &ex.offs, n, b);
            return Ok(p);
        }
        // Rows are grouped by expert on the CPU, which also loads the missing experts.
        p.finish()?;
        let groups = self.group_rows(b);
        let mut places = Vec::new();
        if let Some(st) = &self.stream {
            let experts: Vec<usize> = groups.iter().map(|g| g.0).collect();
            places = st.borrow_mut().fetch(l, ex, &experts, stats, decode)?;
        }
        let p = self.gpu.begin();
        self.experts_by_group(&p, ex, &groups, &places, b);
        Ok(p)
    }

    /// The CPU side of `hand_over`: load each layer's missing experts and tell the GPU where they are.
    fn serve_misses(&self, p: &Pass, b: usize, decode: bool, stats: &mut RunStats) -> Result<(), String> {
        let k = self.m.cfg.n_experts_used;
        let mut st = self.stream.as_ref().unwrap().borrow_mut();
        let mut result = Ok(());
        for (l, layer) in self.layers.iter().enumerate() {
            let Mlp::Moe { ex, .. } = &layer.mlp else { continue };
            let value = self.tick + 2 * l as u64 + 1;
            while msg![u64; self.gpu.event, "signaledValue"] < value {
                if p.failed() {
                    return Ok(()); // `wait` reports it
                }
                std::hint::spin_loop();
            }
            // After an error the GPU still has to be released, layer by layer.
            if result.is_ok() {
                let ids = &self.s.ids.slice::<i32>()[..b * k];
                let mut experts: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
                experts.sort_unstable();
                experts.dedup();
                result = st.fetch(l, ex, &experts, stats, decode).map(|places| {
                    let offs = self.s.offs.slice::<u64>();
                    for (z, &e) in ids.iter().enumerate() {
                        let g = experts.binary_search(&(e as usize)).unwrap();
                        for i in 0..3 {
                            offs[i * MV_MAX * k + z] = places[g][i];
                        }
                    }
                });
            }
            msg![(); self.gpu.event, "setSignaledValue:"; value + 1 => u64];
        }
        result
    }
}

impl Engine for MetalModel {
    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        _greedy_only: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        let t0 = Instant::now();
        let (slot, pos) = (self.slot, self.pos[self.slot]);
        check_batch(tokens, pos, self.m.cfg.max_seq_len, if is_decode { MV_MAX } else { self.max_batch })?;
        let seats: Vec<_> = (0..tokens.len()).map(|i| (slot, pos + i)).collect();
        let done = if is_decode { 0 } else { self.read_ahead(tokens, pos) };
        let rows = self.run(&tokens[done..], &seats[done..], is_decode, stats)?;
        self.pos[slot] += tokens.len();
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t0.elapsed());
        }
        Ok((Some(self.argmax_row(rows - 1)), rows))
    }
    fn argmax_row(&self, row: usize) -> u32 {
        let v = self.m.cfg.vocab_size;
        argmax(&self.s.logits.slice::<f32>()[row * v..(row + 1) * v])
    }
    fn logits_row_mut(&mut self, row: usize) -> &mut [f32] {
        let v = self.m.cfg.vocab_size;
        &mut self.s.logits.slice::<f32>()[row * v..(row + 1) * v]
    }
    fn rollback_kv(&mut self, new_pos: usize) {
        self.pos[self.slot] = self.pos[self.slot].min(new_pos);
    }
    fn reset_cache(&mut self) -> Result<(), String> {
        self.pos[self.slot] = 0;
        Ok(())
    }
    fn pos(&self) -> usize {
        self.pos[self.slot]
    }
    fn slots(&self) -> usize {
        self.pos.len()
    }
    /// The Neural Engine's fastest block starts at position 0. Keeping only the few tokens every
    /// chat starts with would skip it.
    fn rather_restart(&mut self, keep: usize, total: usize) -> bool {
        keep < ane::N / 2 && total - keep >= ane::WORTH_IT[0] && self.ane.as_mut().is_some_and(|a| a.reader().is_some())
    }
    fn use_slot(&mut self, slot: usize) {
        self.slot = slot;
    }
    fn forward_slots(&mut self, next: &[(usize, u32)], stats: &mut RunStats) -> Result<(), String> {
        let tokens: Vec<u32> = next.iter().map(|n| n.1).collect();
        let seats: Vec<_> = next.iter().map(|n| (n.0, self.pos[n.0])).collect();
        for &(_, pos) in &seats {
            check_batch(&tokens, pos, self.m.cfg.max_seq_len + tokens.len() - 1, MV_MAX)?;
        }
        self.run(&tokens, &seats, true, stats)?;
        for n in next {
            self.pos[n.0] += 1;
        }
        Ok(())
    }
    fn save_kv(&self, n: usize) -> Option<Vec<u8>> {
        let c = &self.m.cfg;
        let mut out = Vec::with_capacity(self.kv_bytes(n));
        for buf in self.layers.iter().flat_map(|l| [&l.k_cache, &l.v_cache]) {
            for h in 0..c.n_kv_heads {
                let at = (self.base(self.slot) + h * self.kv_cap) * c.head_dim * 2;
                out.extend_from_slice(&buf.slice::<u8>()[at..at + n * c.head_dim * 2]);
            }
        }
        Some(out)
    }
    fn load_kv(&mut self, saved: &[u8], n: usize, keep: usize) {
        let c = &self.m.cfg;
        let row = c.head_dim * 2;
        assert!(saved.len() == self.kv_bytes(n) && keep <= n && keep <= c.max_seq_len);
        let mut heads = saved.chunks_exact(n * row);
        for buf in self.layers.iter().flat_map(|l| [&l.k_cache, &l.v_cache]) {
            for h in 0..c.n_kv_heads {
                let at = (self.base(self.slot) + h * self.kv_cap) * row;
                buf.slice::<u8>()[at..at + keep * row].copy_from_slice(&heads.next().unwrap()[..keep * row]);
            }
        }
        self.pos[self.slot] = keep;
    }
    fn kv_bytes(&self, n: usize) -> usize {
        self.m.kv_bytes(n)
    }
    fn max_seq(&self) -> usize {
        self.m.cfg.max_seq_len
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.m.tokenizer
    }
    fn update_peak_mem(&self, stats: &mut RunStats) {
        stats.peak_vram_bytes = self.bytes;
        stats.peak_ram_bytes = stats.peak_ram_bytes.max(get_process_ram_bytes().1);
    }
}

const GIB: f64 = (1u64 << 30) as f64;

fn gpu_bytes(s: &Scratch) -> usize {
    [&s.x, &s.h, &s.q, &s.k, &s.v, &s.qh, &s.a, &s.t, &s.g, &s.u, &s.rope, &s.logits, &s.router, &s.out, &s.gathered]
        .iter()
        .map(|b| b.len)
        .sum()
}

fn expert_tensors(f: &Ffn) -> Vec<&TensorInfo> {
    match f {
        Ffn::Dense { .. } => Vec::new(),
        Ffn::Moe { gate, up, down, .. } => vec![gate, up, down],
    }
}

/// Views of the mapped file, split where one buffer would exceed the device limit.
fn map_file(gpu: &Gpu, m: &HostModel, views: &mut Vec<Buf>, places: &mut HashMap<String, At>) -> Result<(), String> {
    let base = m.gguf.mmap.as_slice().as_ptr() as *mut u8;
    let mut mats: Vec<&TensorInfo> = m.layers.iter().flat_map(|l| l.mats()).chain([&m.out]).collect();
    mats.sort_by_key(|t| t.file_offset);
    let limit = gpu.max_buffer() / PAGE * PAGE;
    let mut i = 0;
    while i < mats.len() {
        let start = mats[i].file_offset as usize / PAGE * PAGE;
        let end = |t: &TensorInfo| (t.file_offset as usize + t.nbytes).next_multiple_of(PAGE);
        let n = mats[i..].iter().take_while(|t| end(t) - start <= limit).count();
        if n == 0 {
            return Err(format!("{} is larger than the biggest Metal buffer", mats[i].name));
        }
        let view = gpu.wrap(unsafe { base.add(start) }, end(mats[i + n - 1]) - start)?;
        for t in &mats[i..i + n] {
            places.insert(t.name.clone(), view.at(t.file_offset as usize - start));
        }
        views.push(view);
        i += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cpu_gqa_attention_head_slice_ex;
    use crate::quant::{dequantize_row, f32_slice_to_f16_fast};
    use crate::tests::{make_random_quant_row, pseudo_rng};

    const TYPES: [GgmlType; 12] = [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::F16,
        GgmlType::F32,
    ];

    /// GitHub's macOS machines have no Apple silicon GPU to test on. Kernels that do not compile are
    /// a failure, not a reason to skip.
    fn test_gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(e) if e.contains("did not compile") => panic!("{e}"),
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    #[test]
    fn matrix_kernels_match_the_scalar_reference_at_every_batch_size() {
        let Some(gpu) = test_gpu() else { return };
        let (n, k, max) = (70usize, 512usize, 45usize);
        let mut seed = 0x1234_5678_9ABC_DEF0;
        let x: Vec<f32> = (0..k * max).map(|_| pseudo_rng(&mut seed)).collect();
        let xb = gpu.alloc_f32(&x).unwrap();
        for ty in TYPES {
            let mut w = Vec::new();
            let mut want = vec![0.0f32; n * max];
            let mut size = vec![0.0f32; n * max];
            let mut row = vec![0.0f32; k];
            for r in 0..n {
                let bytes = make_random_quant_row(ty, k, &mut seed);
                dequantize_row(ty, &bytes, &mut row);
                w.extend(bytes);
                for b in 0..max {
                    let p = row.iter().zip(&x[b * k..]).map(|(a, b)| a * b);
                    want[b * n + r] = p.clone().sum();
                    size[b * n + r] = p.map(f32::abs).sum();
                }
            }
            let wb = gpu.alloc(w.len()).unwrap();
            wb.slice::<u8>()[..w.len()].copy_from_slice(&w);
            let m = Mat { at: wb.at(0), f: format_of(ty).unwrap(), n, k, row_bytes: ty.row_bytes(k) };
            let run = |b: usize| {
                let y = gpu.alloc(n * b * 4).unwrap();
                let p = gpu.begin();
                m.mul(&p, m.at, xb.at(0), y.at(0), b);
                p.finish().unwrap();
                y.slice::<f32>()[..n * b].to_vec()
            };
            let most = run(MV_MAX);
            for b in [1, 2, 5, 13, MV_MAX, 17, 32, max] {
                let y = run(b);
                // `mm` works in half precision, like llama.cpp's.
                let tol = if b <= MV_MAX { 2e-6 } else { 1e-3 };
                for i in 0..n * b {
                    assert!((y[i] - want[i]).abs() <= tol * size[i].max(1.0), "{ty:?} b={b} i={i}: {} vs {}", y[i], want[i]);
                }
                if b <= MV_MAX {
                    assert!(y[..] == most[..n * b], "{ty:?}: batch {b} is not bit-identical");
                }
            }
        }
    }

    #[test]
    fn both_attention_kernels_match_the_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let (heads, kv, cap, pos0, b) = (6usize, 2usize, 128usize, 37usize, 21usize);
        for hd in [32usize, 64, 96, 128, 192, 256] {
            let mut seed = 77 + hd as u64;
            let mut half = |n: usize| {
                let f: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed)).collect();
                let mut h = vec![0u16; n];
                f32_slice_to_f16_fast(&f, &mut h);
                let buf = gpu.alloc(n * 2).unwrap();
                buf.slice::<u16>()[..n].copy_from_slice(&h);
                (buf, h)
            };
            let (kb, kh) = half(kv * cap * hd);
            let (vb, vh) = half(kv * cap * hd);
            // Batch rows are padded to eight, as in the model's scratch buffers.
            let (qh, q16) = half(b.next_multiple_of(8) * heads * hd);
            let q: Vec<f32> = q16.iter().map(|&h| crate::quant::f16_to_f32(h)).collect();
            let qb = gpu.alloc_f32(&q).unwrap();
            let a = AttnArgs {
                heads: heads as i32,
                group: (heads / kv) as i32,
                hd: hd as i32,
                pos0: pos0 as i32,
                b: b as i32,
                cap: cap as i32,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let (y1, y2) = (gpu.alloc(q.len() * 4).unwrap(), gpu.alloc(q.len() * 4).unwrap());
            let p = gpu.begin();
            let seats = gpu.alloc(b * size_of::<Seat>()).unwrap();
            for (i, s) in seats.slice::<Seat>()[..b].iter_mut().enumerate() {
                *s = Seat { pos: (pos0 + i) as i32, base: 0 };
            }
            p.groups((attn_vec(hd).unwrap(), [0; 3]), &a, &[qb.at(0), kb.at(0), vb.at(0), y1.at(0), seats.at(0)], &[(32 + 16 * hd) * 4], heads, b, 512);
            let key = ("attn_mat", [hd as i32 / 8, 0, 0]);
            p.groups(key, &a, &[qh.at(0), kb.at(0), vb.at(0), y2.at(0)], &[ATTN_MAT_BYTES], heads, b.div_ceil(32), 128);
            p.finish().unwrap();
            let (mut want, mut scores) = (vec![0.0f32; hd], vec![0.0f32; cap]);
            for i in 0..b * heads {
                let g = (i % heads) / (heads / kv) * cap * hd..;
                let r = i * hd..(i + 1) * hd;
                cpu_gqa_attention_head_slice_ex(
                    &q[r.clone()], &kh[g.clone()], &vh[g], 1, 0, hd, 0, pos0 + i / heads, a.scale, 0.0, &mut want, &mut scores,
                );
                for (name, y, tol) in [("vec", &y1, 1e-5), ("mat", &y2, 2e-3)] {
                    for (g, w) in y.slice::<f32>()[r.clone()].iter().zip(&want) {
                        assert!((g - w).abs() < tol, "{name} hd={hd} row {i}: {g} vs {w}");
                    }
                }
            }
        }
    }

    /// `BRUTAL_TEST_MODEL=model.gguf cargo test --release slots -- --ignored`
    #[test]
    #[ignore = "needs a model file"]
    fn slots_do_not_influence_each_other() {
        let path = std::env::var("BRUTAL_TEST_MODEL").unwrap();
        let opts = LoadOptions { max_ctx: 512, slots: 3, ..Default::default() };
        let mut m = MetalModel::load(HostModel::open(&path, 512).unwrap(), &opts).unwrap();
        let mut stats = RunStats::default();
        let prompts: Vec<Vec<u32>> = [40u32, 7, 100].iter().map(|&n| (0..n).map(|i| 100 + i * n).collect()).collect();
        let bits = |m: &mut MetalModel, row: usize| m.logits_row_mut(row).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        // Alone, one after the other, then three more tokens each.
        let mut alone = Vec::new();
        for p in &prompts {
            m.reset_cache().unwrap();
            m.forward_tokens(p, false, false, &mut stats).unwrap();
            for t in 0..3 {
                m.forward_tokens(&[500 + t], true, false, &mut stats).unwrap();
                alone.push(bits(&mut m, 0));
            }
        }
        for (i, p) in prompts.iter().enumerate() {
            m.use_slot(i);
            m.reset_cache().unwrap();
            m.forward_tokens(p, false, false, &mut stats).unwrap();
        }
        // Save and restore one of them on the way.
        m.use_slot(1);
        let saved = m.save_kv(7).unwrap();
        m.load_kv(&vec![0; m.kv_bytes(9)], 9, 9);
        m.load_kv(&saved, 7, 7);
        for t in 0..3 {
            m.forward_slots(&[(2, 500 + t), (0, 500 + t), (1, 500 + t)], &mut stats).unwrap();
            for (row, slot) in [2, 0, 1].into_iter().enumerate() {
                assert!(bits(&mut m, row) == alone[slot * 3 + t as usize], "slot {slot}, token {t}");
            }
        }
    }

    /// `cargo test --release mv_bandwidth -- --ignored --nocapture`, on an idle machine.
    #[test]
    #[ignore = "measures speed"]
    fn mv_bandwidth() {
        let gpu = Gpu::new().unwrap();
        let k = 2048usize;
        let xb = gpu.alloc(k * 4 * 512).unwrap();
        xb.slice::<f32>().fill(0.5);
        for ty in TYPES {
            let rb = ty.row_bytes(k);
            let n = (200 << 20) / rb / 64 * 64;
            let wb = gpu.alloc(n * rb).unwrap();
            wb.slice::<u8>().fill(0x11);
            let m = Mat { at: wb.at(0), f: format_of(ty).unwrap(), n, k, row_bytes: rb };
            let mut line = format!("{:6}", ty.name());
            for b in [1usize, 2, 4, 8, 16, 512] {
                // The large batch only takes a slice of the rows.
                let m = if b == 512 { Mat { n: n / 256 * 2, ..m } } else { m };
                let y = gpu.alloc(m.n * b * 4).unwrap();
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let p = gpu.begin();
                    m.mul(&p, m.at, xb.at(0), y.at(0), b);
                    let cb = msg![Id; p.cb, "retain"];
                    p.finish().unwrap();
                    best = best.min(msg![f64; cb, "GPUEndTime"] - msg![f64; cb, "GPUStartTime"]);
                    unsafe { objc_release(cb) };
                }
                let gmac = (m.n * k * b) as f64 / best / 1e9;
                line += &format!(" | b={b}: {:6.1} GB/s {gmac:6.0} Gmac/s", (m.n * rb) as f64 / best / 1e9);
            }
            println!("{line}");
        }
    }
}
