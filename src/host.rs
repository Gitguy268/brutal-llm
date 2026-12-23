//! Model layout shared by the CPU and Metal backends, and the CPU backend itself.
//!
//! Architectures: llama, qwen2, qwen3 and qwen3moe. The CPU backend reads weights through the
//! file mapping, so a model larger than memory is paged in by the OS.
use std::sync::Arc;
use std::time::Instant;

use crate::engine::Engine;
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::{ModelConfig, cpu_apply_rope_head_ex, cpu_gqa_attention_head_slice_ex};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes};
use crate::quant::{CpuPool, CpuQ8Block, dequantize_row, f32_slice_to_f16_fast, quantize_f32_to_cpu_q8};
use crate::tokenizer::Tokenizer;

pub enum Ffn {
    Dense { gate: TensorInfo, up: TensorInfo, down: TensorInfo },
    Moe { route: TensorInfo, gate: TensorInfo, up: TensorInfo, down: TensorInfo },
}

pub struct Layer {
    pub attn_norm: TensorInfo,
    pub q: TensorInfo,
    pub k: TensorInfo,
    pub v: TensorInfo,
    pub o: TensorInfo,
    pub q_bias: Option<TensorInfo>,
    pub k_bias: Option<TensorInfo>,
    pub v_bias: Option<TensorInfo>,
    pub q_norm: Option<TensorInfo>,
    pub k_norm: Option<TensorInfo>,
    pub ffn_norm: TensorInfo,
    pub ffn: Ffn,
}

impl Layer {
    /// Every weight matrix of the layer.
    pub fn mats(&self) -> Vec<&TensorInfo> {
        let mut m = vec![&self.q, &self.k, &self.v, &self.o];
        match &self.ffn {
            Ffn::Dense { gate, up, down } => m.extend([gate, up, down]),
            Ffn::Moe { route, gate, up, down } => m.extend([route, gate, up, down]),
        }
        m
    }
}

pub struct HostModel {
    pub gguf: GgufFile,
    pub cfg: ModelConfig,
    pub tokenizer: Arc<Tokenizer>,
    pub emb: TensorInfo,
    pub out_norm: TensorInfo,
    pub out: TensorInfo,
    pub layers: Vec<Layer>,
    rope_factors: Option<Vec<f32>>,
}

impl HostModel {
    pub fn supports(gguf: &GgufFile) -> bool {
        matches!(gguf.arch(), "llama" | "qwen2" | "qwen3" | "qwen3moe")
    }

    pub fn open(path: &str, max_ctx: usize) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        if !Self::supports(&gguf) {
            return Err(format!(
                "Architecture '{}' only runs on the CUDA backend. The CPU and Metal backends support llama, qwen2, qwen3 and qwen3moe.",
                gguf.arch()
            ));
        }
        let cfg = ModelConfig::from_gguf(&gguf, max_ctx)?;
        if cfg.kv_heads_per_layer.iter().any(|&h| h != cfg.n_kv_heads) || cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err("Unsupported GGUF: layers with different attention.head_count_kv".into());
        }
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let mut used = std::collections::HashSet::new();
        let mut opt = |name: String, dims: &[usize]| -> Result<Option<TensorInfo>, String> {
            let Some(t) = gguf.tensors.get(&name) else { return Ok(None) };
            let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).chain(std::iter::repeat(1)).take(3).collect();
            let want: Vec<usize> = dims.iter().copied().chain(std::iter::repeat(1)).take(3).collect();
            if got != want {
                return Err(format!("Corrupted GGUF: {name} is {got:?}, expected {want:?}"));
            }
            used.insert(name);
            Ok(Some(t.clone()))
        };
        let need = |t: Option<TensorInfo>, name: &str| t.ok_or_else(|| format!("Corrupted GGUF: missing tensor {name}"));

        let (dim, q_dim, kv_dim) = (cfg.dim, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
        let emb = need(opt("token_embd.weight".into(), &[dim, cfg.vocab_size])?, "token_embd.weight")?;
        let out_norm = need(opt("output_norm.weight".into(), &[dim])?, "output_norm.weight")?;
        let out = opt("output.weight".into(), &[dim, cfg.vocab_size])?.unwrap_or_else(|| emb.clone());
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let mut req = |s: &str, dims: &[usize]| {
                let name = format!("blk.{l}.{s}");
                need(opt(name.clone(), dims)?, &name)
            };
            let moe = gguf.has_tensor(&format!("blk.{l}.ffn_gate_inp.weight"));
            let ffn = if moe {
                let (n, f) = (cfg.n_experts, cfg.expert_ffn_dim);
                if cfg.n_experts_used == 0 || cfg.n_experts_used > n.min(16) {
                    return Err(format!("Unsupported expert counts: {} of {n}", cfg.n_experts_used));
                }
                Ffn::Moe {
                    route: req("ffn_gate_inp.weight", &[dim, n])?,
                    gate: req("ffn_gate_exps.weight", &[dim, f, n])?,
                    up: req("ffn_up_exps.weight", &[dim, f, n])?,
                    down: req("ffn_down_exps.weight", &[f, dim, n])?,
                }
            } else {
                Ffn::Dense {
                    gate: req("ffn_gate.weight", &[dim, cfg.ffn_dim])?,
                    up: req("ffn_up.weight", &[dim, cfg.ffn_dim])?,
                    down: req("ffn_down.weight", &[cfg.ffn_dim, dim])?,
                }
            };
            layers.push(Layer {
                attn_norm: req("attn_norm.weight", &[dim])?,
                q: req("attn_q.weight", &[dim, q_dim])?,
                k: req("attn_k.weight", &[dim, kv_dim])?,
                v: req("attn_v.weight", &[dim, kv_dim])?,
                o: req("attn_output.weight", &[q_dim, dim])?,
                ffn_norm: req("ffn_norm.weight", &[dim])?,
                ffn,
                q_bias: opt(format!("blk.{l}.attn_q.bias"), &[q_dim])?,
                k_bias: opt(format!("blk.{l}.attn_k.bias"), &[kv_dim])?,
                v_bias: opt(format!("blk.{l}.attn_v.bias"), &[kv_dim])?,
                q_norm: opt(format!("blk.{l}.attn_q_norm.weight"), &[cfg.head_dim])?,
                k_norm: opt(format!("blk.{l}.attn_k_norm.weight"), &[cfg.head_dim])?,
            });
        }
        // A tensor nobody reads means the file describes a model this code would get wrong.
        if let Some(name) = gguf.tensors.keys().find(|n| !used.contains(*n) && !n.starts_with("rope_f")) {
            return Err(format!("Unsupported GGUF: this backend does not know tensor {name}"));
        }
        let rope_name = ["rope_factors_long.weight", "rope_factors_short.weight", "rope_freqs.weight"]
            .into_iter()
            .find(|n| gguf.has_tensor(n) && (!n.contains("long") || cfg.max_seq_len > cfg.rope_orig_ctx));
        let rope_factors = match rope_name {
            Some(n) => Some(floats(&gguf, gguf.tensor(n)?)),
            None => None,
        };
        Ok(Self { cfg, tokenizer, emb, out_norm, out, layers, rope_factors, gguf })
    }

    /// Keys and values of `n` positions, as halves.
    pub fn kv_bytes(&self, n: usize) -> usize {
        self.cfg.n_layers * 2 * self.cfg.n_kv_heads * self.cfg.head_dim * 2 * n
    }

    pub fn is_moe(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe { .. }))
    }

    /// Token embeddings, one row per token.
    pub fn embed(&self, tokens: &[u32], out: &mut [f32]) -> Result<(), String> {
        let (dim, row) = (self.cfg.dim, self.emb.ggml_type.row_bytes(self.cfg.dim));
        let bytes = self.gguf.tensor_bytes(&self.emb);
        for (&t, o) in tokens.iter().zip(out.chunks_exact_mut(dim)) {
            let t = t as usize;
            if t >= self.cfg.vocab_size {
                return Err(format!("Token id {t} is outside the vocabulary ({})", self.cfg.vocab_size));
            }
            dequantize_row(self.emb.ggml_type, &bytes[t * row..(t + 1) * row], o);
        }
        Ok(())
    }

    /// (cos, sin) for every pair of a head, one row per position from `pos` on.
    pub fn rope_table(&self, pos: usize, rows: usize, out: &mut [f32]) {
        let hd = self.cfg.head_dim;
        for (b, o) in out.chunks_exact_mut(hd).take(rows).enumerate() {
            // Rotating (1, 0) yields (cos, sin), with every scaling rule applied by the shared helper.
            let mut v = vec![0.0f32; hd];
            let (first, second): (fn(usize, usize) -> usize, fn(usize, usize) -> usize) =
                if self.cfg.rope_mode == 1 { (|i, _| 2 * i, |i, _| 2 * i + 1) } else { (|i, _| i, |i, h| i + h) };
            for i in 0..hd / 2 {
                v[first(i, hd / 2)] = 1.0;
            }
            let c = &self.cfg;
            cpu_apply_rope_head_ex(&mut v, pos + b, c, c.rope_base, c.rope_freq_scale, self.rope_factors.as_deref());
            for i in 0..hd / 2 {
                o[2 * i] = v[first(i, hd / 2)];
                o[2 * i + 1] = v[second(i, hd / 2)];
            }
        }
    }
}

pub fn floats(gguf: &GgufFile, t: &TensorInfo) -> Vec<f32> {
    let n = t.dims.iter().product::<u64>() as usize;
    let mut v = vec![0.0; n];
    dequantize_row(t.ggml_type, gguf.tensor_bytes(t), &mut v);
    v
}

/// Index of the largest value; the first one wins a tie.
pub fn argmax(v: &[f32]) -> u32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let chunks = v.chunks_exact(16);
    let tail = chunks.remainder().iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for c in chunks {
        for (l, &x) in lanes.iter_mut().zip(c) {
            *l = if x > *l { x } else { *l };
        }
    }
    let m = lanes.into_iter().fold(tail, f32::max);
    v.iter().position(|&x| x == m).unwrap_or(0) as u32
}

pub fn check_batch(tokens: &[u32], pos: usize, max_seq: usize, max_batch: usize) -> Result<(), String> {
    if tokens.is_empty() || tokens.len() > max_batch {
        return Err(format!("Batch of {} tokens (allowed: 1..={max_batch})", tokens.len()));
    }
    if pos + tokens.len() > max_seq {
        return Err(format!("Context is full: {pos} + {} tokens, limit {max_seq} (raise --ctx)", tokens.len()));
    }
    Ok(())
}

/// Most vectors `CpuPool::matmul_quant_batch` takes at once.
const CPU_BATCH: usize = 16;

struct CpuLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    /// One head after the other, `max_seq` positions each.
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
}

pub struct CpuModel {
    m: HostModel,
    pool: CpuPool,
    layers: Vec<CpuLayer>,
    out_norm: Vec<f32>,
    pos: usize,
    logits: Vec<f32>,
}

fn rms_norm(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let sc = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(g) {
        *o = v * sc * w;
    }
}

fn norm_rows(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (o, r) in out.chunks_exact_mut(g.len()).zip(x.chunks_exact(g.len())) {
        rms_norm(r, g, eps, o);
    }
    out
}

fn mul(pool: &CpuPool, t: &TensorInfo, w: &[u8], bias: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
    let xs: Vec<&[f32]> = x.chunks_exact(k).collect();
    let q8: Vec<Vec<CpuQ8Block>> = xs
        .iter()
        .map(|r| {
            let mut v = Vec::new();
            quantize_f32_to_cpu_q8(r, &mut v);
            v
        })
        .collect();
    let q8: Vec<&[CpuQ8Block]> = q8.iter().map(|v| v.as_slice()).collect();
    let mut out = vec![0.0; n * xs.len()];
    for (c, o) in out.chunks_mut(n * CPU_BATCH).enumerate() {
        let r = c * CPU_BATCH..(c * CPU_BATCH + o.len() / n);
        pool.matmul_quant_batch(t.ggml_type, w, bias, n, k, &xs[r.clone()], &q8[r], o);
    }
    out
}

fn swiglu(g: &mut [f32], u: &[f32]) {
    for (g, &u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, &y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

/// The `k` most likely experts and their weights; ties go to the lower index.
fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top = logits[ids[0]];
    let sum: f32 = ids[..k].iter().map(|&i| (logits[i] - top).exp()).sum();
    ids[..k].iter().map(|&i| (i, (logits[i] - top).exp() / sum)).collect()
}

impl CpuModel {
    pub fn load(m: HostModel, threads: usize) -> Result<Self, String> {
        let threads = if threads > 0 { threads } else { std::thread::available_parallelism().map_or(4, |n| n.get()) };
        let kv = m.cfg.n_kv_heads * m.cfg.max_seq_len * m.cfg.head_dim;
        let f = |t: &TensorInfo| floats(&m.gguf, t);
        let fo = |t: &Option<TensorInfo>| t.as_ref().map(f);
        let layers = m
            .layers
            .iter()
            .map(|l| CpuLayer {
                attn_norm: f(&l.attn_norm),
                ffn_norm: f(&l.ffn_norm),
                q_norm: fo(&l.q_norm),
                k_norm: fo(&l.k_norm),
                q_bias: fo(&l.q_bias),
                k_bias: fo(&l.k_bias),
                v_bias: fo(&l.v_bias),
                k_cache: vec![0; kv],
                v_cache: vec![0; kv],
            })
            .collect();
        Ok(Self { out_norm: f(&m.out_norm), layers, pool: CpuPool::new(threads), pos: 0, logits: Vec::new(), m })
    }

    fn attention(&mut self, l: usize, h: &[f32], rope: &[f32]) -> Vec<f32> {
        let (c, t, s) = (&self.m.cfg, &self.m.layers[l], &mut self.layers[l]);
        let (hd, cap, pos0, b) = (c.head_dim, c.max_seq_len, self.pos, h.len() / c.dim);
        let bytes = |t| self.m.gguf.tensor_bytes(t);
        let mut q = mul(&self.pool, &t.q, bytes(&t.q), s.q_bias.as_deref(), h);
        let mut k = mul(&self.pool, &t.k, bytes(&t.k), s.k_bias.as_deref(), h);
        let v = mul(&self.pool, &t.v, bytes(&t.v), s.v_bias.as_deref(), h);
        let head = |v: &mut [f32], norm: &Option<Vec<f32>>, row: usize| {
            if let Some(g) = norm {
                let x = v.to_vec();
                rms_norm(&x, g, c.rms_eps, v);
            }
            let cs = &rope[row * hd..(row + 1) * hd];
            for i in 0..hd / 2 {
                let (a, z) = if c.rope_mode == 1 { (2 * i, 2 * i + 1) } else { (i, i + hd / 2) };
                let (p, q) = (v[a], v[z]);
                v[a] = p * cs[2 * i] - q * cs[2 * i + 1];
                v[z] = p * cs[2 * i + 1] + q * cs[2 * i];
            }
        };
        for (i, x) in q.chunks_exact_mut(hd).enumerate() {
            head(x, &s.q_norm, i / c.n_heads);
        }
        for (i, x) in k.chunks_exact_mut(hd).enumerate() {
            head(x, &s.k_norm, i / c.n_kv_heads);
            let at = ((i % c.n_kv_heads) * cap + pos0 + i / c.n_kv_heads) * hd;
            f32_slice_to_f16_fast(x, &mut s.k_cache[at..at + hd]);
            f32_slice_to_f16_fast(&v[i * hd..(i + 1) * hd], &mut s.v_cache[at..at + hd]);
        }
        let mut a = vec![0.0f32; q.len()];
        let out = a.as_mut_ptr() as usize;
        let (group, heads) = (c.n_heads / c.n_kv_heads, c.n_heads);
        self.pool.parallel_for(|tid, nt| {
            let mut scores = vec![0.0; pos0 + b];
            for i in (tid..b * heads).step_by(nt) {
                let kh = (i % heads) / group * cap * hd;
                let r = kh..kh + cap * hd;
                // Every (row, head) index belongs to exactly one thread.
                let o = unsafe { std::slice::from_raw_parts_mut((out as *mut f32).add(i * hd), hd) };
                cpu_gqa_attention_head_slice_ex(
                    &q[i * hd..(i + 1) * hd],
                    &s.k_cache[r.clone()],
                    &s.v_cache[r],
                    1,
                    0,
                    hd,
                    0,
                    pos0 + i / heads,
                    c.attn_scale,
                    0.0,
                    o,
                    &mut scores,
                );
            }
        });
        mul(&self.pool, &t.o, bytes(&t.o), None, &a)
    }

    fn feed_forward(&self, l: usize, h: &[f32]) -> Vec<f32> {
        let c = &self.m.cfg;
        let bytes = |t| self.m.gguf.tensor_bytes(t);
        match &self.m.layers[l].ffn {
            Ffn::Dense { gate, up, down } => {
                let mut g = mul(&self.pool, gate, bytes(gate), None, h);
                swiglu(&mut g, &mul(&self.pool, up, bytes(up), None, h));
                mul(&self.pool, down, bytes(down), None, &g)
            }
            Ffn::Moe { route: r, gate, up, down } => {
                let (dim, k) = (c.dim, c.n_experts_used);
                let logits = mul(&self.pool, r, bytes(r), None, h);
                let picks: Vec<_> = logits.chunks_exact(c.n_experts).map(|r| route(r, k)).collect();
                let mut parts = vec![0.0f32; picks.len() * k * dim];
                for e in 0..c.n_experts {
                    let rows: Vec<(usize, usize)> = picks
                        .iter()
                        .enumerate()
                        .flat_map(|(b, p)| p.iter().position(|x| x.0 == e).map(|j| (b, j)))
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    let x: Vec<f32> = rows.iter().flat_map(|&(b, _)| &h[b * dim..(b + 1) * dim]).copied().collect();
                    let w = |t: &TensorInfo| {
                        let n = t.nbytes / c.n_experts;
                        &self.m.gguf.tensor_bytes(t)[e * n..(e + 1) * n]
                    };
                    let mut g = mul(&self.pool, gate, w(gate), None, &x);
                    swiglu(&mut g, &mul(&self.pool, up, w(up), None, &x));
                    let y = mul(&self.pool, down, w(down), None, &g);
                    for (&(b, j), y) in rows.iter().zip(y.chunks_exact(dim)) {
                        parts[(b * k + j) * dim..][..dim].copy_from_slice(y);
                    }
                }
                // Summed in routing order, so the result does not depend on the batch.
                let mut out = vec![0.0; h.len()];
                for (i, y) in parts.chunks_exact(dim).enumerate() {
                    let w = picks[i / k][i % k].1;
                    for (o, &y) in out[i / k * dim..][..dim].iter_mut().zip(y) {
                        *o += w * y;
                    }
                }
                out
            }
        }
    }
}

impl Engine for CpuModel {
    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        _greedy_only: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        let t0 = Instant::now();
        check_batch(tokens, self.pos, self.m.cfg.max_seq_len, CPU_BATCH)?;
        let (dim, eps, b) = (self.m.cfg.dim, self.m.cfg.rms_eps, tokens.len());
        let mut x = vec![0.0; b * dim];
        self.m.embed(tokens, &mut x)?;
        let mut rope = vec![0.0; b * self.m.cfg.head_dim];
        self.m.rope_table(self.pos, b, &mut rope);
        for l in 0..self.layers.len() {
            let h = norm_rows(&x, &self.layers[l].attn_norm, eps);
            add(&mut x, &self.attention(l, &h, &rope));
            let h = norm_rows(&x, &self.layers[l].ffn_norm, eps);
            add(&mut x, &self.feed_forward(l, &h));
        }
        let rows = if is_decode { b } else { 1 };
        let h = norm_rows(&x[(b - rows) * dim..], &self.out_norm, eps);
        self.logits = mul(&self.pool, &self.m.out, self.m.gguf.tensor_bytes(&self.m.out), None, &h);
        self.pos += b;
        if is_decode {
            stats.t_cpu_experts_s += dur_s(t0.elapsed());
        }
        Ok((Some(self.argmax_row(rows - 1)), rows))
    }
    fn argmax_row(&self, row: usize) -> u32 {
        let v = self.m.cfg.vocab_size;
        argmax(&self.logits[row * v..(row + 1) * v])
    }
    fn logits_row_mut(&mut self, row: usize) -> &mut [f32] {
        let v = self.m.cfg.vocab_size;
        &mut self.logits[row * v..(row + 1) * v]
    }
    fn rollback_kv(&mut self, new_pos: usize) {
        self.pos = self.pos.min(new_pos);
    }
    fn reset_cache(&mut self) -> Result<(), String> {
        self.pos = 0;
        Ok(())
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_seq(&self) -> usize {
        self.m.cfg.max_seq_len
    }
    fn max_batch(&self) -> usize {
        CPU_BATCH
    }
    fn save_kv(&self, n: usize) -> Option<Vec<u8>> {
        let (cap, hd) = (self.m.cfg.max_seq_len, self.m.cfg.head_dim);
        let caches = self.layers.iter().flat_map(|l| [&l.k_cache, &l.v_cache]);
        Some(caches.flat_map(|c| c.chunks_exact(cap * hd)).flat_map(|h| &h[..n * hd]).flat_map(|v| v.to_le_bytes()).collect())
    }
    fn load_kv(&mut self, saved: &[u8], n: usize, keep: usize) {
        let (cap, hd) = (self.m.cfg.max_seq_len, self.m.cfg.head_dim);
        assert!(saved.len() == self.m.kv_bytes(n) && keep <= n && keep <= cap);
        let caches = self.layers.iter_mut().flat_map(|l| [&mut l.k_cache, &mut l.v_cache]);
        for (head, s) in caches.flat_map(|c| c.chunks_exact_mut(cap * hd)).zip(saved.chunks_exact(n * hd * 2)) {
            for (o, b) in head[..keep * hd].iter_mut().zip(s.chunks_exact(2)) {
                *o = u16::from_le_bytes([b[0], b[1]]);
            }
        }
        self.pos = keep;
    }
    fn kv_bytes(&self, n: usize) -> usize {
        self.m.kv_bytes(n)
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.m.tokenizer
    }
    fn update_peak_mem(&self, stats: &mut RunStats) {
        stats.peak_ram_bytes = stats.peak_ram_bytes.max(get_process_ram_bytes().1);
    }
}
