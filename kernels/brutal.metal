// Metal kernels for brutal-llm, compiled at startup by src/metal.rs.
//
// `mv` multiplies a quantized matrix with up to 16 vectors while reading the weights once. Every
// vector goes through the same operations in the same order whatever the batch size, so a token
// verified in a batch gets bit-identical logits to a token decoded alone. That is what makes
// speculative decoding lossless here, and why this file is compiled with safe math.
//
// `mm` (prompt processing) follows the layout of llama.cpp's kernel_mul_mm (MIT, see NOTICE).
#include <metal_stdlib>
using namespace metal;

constant int FC_A [[function_constant(0)]];
constant int FC_B [[function_constant(1)]];
constant int FC_C [[function_constant(2)]];

// ---------------------------------------------------------------------------------------------
// Weight formats. load(block, i) returns weights 8*i .. 8*i+7 of a block as s*q + m.
// ---------------------------------------------------------------------------------------------
struct W8 {
    float4 a, b;
    float s, m;
};

// GGUF blocks are only 2-byte aligned for some formats.
inline uint ld4(device const uchar * p) {
    return as_type<uint>(ushort2(*(device const packed_ushort2 *) p));
}
inline float4 u4(uint v) { return float4(as_type<uchar4>(v)); }
inline float hf(device const uchar * p) { return float(*(device const half *) p); }

// 6-bit scale and min of 32-weight group j in Q4_K and Q5_K.
inline float2 k4_scale(device const uchar * s, uint j) {
    return j < 4 ? float2(s[j] & 63, s[j + 4] & 63)
                 : float2((s[j + 4] & 15) | ((s[j - 4] & 0xC0) >> 2), (s[j + 4] >> 4) | ((s[j] & 0xC0) >> 2));
}

struct Q4K {
    static constant constexpr int BS = 256, BYTES = 144;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4;
        const float2 sm = k4_scale(p + 4, j);
        device const uchar * q = p + 16 + 32 * (j / 2) + 8 * (t % 4);
        const uint sh = 4 * (j & 1);
        return { u4((ld4(q) >> sh) & 0x0F0F0F0F), u4((ld4(q + 4) >> sh) & 0x0F0F0F0F), hf(p) * sm.x, -hf(p + 2) * sm.y };
    }
};

struct Q5K {
    static constant constexpr int BS = 256, BYTES = 176;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4);
        const float2 sm = k4_scale(p + 4, j);
        device const uchar * h = p + 16 + i;
        device const uchar * q = p + 48 + 32 * (j / 2) + i;
        const uint sh = 4 * (j & 1);
        const uint a = ((ld4(q) >> sh) & 0x0F0F0F0F) | (((ld4(h) >> j) & 0x01010101) << 4);
        const uint b = ((ld4(q + 4) >> sh) & 0x0F0F0F0F) | (((ld4(h + 4) >> j) & 0x01010101) << 4);
        return { u4(a), u4(b), hf(p) * sm.x, -hf(p + 2) * sm.y };
    }
};

struct Q6K {
    static constant constexpr int BS = 256, BYTES = 210;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4), half_ = j / 4, g = j % 4;
        device const uchar * q = p + 64 * half_ + 32 * (g & 1) + i;
        device const uchar * h = p + 128 + 32 * half_ + i;
        const uint sh = 4 * (g >> 1), hs = 2 * g;
        const uint a = ((ld4(q) >> sh) & 0x0F0F0F0F) | (((ld4(h) >> hs) & 0x03030303) << 4);
        const uint b = ((ld4(q + 4) >> sh) & 0x0F0F0F0F) | (((ld4(h + 4) >> hs) & 0x03030303) << 4);
        const float s = hf(p + 208) * float(((device const char *) (p + 192))[t / 2]);
        return { u4(a), u4(b), s, -32.0f * s };
    }
};

struct Q2K {
    static constant constexpr int BS = 256, BYTES = 84;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4;
        const uchar sc = p[t / 2];
        device const uchar * q = p + 16 + 32 * (j / 4) + 8 * (t % 4);
        const uint sh = 2 * (j % 4);
        return { u4((ld4(q) >> sh) & 0x03030303), u4((ld4(q + 4) >> sh) & 0x03030303),
                 hf(p + 80) * float(sc & 15), -hf(p + 82) * float(sc >> 4) };
    }
};

struct Q3K {
    static constant constexpr int BS = 256, BYTES = 110;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4), k = t / 2;
        device const uchar * q = p + 32 + 32 * (j / 4) + i;
        device const uchar * h = p + i;
        const uint sh = 2 * (j % 4);
        const uint a = ((ld4(q) >> sh) & 0x03030303) | (((ld4(h) >> j) & 0x01010101) << 2);
        const uint b = ((ld4(q + 4) >> sh) & 0x03030303) | (((ld4(h + 4) >> j) & 0x01010101) << 2);
        device const uchar * sc = p + 96;
        const int lo = k < 8 ? (sc[k] & 15) : (sc[k - 8] >> 4);
        const int hi = (sc[8 + k % 4] >> (2 * (k / 4))) & 3;
        const float s = hf(p + 108) * float((lo | (hi << 4)) - 32);
        return { u4(a), u4(b), s, -4.0f * s };
    }
};

struct Q8_0 {
    static constant constexpr int BS = 32, BYTES = 34;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 2 + 8 * t;
        return { float4(as_type<char4>(ld4(q))), float4(as_type<char4>(ld4(q + 4))), hf(p), 0.0f };
    }
};

struct Q4_0 {
    static constant constexpr int BS = 32, BYTES = 18;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 2 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        const float d = hf(p);
        return { u4((ld4(q) >> sh) & 0x0F0F0F0F), u4((ld4(q + 4) >> sh) & 0x0F0F0F0F), d, -8.0f * d };
    }
};

struct Q4_1 {
    static constant constexpr int BS = 32, BYTES = 20;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 4 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { u4((ld4(q) >> sh) & 0x0F0F0F0F), u4((ld4(q + 4) >> sh) & 0x0F0F0F0F), hf(p), hf(p + 2) };
    }
};

// Fifth bits of weights 8*t .. 8*t+7, taken from the 32-bit mask in qh.
inline float4 bits16(uchar h, uint at) { return float4((uint4(h) >> (at + uint4(0, 1, 2, 3))) & 1) * 16.0f; }

struct Q5_0 {
    static constant constexpr int BS = 32, BYTES = 22;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 6 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        const float d = hf(p);
        return { u4((ld4(q) >> sh) & 0x0F0F0F0F) + bits16(p[2 + t], 0),
                 u4((ld4(q + 4) >> sh) & 0x0F0F0F0F) + bits16(p[2 + t], 4), d, -16.0f * d };
    }
};

struct Q5_1 {
    static constant constexpr int BS = 32, BYTES = 24;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 8 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { u4((ld4(q) >> sh) & 0x0F0F0F0F) + bits16(p[4 + t], 0),
                 u4((ld4(q + 4) >> sh) & 0x0F0F0F0F) + bits16(p[4 + t], 4), hf(p), hf(p + 2) };
    }
};

struct F16 {
    static constant constexpr int BS = 32, BYTES = 64;
    static W8 load(device const uchar * p, uint t) {
        device const packed_half4 * h = (device const packed_half4 *) (p + 16 * t);
        return { float4(half4(h[0])), float4(half4(h[1])), 1.0f, 0.0f };
    }
};

struct F32 {
    static constant constexpr int BS = 32, BYTES = 128;
    static W8 load(device const uchar * p, uint t) {
        device const packed_float4 * h = (device const packed_float4 *) (p + 32 * t);
        return { float4(h[0]), float4(h[1]), 1.0f, 0.0f };
    }
};

// ---------------------------------------------------------------------------------------------
// Matrix times 1..16 vectors
// ---------------------------------------------------------------------------------------------
struct MulArgs {
    int n;         // rows of W, outputs per vector
    int k;         // columns of W
    int b;         // vectors
    int row_bytes;
};

constant constexpr int MV_ROWS = 4; // weight rows per simdgroup
constant constexpr int MV_SG = 4;   // simdgroups per threadgroup

template <typename Q>
inline void mv_core(constant MulArgs & a, const int nb, device const uchar * w, device const float * x, device float * y,
                    const int row0, const uint t) {
    float acc[MV_ROWS][16];
    for (int r = 0; r < MV_ROWS; r++) {
        for (int b = 0; b < nb; b++) acc[r][b] = 0.0f;
    }
    // One 256-weight block keeps all 32 threads busy; 32-weight blocks are taken eight at a time.
    constexpr bool super = Q::BS == 256;
    const uint sub = super ? t : t % 4;
    const int blocks = a.k / Q::BS;
    const int last = a.n - 1;
    for (int ib = super ? 0 : int(t / 4); ib < blocks; ib += super ? 1 : 8) {
        float4 ya[16], yb[16];
        float sy[16];
        const int at = ib * Q::BS + 8 * int(sub);
        for (int b = 0; b < nb; b++) {
            device const float4 * v = (device const float4 *) (x + b * a.k + at);
            ya[b] = v[0];
            yb[b] = v[1];
            sy[b] = dot(ya[b] + yb[b], float4(1.0f));
        }
        for (int r = 0; r < MV_ROWS; r++) {
            const W8 q = Q::load(w + long(min(row0 + r, last)) * a.row_bytes + ib * Q::BYTES, sub);
            for (int b = 0; b < nb; b++) {
                acc[r][b] = fma(q.s, dot(q.a, ya[b]) + dot(q.b, yb[b]), fma(q.m, sy[b], acc[r][b]));
            }
        }
    }
    for (int r = 0; r < MV_ROWS; r++) {
        for (int b = 0; b < nb; b++) {
            const float v = simd_sum(acc[r][b]);
            if (t == 0 && row0 + r < a.n) y[b * a.n + row0 + r] = v;
        }
    }
}

template <typename Q>
kernel void mv(constant MulArgs & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
               device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
               uint t [[thread_index_in_simdgroup]]) {
    mv_core<Q>(a, FC_A, w, x, y, int(tg * MV_SG + sg) * MV_ROWS, t);
}

// One expert per output row z: weights at w + offs[ids[z]], input row z / FC_B.
template <typename Q>
kernel void mv_id(constant MulArgs & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
                  device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                  device const int * ids [[buffer(4)]], device const ulong * offs [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint t [[thread_index_in_simdgroup]]) {
    const uint z = tg.y;
    mv_core<Q>(a, 1, w + offs[ids[z]], x + long(z / FC_B) * a.k, y + long(z) * a.n, int(tg.x * MV_SG + sg) * MV_ROWS, t);
}

// ---------------------------------------------------------------------------------------------
// Matrix times many vectors, in 64x32 output tiles of 8x8 simdgroup matrices
// ---------------------------------------------------------------------------------------------
template <typename Q>
kernel void mm(constant MulArgs & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
               device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
               threadgroup half * sm [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
               ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half * sa = sm;            // 64 weight rows x 32 columns
    threadgroup half * sb = sm + 64 * 32;  // 32 vectors x 32 columns
    const int r0 = int(tg.y) * 64, r1 = int(tg.x) * 32;
    const int nr0 = min(a.n - r0, 64), nr1 = min(a.b - r1, 32);
    const short row = ti / 2, vec = ti / 4;
    const short part = ti % 2, quarter = ti % 4;

    device const uchar * wr = w + long(r0 + min(int(row), nr0 - 1)) * a.row_bytes;
    device const float * xr = x + long(r1 + min(int(vec), nr1 - 1)) * a.k + 8 * quarter;

    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int at = 0; at < a.k; at += 32) {
        const int c = at + 16 * part;
        device const uchar * blk = wr + (c / Q::BS) * Q::BYTES;
        const uint sub = uint(c % Q::BS) / 8;
        half2x4 v[2];
        for (short i = 0; i < 2; i++) {
            const W8 q = Q::load(blk, sub + i);
            v[i][0] = half4(q.s * q.a + q.m);
            v[i][1] = half4(q.s * q.b + q.m);
        }
        const float4 xa = *(device const float4 *) (xr + at);
        const float4 xb = *(device const float4 *) (xr + at + 4);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 16; i++) {
            sa[64 * (8 * (2 * part + i / 8) + row / 8) + 8 * (i % 8) + row % 8] = v[i / 8][(i / 4) % 2][i % 4];
        }
        threadgroup half4 * sbv = (threadgroup half4 *) (sb + 64 * (4 * quarter + vec / 8) + 8 * (vec % 8));
        sbv[0] = half4(xa);
        sbv[1] = half4(xb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * la = sa + 4 * 64 * (sg % 2);
        threadgroup const half * lb = sb + 2 * 64 * (sg / 2);
        for (short ik = 0; ik < 4; ik++) {
            simdgroup_half8x8 ma[4], mb[2];
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], la + 64 * i, 8);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lb + 64 * i, 8);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            la += 8 * 64;
            lb += 4 * 64;
        }
    }

    if (nr0 == 64 && nr1 == 32) {
        device float * out = y + long(r1 + 16 * (sg >> 1)) * a.n + r0 + 32 * (sg & 1);
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], out + 8 * (i % 4) + 8L * a.n * (i / 4), a.n);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * tmp = (threadgroup float *) sm;
        threadgroup float * out = tmp + 32 * (sg & 1) + 16 * (sg >> 1) * 64;
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], out + 8 * (i % 4) + 8 * 64 * (i / 4), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = ti; j < nr1 * nr0; j += 128) {
            y[long(r1 + j / nr0) * a.n + r0 + j % nr0] = tmp[(j / nr0) * 64 + j % nr0];
        }
    }
}

#define FORMAT(NAME, Q)                                                                 \
    template [[host_name("mv_" NAME)]] kernel decltype(mv<Q>) mv<Q>;                    \
    template [[host_name("mv_id_" NAME)]] kernel decltype(mv_id<Q>) mv_id<Q>;           \
    template [[host_name("mm_" NAME)]] kernel decltype(mm<Q>) mm<Q>;
FORMAT("q4k", Q4K)
FORMAT("q5k", Q5K)
FORMAT("q6k", Q6K)
FORMAT("q2k", Q2K)
FORMAT("q3k", Q3K)
FORMAT("q8_0", Q8_0)
FORMAT("q4_0", Q4_0)
FORMAT("q4_1", Q4_1)
FORMAT("q5_0", Q5_0)
FORMAT("q5_1", Q5_1)
FORMAT("f16", F16)
FORMAT("f32", F32)

// ---------------------------------------------------------------------------------------------
// Normalization, activations, sums
// ---------------------------------------------------------------------------------------------
struct RowArgs {
    int n;
    float eps;
};

// One simdgroup per row.
kernel void rms_norm(constant RowArgs & a [[buffer(0)]], device const float4 * x [[buffer(1)]],
                     device const float4 * g [[buffer(2)]], device float4 * y [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    const uint n4 = a.n / 4, at = row * n4;
    float ss = 0.0f;
    for (uint i = t; i < n4; i += 32) ss += dot(x[at + i], x[at + i]);
    const float sc = 1.0f / sqrt(simd_sum(ss) / float(a.n) + a.eps);
    for (uint i = t; i < n4; i += 32) y[at + i] = x[at + i] * sc * g[i];
}

kernel void swiglu(device float4 * g [[buffer(0)]], device const float4 * u [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    g[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}

kernel void add(device float4 * x [[buffer(0)]], device const float4 * y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}

kernel void add_bias(constant int & n [[buffer(0)]], device float * x [[buffer(1)]], device const float * bias [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    x[i] += bias[i % uint(n)];
}

// ---------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------
struct HeadArgs {
    int heads;
    int hd;
    int pos0;
    int cap;  // positions per head in the KV cache
    float eps;
};

constant bool HEAD_NORM = FC_A != 0;
constant int HEAD_ROPE = FC_B;  // 0 none, 1 split halves, 2 interleaved pairs
constant int HEAD_OUT = FC_C;   // 0 float in place, 1 half copy, 2 KV cache

// Optional RMS norm and rotary embedding of one head, then store. One simdgroup per head.
kernel void head_store(constant HeadArgs & a [[buffer(0)]], device float * x [[buffer(1)]],
                       device const float * g [[buffer(2)]], device const float2 * cs [[buffer(3)]],
                       device half * out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_simdgroup]]) {
    const int b = tg.y, h = tg.x, half_ = a.hd / 2;
    device float * v = x + (b * a.heads + h) * a.hd;
    float sc = 1.0f;
    if (HEAD_NORM) {
        float ss = 0.0f;
        for (int i = t; i < a.hd; i += 32) ss += v[i] * v[i];
        sc = 1.0f / sqrt(simd_sum(ss) / float(a.hd) + a.eps);
    }
    device half * o = HEAD_OUT == 2 ? out + (long(h) * a.cap + a.pos0 + b) * a.hd : out + (b * a.heads + h) * a.hd;
    for (int i = t; i < half_; i += 32) {
        const int i0 = HEAD_ROPE == 2 ? 2 * i : i;
        const int i1 = HEAD_ROPE == 2 ? 2 * i + 1 : i + half_;
        float p = v[i0], q = v[i1];
        if (HEAD_NORM) {
            p *= sc * g[i0];
            q *= sc * g[i1];
        }
        if (HEAD_ROPE != 0) {
            const float2 r = cs[b * half_ + i];
            const float p1 = p * r.x - q * r.y;
            q = p * r.y + q * r.x;
            p = p1;
        }
        if (HEAD_OUT == 0) {
            v[i0] = p;
            v[i1] = q;
        } else {
            o[i0] = half(p);
            o[i1] = half(q);
        }
    }
}

struct AttnArgs {
    int heads;
    int group; // query heads per KV head
    int hd;
    int pos0;
    int b;
    int cap;
    float scale;
};

constant constexpr int ATTN_SG = 16;

// One query and one head per threadgroup: simdgroup s takes keys s, s+16, ... with a running
// softmax, then the partial results are merged.
kernel void attn_vec(constant AttnArgs & a [[buffer(0)]], device const float * q [[buffer(1)]],
                     device const half * kc [[buffer(2)]], device const half * vc [[buffer(3)]],
                     device float * out [[buffer(4)]], threadgroup float * tm [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint t [[thread_index_in_simdgroup]]) {
    const int b = tg.y, h = tg.x, hd = a.hd, per = (hd + 31) / 32;
    const long base = long(h / a.group) * a.cap * hd;
    device const float * qv = q + (b * a.heads + h) * hd;
    const int n = a.pos0 + b + 1;
    float qe[8], oe[8];
    for (int j = 0; j < per; j++) {
        const int e = int(t) + 32 * j;
        qe[j] = e < hd ? qv[e] * a.scale : 0.0f;
        oe[j] = 0.0f;
    }
    float mx = -1e30f, sum = 0.0f;
    for (int i = sg; i < n; i += ATTN_SG) {
        device const half * k = kc + base + long(i) * hd;
        device const half * v = vc + base + long(i) * hd;
        float s = 0.0f;
        for (int j = 0; j < per; j++) {
            const int e = int(t) + 32 * j;
            if (e < hd) s += qe[j] * float(k[e]);
        }
        s = simd_sum(s);
        const float nm = max(mx, s);
        const float f = exp(mx - nm), p = exp(s - nm);
        mx = nm;
        sum = sum * f + p;
        for (int j = 0; j < per; j++) {
            const int e = int(t) + 32 * j;
            if (e < hd) oe[j] = oe[j] * f + p * float(v[e]);
        }
    }
    threadgroup float * so = tm + 2 * ATTN_SG;
    if (t == 0) {
        tm[sg] = mx;
        tm[ATTN_SG + sg] = sum;
    }
    for (int j = 0; j < per; j++) {
        const int e = int(t) + 32 * j;
        if (e < hd) so[int(sg) * hd + e] = oe[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(ti) < hd) {
        float m = -1e30f, total = 0.0f, o = 0.0f;
        for (int s = 0; s < ATTN_SG; s++) m = max(m, tm[s]);
        for (int s = 0; s < ATTN_SG; s++) {
            const float f = exp(tm[s] - m);
            total += tm[ATTN_SG + s] * f;
            o += so[s * hd + int(ti)] * f;
        }
        out[(b * a.heads + h) * hd + int(ti)] = o / total;
    }
}

// Eight queries of one head per simdgroup, 32 keys at a time. FC_A = head_dim / 8.
kernel void attn_mat(constant AttnArgs & a [[buffer(0)]], device const half * q [[buffer(1)]],
                     device const half * kc [[buffer(2)]], device const half * vc [[buffer(3)]],
                     device float * out [[buffer(4)]], threadgroup float * s [[threadgroup(0)]],
                     threadgroup half * p [[threadgroup(1)]], threadgroup float * dg [[threadgroup(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    const int h = tg.x, b0 = int(tg.y) * 8, hd = a.hd;
    const long base = long(h / a.group) * a.cap * hd;
    device const half * k0 = kc + base;
    device const half * v0 = vc + base;
    const ulong qs = ulong(a.heads) * hd;
    simdgroup_half8x8 mq[32];
    simdgroup_float8x8 mo[32];
    for (int c = 0; c < FC_A; c++) {
        simdgroup_load(mq[c], q + b0 * qs + h * hd + 8 * c, qs);
        mo[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float mx[8], sum[8];
    for (int r = 0; r < 8; r++) {
        mx[r] = -1e30f;
        sum[r] = 0.0f;
    }
    for (int i = 0; i < 64; i++) {
        if (i % 32 == int(t)) dg[i] = 0.0f;
    }
    const int n = min(a.pos0 + b0 + 8, a.pos0 + a.b);
    for (int kp = 0; kp < n; kp += 32) {
        for (int j = 0; j < 4; j++) {
            simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (int c = 0; c < FC_A; c++) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, k0 + long(kp + 8 * j) * hd + 8 * c, hd, ulong2(0), true);
                simdgroup_multiply_accumulate(ms, mq[c], mk, ms);
            }
            simdgroup_store(ms, s + 8 * j, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool rescale = false;
        float f[8];
        for (int r = 0; r < 8; r++) {
            const float v = kp + int(t) <= a.pos0 + b0 + r ? s[r * 32 + t] * a.scale : -1e30f;
            const float nm = max(mx[r], simd_max(v));
            const float e = exp(v - nm);
            f[r] = exp(mx[r] - nm);
            rescale = rescale || f[r] != 1.0f;
            sum[r] = sum[r] * f[r] + simd_sum(e);
            mx[r] = nm;
            p[r * 32 + t] = half(e);
        }
        if (t < 8) dg[t * 9] = f[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 md;
            simdgroup_load(md, dg, 8);
            for (int c = 0; c < FC_A; c++) mo[c] = md * mo[c];
        }
        for (int j = 0; j < 4; j++) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, p + 8 * j, 32);
            for (int c = 0; c < FC_A; c++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, v0 + long(kp + 8 * j) * hd + 8 * c, hd);
                simdgroup_multiply_accumulate(mo[c], mp, mv, mo[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < 8) dg[t * 9] = 1.0f / sum[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 md;
    simdgroup_load(md, dg, 8);
    for (int c = 0; c < FC_A; c++) {
        simdgroup_store(md * mo[c], out + b0 * qs + h * hd + 8 * c, qs);
    }
}

// ---------------------------------------------------------------------------------------------
// Mixture of experts
// ---------------------------------------------------------------------------------------------
struct TopkArgs {
    int n; // experts
    int k; // experts per token
};

// Highest k router logits per row (ties: lowest index) and their softmax weights.
kernel void moe_topk(constant TopkArgs & a [[buffer(0)]], device const float * logits [[buffer(1)]],
                     device int * ids [[buffer(2)]], device float * w [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    device const float * l = logits + row * a.n;
    float top[16];
    int prev = -1;
    float pv = INFINITY;
    for (int j = 0; j < a.k; j++) {
        float best = -INFINITY;
        int at = a.n;
        for (int i = t; i < a.n; i += 32) {
            const float v = l[i];
            const bool open = v < pv || (v == pv && i > prev);
            if (open && v > best) {
                best = v;
                at = i;
            }
        }
        const float m = simd_max(best);
        prev = simd_min(best == m ? at : a.n);
        pv = m;
        top[j] = m;
        if (t == 0) ids[row * a.k + j] = min(prev, a.n - 1);
    }
    if (t == 0) {
        float sum = 0.0f;
        for (int j = 0; j < a.k; j++) sum += exp(top[j] - top[0]);
        for (int j = 0; j < a.k; j++) w[row * a.k + j] = exp(top[j] - top[0]) / sum;
    }
}

// Copy row idx[i] of x to row i of y.
kernel void gather(constant int & n4 [[buffer(0)]], device const float4 * x [[buffer(1)]], device const int * idx [[buffer(2)]],
                   device float4 * y [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    y[p.y * uint(n4) + p.x] = x[uint(idx[p.y]) * uint(n4) + p.x];
}

// x[b] += sum over k of w[b,k] * out[slot[b,k]]. FC_A = experts per token.
kernel void moe_sum(constant int & n4 [[buffer(0)]], device float4 * x [[buffer(1)]], device const float4 * out [[buffer(2)]],
                    device const float * w [[buffer(3)]], device const int * slot [[buffer(4)]],
                    uint2 p [[thread_position_in_grid]]) {
    float4 s = 0.0f;
    for (int k = 0; k < FC_A; k++) {
        const uint i = p.y * uint(FC_A) + uint(k);
        s = fma(float4(w[i]), out[uint(slot[i]) * uint(n4) + p.x], s);
    }
    x[p.y * uint(n4) + p.x] += s;
}
