// Metal kernels for brutal-llm, compiled at startup by src/metal.rs.
//
// `mv` multiplies a quantized matrix with up to 8 vectors while reading the weights once. Every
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
// Weight formats.
//   load(block, i)     weights 8*i .. 8*i+7 as bytes q, for `mm`, which needs them in order.
//   scale(block, i)    their (s, m): the weight is s*q + m. The same for i and i+1 when i is even.
//   value(bytes)       four of them as numbers.
//   unit(block, u)     the 16 weights that share one thread's bytes, for `mv`, so that no loaded
//                      bit is wasted; they sit at the four places pos(u), four in a row each.
// ---------------------------------------------------------------------------------------------
struct W8 {
    uint a, b; // four bytes each
};

constant constexpr uint LOW4 = 0x0F0F0F0F;

// GGUF blocks are only 2-byte aligned for some formats.
inline uint ld4(device const uchar * p) {
    return as_type<uint>(ushort2(*(device const packed_ushort2 *) p));
}
inline float4 u4(uint v) { return float4(as_type<uchar4>(v)); }
inline float hf(device const uchar * p) { return float(*(device const half *) p); }

// 6-bit scale and min of 32-weight group j in Q4_K and Q5_K.
inline float2 k4_scale(device const uchar * s, uint j) {
    const uint a = ld4(s), b = ld4(s + 4), c = ld4(s + 8), sh = 8 * (j & 3);
    const uint2 lo = (uint2(a, b) >> sh) & 63;
    const uint2 hi = ((uint2(c, c >> 4) >> sh) & 15) | ((uint2(a, b) >> (sh + 2)) & 48);
    return float2(select(hi, lo, j < 4));
}

// Places of a unit in 256-weight blocks: groups of 32 (Q2_K, Q3_K, Q6_K) or pairs of groups.
inline int4 pos_columns(uint u) { return int(128 * (u / 8) + 4 * (u % 8)) + int4(0, 32, 64, 96); }
inline int4 pos_pairs(uint u) { return int(64 * (u / 4) + 8 * (u % 4)) + int4(0, 4, 32, 36); }
// ... and in 32-weight blocks.
inline int4 pos_nibbles(uint u) { return int(8 * u) + int4(0, 4, 16, 20); }
inline int4 pos_run(uint u) { return int(16 * u) + int4(0, 4, 8, 12); }

// Bytes e, 2+e, 4+e and 6+e of eight.
inline uint4 every_other(uint2 v, uint e) { return (uint4(v.x, v.x >> 16, v.y, v.y >> 16) >> (8 * e)) & 255; }

// (scale, scale, min, min) of groups 2*j and 2*j+1 in Q4_K and Q5_K.
inline float4 k4_pair(device const uchar * s, uint j) {
    const uint a = ld4(s), b = ld4(s + 4), c = ld4(s + 8);
    uint sc = j < 2 ? a & 0x3F3F3F3F : (c & LOW4) | ((a >> 2) & 0x30303030);
    uint mn = j < 2 ? b & 0x3F3F3F3F : ((c >> 4) & LOW4) | ((b >> 2) & 0x30303030);
    sc >>= 16 * (j & 1);
    mn >>= 16 * (j & 1);
    return float4(sc & 255, (sc >> 8) & 255, mn & 255, (mn >> 8) & 255);
}

// Sixteen weights in four places of four, unpacked once for all vectors. The small whole numbers are
// exact in half precision, which takes half the registers; with floats a batch runs out of them.
// The weight is s*q + m if MIN, else s*(q + OFFSET). x[c] holds number c of every place, sum their sum.
template <bool SIGNED, int OFFSET, bool MIN>
struct Packed {
    half4 w[4]; // w[c]: number c of every place
    float4 s, m;
    Packed() = default;
    Packed(half4 a, half4 b, half4 c, half4 d, float4 s, float4 m) : w{a, b, c, d}, s(s), m(m) {}
    Packed(uint4 q, float4 s, float4 m) : s(s), m(m) {
        for (int c = 0; c < 4; c++)
            w[c] = SIGNED ? half4(as_type<int4>(q << (24 - 8 * c)) >> 24) : half4(int4((q >> (8 * c)) & 255) + OFFSET);
    }
    float dot(thread const float4 * x, float4 sum) const thread {
        // Safe math does not fuse products and sums, so that is done by hand.
        float4 d = fma(float4(w[3]), x[3], fma(float4(w[2]), x[2], fma(float4(w[1]), x[1], float4(w[0]) * x[0])));
        d = MIN ? fma(d, s, sum * m) : d * s;
        return (d.x + d.y) + (d.z + d.w);
    }
};
template <typename H>
struct Plain {
    H w[4]; // one per place
    float dot(thread const float4 * x, float4) const thread {
        float4 d = 0.0f;
        for (int c = 0; c < 4; c++) d = fma(float4(w[0][c], w[1][c], w[2][c], w[3][c]), x[c], d);
        return (d.x + d.y) + (d.z + d.w);
    }
};

struct Q4K {
    using Unit = Packed<false, 0, true>;
    static constant constexpr int BS = 256, BYTES = 144;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4;
        device const uchar * q = p + 16 + 32 * (j / 2) + 8 * (t % 4);
        const uint sh = 4 * (j & 1);
        return { (ld4(q) >> sh) & LOW4, (ld4(q + 4) >> sh) & LOW4 };
    }
    static float2 scale(device const uchar * p, uint t) { return k4_scale(p + 4, t / 4) * float2(hf(p), -hf(p + 2)); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_pairs(u); }
    static Unit unit(device const uchar * p, uint u) {
        const float2 d = float2(*(device const half2 *) p);
        const float4 k = k4_pair(p + 4, u / 4) * float4(d.x, d.x, -d.y, -d.y);
        const uint2 q = *(device const uint2 *) (p + 16 + 8 * u);
        return { uint4(q, q >> 4) & LOW4, k.xxyy, k.zzww };
    }
};

struct Q5K {
    using Unit = Packed<false, 0, true>;
    static constant constexpr int BS = 256, BYTES = 176;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4);
        device const uchar * h = p + 16 + i;
        device const uchar * q = p + 48 + 32 * (j / 2) + i;
        const uint sh = 4 * (j & 1);
        const uint a = ((ld4(q) >> sh) & LOW4) | (((ld4(h) >> j) & 0x01010101) << 4);
        const uint b = ((ld4(q + 4) >> sh) & LOW4) | (((ld4(h + 4) >> j) & 0x01010101) << 4);
        return { a, b };
    }
    static float2 scale(device const uchar * p, uint t) { return k4_scale(p + 4, t / 4) * float2(hf(p), -hf(p + 2)); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_pairs(u); }
    static Unit unit(device const uchar * p, uint u) {
        const float2 d = float2(*(device const half2 *) p);
        const float4 k = k4_pair(p + 4, u / 4) * float4(d.x, d.x, -d.y, -d.y);
        const uint2 q = *(device const uint2 *) (p + 48 + 8 * u);
        const uint2 h = *(device const uint2 *) (p + 16 + 8 * (u % 4)) >> (2 * (u / 4));
        return { (uint4(q, q >> 4) & LOW4) | ((uint4(h, h >> 1) & 0x01010101) << 4), k.xxyy, k.zzww };
    }
};

struct Q6K {
    using Unit = Packed<false, -32, false>;
    static constant constexpr int BS = 256, BYTES = 210;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4), half_ = j / 4, g = j % 4;
        device const uchar * q = p + 64 * half_ + 32 * (g & 1) + i;
        device const uchar * h = p + 128 + 32 * half_ + i;
        const uint sh = 4 * (g >> 1), hs = 2 * g;
        const uint a = ((ld4(q) >> sh) & LOW4) | (((ld4(h) >> hs) & 0x03030303) << 4);
        const uint b = ((ld4(q + 4) >> sh) & LOW4) | (((ld4(h + 4) >> hs) & 0x03030303) << 4);
        return { a, b };
    }
    static float2 scale(device const uchar * p, uint t) {
        return hf(p + 208) * float(((device const char *) (p + 192))[t / 2]) * float2(1.0f, -32.0f);
    }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_columns(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint half_ = u / 8, c = u % 8;
        const uint q0 = ld4(p + 64 * half_ + 4 * c), q1 = ld4(p + 64 * half_ + 32 + 4 * c), h = ld4(p + 128 + 32 * half_ + 4 * c);
        const uint2 sc = uint2(ld4(p + 192 + 8 * half_), ld4(p + 196 + 8 * half_));
        const float4 s = float4(int4(every_other(sc, c / 4) << 24) >> 24) * hf(p + 208);
        return { (uint4(q0, q1, q0 >> 4, q1 >> 4) & LOW4) | (uint4(h << 4, h << 2, h, h >> 2) & 0x30303030), s, 0.0f };
    }
};

struct Q2K {
    using Unit = Packed<false, 0, true>;
    static constant constexpr int BS = 256, BYTES = 84;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4;
        device const uchar * q = p + 16 + 32 * (j / 4) + 8 * (t % 4);
        const uint sh = 2 * (j % 4);
        return { (ld4(q) >> sh) & 0x03030303, (ld4(q + 4) >> sh) & 0x03030303 };
    }
    static float2 scale(device const uchar * p, uint t) {
        const uchar sc = p[t / 2];
        return float2(sc & 15, sc >> 4) * float2(hf(p + 80), -hf(p + 82));
    }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_columns(u); }
    static Unit unit(device const uchar * p, uint u) {
        const float2 d = float2(*(device const half2 *) (p + 80));
        const uint4 sc = every_other(*(device const uint2 *) (p + 8 * (u / 8)), (u % 8) / 4);
        // Converting whole numbers is slow, and here there are few multiplications to hide it. As the
        // fraction of 1.0 the bits need no conversion, and in half precision taking the 1 off is exact.
        #define FRACTION(v, mask) (as_type<half4>((ushort4(v) & (mask)) | ushort(0x3C00)) - 1.0h)
        // The two bits of a place stay where they are in the byte, which saves shifts: s makes up for it.
        const ushort2 q = *(device const ushort2 *) (p + 16 + 4 * u);
        const ushort4 at = ushort4(0x00C, 0x030, 0x0C0, 0x300);
        const float4 s = float4(FRACTION(sc << 6, 0x3C0)) * (16 * d.x) * float4(256, 64, 16, 4);
        const float4 m = float4(FRACTION(sc << 2, 0x3C0)) * (-16 * d.y);
        return { FRACTION(q.x << 2, at), FRACTION(q.x >> 6, at), FRACTION(q.y << 2, at), FRACTION(q.y >> 6, at), s, m };
        #undef FRACTION
    }
};

struct Q3K {
    using Unit = Packed<false, -4, false>;
    static constant constexpr int BS = 256, BYTES = 110;
    static W8 load(device const uchar * p, uint t) {
        const uint j = t / 4, i = 8 * (t % 4);
        device const uchar * q = p + 32 + 32 * (j / 4) + i;
        device const uchar * h = p + i;
        const uint sh = 2 * (j % 4);
        const uint a = ((ld4(q) >> sh) & 0x03030303) | (((ld4(h) >> j) & 0x01010101) << 2);
        const uint b = ((ld4(q + 4) >> sh) & 0x03030303) | (((ld4(h + 4) >> j) & 0x01010101) << 2);
        return { a, b };
    }
    static float2 scale(device const uchar * p, uint t) {
        const uint k = t / 2;
        device const uchar * sc = p + 96;
        const int lo = k < 8 ? (sc[k] & 15) : (sc[k - 8] >> 4);
        const int hi = (sc[8 + k % 4] >> (2 * (k / 4))) & 3;
        return hf(p + 108) * float((lo | (hi << 4)) - 32) * float2(1.0f, -4.0f);
    }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_columns(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint half_ = u / 8, c = u % 8, e = c / 4;
        const uint q = ld4(p + 32 + 4 * u), h = ld4(p + 4 * c) >> (4 * half_);
        const uint2 lo = (uint2(ld4(p + 96), ld4(p + 100)) >> (4 * half_)) & LOW4;
        const uint4 hi = (uint4(ld4(p + 104)) >> (4 * half_ + 8 * e + uint4(0, 16, 2, 18))) & 3;
        const float4 s = float4(int4(every_other(lo, e) | (hi << 4)) - 32) * hf(p + 108);
        return { ((uint4(q) >> uint4(0, 2, 4, 6)) & 0x03030303) | (((uint4(h) >> uint4(0, 1, 2, 3)) & 0x01010101) << 2), s, 0.0f };
    }
};

struct Q8_0 {
    using Unit = Packed<true, 0, false>;
    static constant constexpr int BS = 32, BYTES = 34;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 2 + 8 * t;
        return { ld4(q), ld4(q + 4) };
    }
    static float2 scale(device const uchar * p, uint) { return float2(hf(p), 0.0f); }
    static half4 value(uint q) { return half4(as_type<char4>(q)); }
    static int4 pos(uint u) { return pos_run(u); }
    static Unit unit(device const uchar * p, uint u) {
        device const uchar * q = p + 2 + 16 * u;
        return { uint4(ld4(q), ld4(q + 4), ld4(q + 8), ld4(q + 12)), float4(hf(p)), 0.0f };
    }
};

struct Q4_0 {
    using Unit = Packed<false, -8, false>;
    static constant constexpr int BS = 32, BYTES = 18;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 2 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { (ld4(q) >> sh) & LOW4, (ld4(q + 4) >> sh) & LOW4 };
    }
    static float2 scale(device const uchar * p, uint) { return hf(p) * float2(1.0f, -8.0f); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_nibbles(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint a = ld4(p + 2 + 8 * u), b = ld4(p + 6 + 8 * u);
        return { uint4(a, b, a >> 4, b >> 4) & LOW4, float4(hf(p)), 0.0f };
    }
};

struct Q4_1 {
    using Unit = Packed<false, 0, true>;
    static constant constexpr int BS = 32, BYTES = 20;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 4 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { (ld4(q) >> sh) & LOW4, (ld4(q + 4) >> sh) & LOW4 };
    }
    static float2 scale(device const uchar * p, uint) { return float2(hf(p), hf(p + 2)); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_nibbles(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint a = ld4(p + 4 + 8 * u), b = ld4(p + 8 + 8 * u);
        return { uint4(a, b, a >> 4, b >> 4) & LOW4, float4(hf(p)), float4(hf(p + 2)) };
    }
};

// The low four bits of h as the fifth bit of four bytes.
inline uint bit4(uint h) { return ((h & 1) << 4) | ((h & 2) << 11) | ((h & 4) << 18) | ((h & 8) << 25); }

struct Q5_0 {
    using Unit = Packed<false, -16, false>;
    static constant constexpr int BS = 32, BYTES = 22;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 6 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { ((ld4(q) >> sh) & LOW4) | bit4(p[2 + t]), ((ld4(q + 4) >> sh) & LOW4) | bit4(p[2 + t] >> 4) };
    }
    static float2 scale(device const uchar * p, uint) { return hf(p) * float2(1.0f, -16.0f); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_nibbles(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint a = ld4(p + 6 + 8 * u), b = ld4(p + 10 + 8 * u);
        const uchar h = p[2 + u], g = p[4 + u];
        return { (uint4(a, b, a >> 4, b >> 4) & LOW4) | uint4(bit4(h), bit4(h >> 4), bit4(g), bit4(g >> 4)), float4(hf(p)), 0.0f };
    }
};

struct Q5_1 {
    using Unit = Packed<false, 0, true>;
    static constant constexpr int BS = 32, BYTES = 24;
    static W8 load(device const uchar * p, uint t) {
        device const uchar * q = p + 8 + 8 * (t & 1);
        const uint sh = 4 * (t >> 1);
        return { ((ld4(q) >> sh) & LOW4) | bit4(p[4 + t]), ((ld4(q + 4) >> sh) & LOW4) | bit4(p[4 + t] >> 4) };
    }
    static float2 scale(device const uchar * p, uint) { return float2(hf(p), hf(p + 2)); }
    static half4 value(uint q) { return half4(as_type<uchar4>(q)); }
    static int4 pos(uint u) { return pos_nibbles(u); }
    static Unit unit(device const uchar * p, uint u) {
        const uint a = ld4(p + 8 + 8 * u), b = ld4(p + 12 + 8 * u);
        const uchar h = p[4 + u], g = p[6 + u];
        return { (uint4(a, b, a >> 4, b >> 4) & LOW4) | uint4(bit4(h), bit4(h >> 4), bit4(g), bit4(g >> 4)), float4(hf(p)), float4(hf(p + 2)) };
    }
};

struct F16 {
    using Unit = Plain<half4>;
    static constant constexpr int BS = 32, BYTES = 64;
    static int4 pos(uint u) { return pos_run(u); }
    static Unit unit(device const uchar * p, uint u) {
        device const packed_half4 * h = (device const packed_half4 *) (p + 32 * u);
        return { { h[0], h[1], h[2], h[3] } };
    }
};

struct F32 {
    using Unit = Plain<float4>;
    static constant constexpr int BS = 32, BYTES = 128;
    static int4 pos(uint u) { return pos_run(u); }
    static Unit unit(device const uchar * p, uint u) {
        device const packed_float4 * h = (device const packed_float4 *) (p + 64 * u);
        return { { h[0], h[1], h[2], h[3] } };
    }
};

// ---------------------------------------------------------------------------------------------
// Matrix times 1..8 vectors
// ---------------------------------------------------------------------------------------------
struct MulArgs {
    int n;         // rows of W, outputs per vector
    int k;         // columns of W
    int b;         // vectors
    int row_bytes;
};

constant constexpr int MV_SG = 4; // simdgroups per threadgroup
constant constexpr int MV_MOST = 4; // weight rows per simdgroup, at most
// The unpacked weights of a row take 16 registers, so with more vectors there is room for fewer rows.
// Which rows a simdgroup takes does not change their arithmetic.
constant int MV_ROWS = FC_C;

template <typename Q>
inline void mv_core(constant MulArgs & a, const int nb, device const uchar * w, device const float * x, device float * y,
                    const int row0, const uint t) {
    float acc[MV_MOST][8];
    for (int r = 0; r < MV_ROWS; r++) {
        for (int b = 0; b < nb; b++) acc[r][b] = 0.0f;
    }
    constexpr uint units = Q::BS / 16;
    const uint u = t % units;
    const int4 pos = Q::pos(u);
    const int blocks = a.k / Q::BS;
    device const uchar * wr[MV_MOST];
    for (int r = 0; r < MV_ROWS; r++) wr[r] = w + long(min(row0 + r, a.n - 1)) * a.row_bytes;

    for (int ib = int(t / units); ib < blocks; ib += 32 / units) {
        typename Q::Unit q[MV_MOST];
        for (int r = 0; r < MV_ROWS; r++) q[r] = Q::unit(wr[r] + ib * Q::BYTES, u);
        for (int b = 0; b < nb; b++) {
            device const float * v = x + b * a.k + ib * Q::BS;
            const float4x4 y = transpose(float4x4(*(device const float4 *) (v + pos[0]), *(device const float4 *) (v + pos[1]),
                                                  *(device const float4 *) (v + pos[2]), *(device const float4 *) (v + pos[3])));
            const float4 c[4] = { y[0], y[1], y[2], y[3] };
            const float4 sum = (c[0] + c[1]) + (c[2] + c[3]);
            for (int r = 0; r < MV_ROWS; r++) acc[r][b] += q[r].dot(c, sum);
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
// Sixteen consecutive weights from 8*t on, t even.
template <typename Q>
inline void run(device const uchar * p, uint t, thread half4 * v) {
    const half2 s = half2(Q::scale(p, t));
    const W8 q0 = Q::load(p, t), q1 = Q::load(p, t + 1);
    v[0] = Q::value(q0.a) * s.x + s.y;
    v[1] = Q::value(q0.b) * s.x + s.y;
    v[2] = Q::value(q1.a) * s.x + s.y;
    v[3] = Q::value(q1.b) * s.x + s.y;
}
template <>
inline void run<F16>(device const uchar * p, uint t, thread half4 * v) {
    for (int g = 0; g < 4; g++) v[g] = half4(((device const packed_half4 *) (p + 16 * t))[g]);
}
template <>
inline void run<F32>(device const uchar * p, uint t, thread half4 * v) {
    for (int g = 0; g < 4; g++) v[g] = half4(float4(((device const packed_float4 *) (p + 32 * t))[g]));
}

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
        half4 v[4];
        run<Q>(blk, sub, v);
        const float4 xa = *(device const float4 *) (xr + at);
        const float4 xb = *(device const float4 *) (xr + at + 4);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 16; i++) {
            sa[64 * (8 * (2 * part + i / 8) + row / 8) + 8 * (i % 8) + row % 8] = v[i / 4][i % 4];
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
// Where a row of the batch lives: rows of one batch may belong to different conversations.
struct Seat {
    int pos;  // position in its conversation
    int base; // first place of its slot in the KV cache, in positions
};

struct HeadArgs {
    int heads;
    int hd;
    int cap;  // positions per head in the KV cache
    float eps;
};

constant bool HEAD_NORM = FC_A != 0;
constant int HEAD_ROPE = FC_B;  // 0 none, 1 split halves, 2 interleaved pairs
constant int HEAD_OUT = FC_C;   // 0 float in place, 1 half copy, 2 KV cache

// Optional RMS norm and rotary embedding of one head, then store. One simdgroup per head.
kernel void head_store(constant HeadArgs & a [[buffer(0)]], device float * x [[buffer(1)]],
                       device const float * g [[buffer(2)]], device const float2 * cs [[buffer(3)]],
                       device half * out [[buffer(4)]], device const Seat * seats [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    const int b = tg.y, h = tg.x, half_ = a.hd / 2;
    device float * v = x + (b * a.heads + h) * a.hd;
    float sc = 1.0f;
    if (HEAD_NORM) {
        float ss = 0.0f;
        for (int i = t; i < a.hd; i += 32) ss += v[i] * v[i];
        sc = 1.0f / sqrt(simd_sum(ss) / float(a.hd) + a.eps);
    }
    device half * o = HEAD_OUT == 2 ? out + (long(seats[b].base) + h * a.cap + seats[b].pos) * a.hd : out + (b * a.heads + h) * a.hd;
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

inline float sum_of(float v) { return v; }
inline float sum_of(float2 v) { return v.x + v.y; }
inline float sum_of(float4 v) { return (v.x + v.y) + (v.z + v.w); }

// One query and one head per threadgroup: simdgroup s takes keys s, s+16, ... four at a time with
// a running softmax, then the partial results are merged. A thread owns W parts of the head, each
// of type H (F as floats): 32 * W * elements(H) = head_dim.
template <typename H, typename F, int W>
kernel void attn_vec(constant AttnArgs & a [[buffer(0)]], device const F * q [[buffer(1)]],
                     device const H * kc [[buffer(2)]], device const H * vc [[buffer(3)]],
                     device F * out [[buffer(4)]], device const Seat * seats [[buffer(5)]], threadgroup float * tm [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint t [[thread_index_in_simdgroup]]) {
    const int b = tg.y, h = tg.x, row = 32 * W, me = t;
    device const F * qv = q + (b * a.heads + h) * row;
    const long first = (long(seats[b].base) + h / a.group * a.cap) * row;
    device const H * k = kc + first;
    device const H * v = vc + first;
    const int n = seats[b].pos + 1;
    F qe[W], oe[W];
    for (int j = 0; j < W; j++) {
        qe[j] = qv[me + 32 * j] * a.scale;
        oe[j] = F(0.0f);
    }
    float mx = -1e30f, sum = 0.0f;
    for (int i = sg; i < n; i += 4 * ATTN_SG) {
        const int4 at = min(i + int4(0, 1, 2, 3) * ATTN_SG, n - 1) * row + me;
        float4 s = 0.0f;
        for (int j = 0; j < W; j++) {
            for (int c = 0; c < 4; c++) s[c] += sum_of(qe[j] * F(k[at[c] + 32 * j]));
        }
        s = select(simd_sum(s), float4(-1e30f), i + int4(0, 1, 2, 3) * ATTN_SG >= n);
        const float nm = max(mx, max(max(s.x, s.y), max(s.z, s.w)));
        const float f = exp(mx - nm);
        const float4 p = exp(s - nm);
        mx = nm;
        sum = sum * f + ((p.x + p.y) + (p.z + p.w));
        for (int j = 0; j < W; j++) {
            F o = oe[j] * f;
            for (int c = 0; c < 4; c++) o = fma(F(v[at[c] + 32 * j]), F(p[c]), o);
            oe[j] = o;
        }
    }
    threadgroup F * so = (threadgroup F *) (tm + 2 * ATTN_SG);
    if (t == 0) {
        tm[sg] = mx;
        tm[ATTN_SG + sg] = sum;
    }
    // Simdgroup s merges part s of the head; there are at least as many simdgroups as parts.
    for (int j = 0; j < W; j++) so[(int(sg) * W + j) * 32 + me] = oe[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < W) {
        float m = -1e30f, total = 0.0f;
        F o = F(0.0f);
        for (int s = 0; s < ATTN_SG; s++) m = max(m, tm[s]);
        for (int s = 0; s < ATTN_SG; s++) {
            const float f = exp(tm[s] - m);
            total += tm[ATTN_SG + s] * f;
            o += so[(s * W + int(sg)) * 32 + me] * f;
        }
        out[(b * a.heads + h) * row + int(sg) * 32 + me] = o / total;
    }
}
#define ATTN(NAME, H, F, W) template [[host_name(NAME)]] kernel decltype(attn_vec<H, F, W>) attn_vec<H, F, W>;
ATTN("attn_vec_32", half, float, 1)
ATTN("attn_vec_64", half2, float2, 1)
ATTN("attn_vec_96", half, float, 3)
ATTN("attn_vec_128", half4, float4, 1)
ATTN("attn_vec_192", half2, float2, 3)
ATTN("attn_vec_256", half4, float4, 2)

// Eight queries of one head per simdgroup, 32 keys at a time. The simdgroups of a threadgroup work
// on the same head, so they find its keys in the cache. FC_A = head_dim / 8.
constant constexpr int ATTN_MAT_SG = 4;

kernel void attn_mat(constant AttnArgs & a [[buffer(0)]], device const half * q [[buffer(1)]],
                     device const half * kc [[buffer(2)]], device const half * vc [[buffer(3)]],
                     device float * out [[buffer(4)]], threadgroup float * tm [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint t [[thread_index_in_simdgroup]]) {
    const int h = tg.x, b0 = int(tg.y * ATTN_MAT_SG + sg) * 8, hd = a.hd;
    if (b0 >= a.b) return;
    threadgroup float * s = tm + sg * 448;                       // 8 x 32 scores
    threadgroup half * p = (threadgroup half *) (s + 256);       // 8 x 32 probabilities
    threadgroup float * dg = s + 384;                            // 8 x 8 diagonal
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < 8) dg[t * 9] = 1.0f / sum[t];
    simdgroup_barrier(mem_flags::mem_threadgroup);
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
