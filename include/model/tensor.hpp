#pragma once
// =============================================================================
// NanoForge — Tensor
// A flat, float32, row-major N-dimensional tensor with lightweight view semantics.
// No heap allocation on copy of a *view*; ownership lives in TensorStorage.
// =============================================================================
#include "f16c.hpp"
#include "quant.hpp"
#include <cstddef>
#include <cstdint>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <initializer_list>
#include <algorithm>
#include <numeric>

namespace nf {

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------
struct Shape {
    static constexpr int MAX_DIMS = 5;
    int32_t d[MAX_DIMS]{0};
    int ndim{0};

    Shape () = default;
    Shape (std::initializer_list<int32_t> il) {
        ndim = static_cast<int> (il.size ());
        assert (ndim <= MAX_DIMS);
        int i = 0;
        for (auto v : il) d[i++] = v;
    }
    explicit Shape (std::vector<int32_t> const& v) {
        ndim = static_cast<int> (v.size ());
        assert (ndim <= MAX_DIMS);
        for (int i = 0; i < ndim; ++i) d[i] = v[i];
    }

    int32_t operator[] (int i) const { return d[i]; }
    int32_t& operator[] (int i) { return d[i]; }

    int64_t numel () const {
        if (ndim == 0) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= d[i];
        return n;
    }
    bool operator== (Shape const& o) const {
        if (ndim != o.ndim) return false;
        for (int i = 0; i < ndim; ++i)
            if (d[i] != o.d[i]) return false;
        return true;
    }
    bool operator!= (Shape const& o) const { return !(*this == o); }

    std::string str () const {
        std::string s = "[";
        for (int i = 0; i < ndim; ++i) {
            s += std::to_string (d[i]);
            if (i + 1 < ndim) s += ",";
        }
        return s + "]";
    }
};

// ---------------------------------------------------------------------------
// TensorStorage  — reference-counted backing buffer
// ---------------------------------------------------------------------------
struct TensorStorage {
    float* data{nullptr};
    int64_t numel{0};
    bool owned{true}; // if false, data is external (mmap / weight blob)

    TensorStorage () = default;
    explicit TensorStorage (int64_t n) : numel (n), owned (true) {
        data = new float[n](); // zero-initialised
    }
    // Uninitialised allocation (no memset, pages are not touched until used).
    // Use for buffers that are fully overwritten before being read.
    TensorStorage (int64_t n, bool zero) : numel (n), owned (true) {
        data = zero ? new float[n]() : new float[n];
    }
    // Wrap external pointer (no ownership)
    TensorStorage (float* ptr, int64_t n) : data (ptr), numel (n), owned (false) {}

    ~TensorStorage () {
        if (owned && data) {
            delete[] data;
            data = nullptr;
        }
    }

    // Non-copyable, movable
    TensorStorage (TensorStorage const&) = delete;
    TensorStorage& operator= (TensorStorage const&) = delete;
    TensorStorage (TensorStorage&& o) noexcept
        : data (o.data), numel (o.numel), owned (o.owned) {
        o.data = nullptr;
        o.owned = false;
    }
};

// ---------------------------------------------------------------------------
// Tensor  — lightweight handle (shared_ptr to storage + shape + offset)
// ---------------------------------------------------------------------------
class Tensor {
public:
    std::shared_ptr<TensorStorage> storage;
    Shape shape;
    int64_t offset{0}; // element offset into storage

    // Optional float16 weight view. When `half` is non-null this tensor holds
    // IEEE-754 half data (row-major, same shape semantics) INSTEAD of f32:
    // `storage->data` is null and data_ptr() must not be used. Only weight
    // matrices consumed through compute::linear / ops::embedding_lookup are
    // kept in this form (halves RAM and DRAM traffic during decode).
    const uint16_t* half{nullptr};
    std::shared_ptr<void> half_owner; // keeps the buffer alive (null for mmap)

    // Optional block-quantised weight view (NFW v4: int8/int4/fp8/fp4/nf4, see
    // quant.hpp). When `qdtype` != 0 the tensor holds codes + f16 scales INSTEAD
    // of f32 (storage->data is null, data_ptr() must not be used). Only weight
    // matrices consumed through compute::linear / ops::embedding_lookup are kept
    // in this form; everything else is dequantised to f32 at load time.
    uint8_t qdtype{0};
    int qgroup{0};
    uint8_t qsfmt{0}; // scale slot format: 0 = f16, 1 = pow2 (NFW v5)
    const uint8_t* qcodes{nullptr};
    const uint16_t* qscales{nullptr};
    std::shared_ptr<void> q_owner; // keeps the buffer alive (null for mmap)

    Tensor () = default;

    // Allocate new tensor
    explicit Tensor (Shape s)
        : storage (std::make_shared<TensorStorage> (s.numel ())), shape (s), offset (0) {}

    // Allocate via initializer list
    Tensor (std::initializer_list<int32_t> dims)
        : Tensor (Shape (dims)) {}

    // Allocate WITHOUT zero-filling (caller must overwrite before reading).
    static Tensor uninit (Shape s) {
        Tensor t;
        t.storage = std::make_shared<TensorStorage> (s.numel (), false);
        t.shape = s;
        return t;
    }

    // Wrap an external float16 buffer (no copy). `owner` may be null when the
    // memory outlives the tensor (e.g. an mmap region owned by the WeightMap).
    static Tensor from_half_ptr (const uint16_t* ptr, Shape s,
                                 std::shared_ptr<void> owner = nullptr) {
        Tensor t;
        t.storage = std::make_shared<TensorStorage> (static_cast<float*> (nullptr), s.numel ());
        t.shape = s;
        t.half = ptr;
        t.half_owner = std::move (owner);
        return t;
    }

    // Wrap an external block-quantised buffer (no copy). Row-major [N, K].
    static Tensor from_quant_ptr (uint8_t dtype, int group, const uint8_t* codes,
                                  const uint16_t* scales, Shape s,
                                  std::shared_ptr<void> owner = nullptr, uint8_t sfmt = 0) {
        Tensor t;
        t.storage = std::make_shared<TensorStorage> (static_cast<float*> (nullptr), s.numel ());
        t.shape = s;
        t.qdtype = dtype;
        t.qgroup = group;
        t.qsfmt = sfmt;
        t.qcodes = codes;
        t.qscales = scales;
        t.q_owner = std::move (owner);
        return t;
    }

    bool is_half () const { return half != nullptr; }
    bool is_quant () const { return qcodes != nullptr; }

    // Materialise an f32 copy of a half / quantised tensor (or a shallow copy otherwise).
    Tensor to_f32 () const {
        if (qcodes) {
            Tensor t = Tensor::uninit (shape);
            const int K = shape[shape.ndim - 1];
            nf::quant::dequant_rows (qdtype, qcodes, qscales, K, qgroup, 0, numel () / K, t.data_ptr (), qsfmt);
            return t;
        }
        if (!half) return *this;
        Tensor t = Tensor::uninit (shape);
        nf::simd::convert_f16_to_f32 (half, t.data_ptr (), numel ());
        return t;
    }

    // Wrap external float buffer (no copy, no ownership)
    static Tensor from_ptr (float* ptr, Shape s) {
        Tensor t;
        t.storage = std::make_shared<TensorStorage> (ptr, s.numel ());
        t.shape = s;
        t.offset = 0;
        return t;
    }

    float* data_ptr () { return storage->data + offset; }
    float const* data_ptr () const { return storage->data + offset; }

    int64_t numel () const { return shape.numel (); }
    bool empty () const { return !storage || shape.numel () == 0; }
    int ndim () const { return shape.ndim; }
    int32_t dim (int i) const { return shape[i]; }

    // Element access (flat)
    float& operator[] (int64_t i) { return data_ptr ()[i]; }
    float operator[] (int64_t i) const { return data_ptr ()[i]; }

    // 2-D convenience
    float& at (int r, int c) { return data_ptr ()[r * shape[1] + c]; }
    float at (int r, int c) const { return data_ptr ()[r * shape[1] + c]; }

    // 3-D convenience
    float& at (int a, int b, int c) {
        return data_ptr ()[(int64_t) a * shape[1] * shape[2] + (int64_t) b * shape[2] + c];
    }
    float at (int a, int b, int c) const {
        return data_ptr ()[(int64_t) a * shape[1] * shape[2] + (int64_t) b * shape[2] + c];
    }

    void zero () { std::fill (data_ptr (), data_ptr () + numel (), 0.f); }
    void fill (float v) { std::fill (data_ptr (), data_ptr () + numel (), v); }

    // Reshape (in-place, same numel required)
    Tensor& reshape (Shape s) {
        assert (s.numel () == numel ());
        shape = s;
        return *this;
    }

    // Return a view with different shape (same storage)
    Tensor view (Shape s) const {
        assert (s.numel () == numel ());
        Tensor t;
        t.storage = storage;
        t.shape = s;
        t.offset = offset;
        t.half = half;
        t.half_owner = half_owner;
        t.qdtype = qdtype;
        t.qgroup = qgroup;
        t.qsfmt = qsfmt;
        t.qcodes = qcodes;
        t.qscales = qscales;
        t.q_owner = q_owner;
        return t;
    }

    // Slice along dim-0 (returns view)
    Tensor row_slice (int32_t start, int32_t len) const {
        assert (shape.ndim >= 1);
        int64_t row_stride = 1;
        for (int i = 1; i < shape.ndim; ++i) row_stride *= shape[i];
        Tensor t;
        t.storage = storage;
        t.offset = offset + (int64_t) start * row_stride;
        t.shape = shape;
        t.shape[0] = len;
        if (half) {
            t.half = half + (int64_t) start * row_stride;
            t.half_owner = half_owner;
        }
        if (qcodes) {
            const int K = shape[shape.ndim - 1]; // rows are the leading dims
            const int64_t rows_per = row_stride / K;
            t.qdtype = qdtype;
            t.qgroup = qgroup;
            t.qsfmt = qsfmt;
            t.q_owner = q_owner;
            t.qcodes = qcodes + (int64_t) start * rows_per * nf::quant::row_bytes (qdtype, K);
            t.qscales = qscales + (int64_t) start * rows_per * nf::quant::blocks_per_row (K, qgroup);
        }
        return t;
    }

    std::string shape_str () const { return shape.str (); }
};

// ---------------------------------------------------------------------------
// Tensor factory helpers
// ---------------------------------------------------------------------------
inline Tensor zeros (Shape s) { return Tensor (s); }
inline Tensor zeros (std::initializer_list<int32_t> il) { return Tensor (Shape (il)); }

inline Tensor ones (Shape s) {
    Tensor t (s);
    t.fill (1.f);
    return t;
}

inline Tensor like (Tensor const& ref) { return Tensor (ref.shape); }

} // namespace nf
