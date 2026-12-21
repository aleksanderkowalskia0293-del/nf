#pragma once
// =============================================================================
// NanoForge — WeightMap  (v2: mmap + streaming support)
//
// Three loading strategies, auto-selected by available RAM:
//
//   MMAP   (RAM >= 60% of model size)
//     Memory-map the file. Tensor data pointers point directly into the
//     mapped region — zero copy, zero allocation. OS pages in only what
//     is accessed and evicts cold pages under memory pressure.
//     Float16 tensors are dequantised into small per-tensor allocations.
//
//   STREAM (RAM < 60% of model size)
//     One transformer layer at a time is resident in RAM.
//     Only the current layer's weights are allocated; the previous layer
//     is freed before the next is loaded. KV-cache stays allocated.
//     transformer.hpp calls WeightMap::load_layer(l) / free_layer(l)
//     automatically around each layer's forward pass.
//
//   FULL   (legacy / testing)
//     Read entire file into heap allocations. Always works but needs full RAM.
//
// Format v1 (float32): version=1, no dtype byte per tensor
// Format v2 (f16/f32): version=2, dtype byte per tensor
// Format v3          : v2 + per-tensor 64-byte alignment pad
// Format v4          : v3 + block-quantised weights (int8/int4/fp8/fp4/nf4, see
//                      quant.hpp) + bf16. Per tensor, after the numel field:
//                        u8 dtype, u16 group, u8 pad_count, pad bytes, payload
//                      `group` = elements per f16 scale (0 for f32/f16/bf16).
//                      Quantised payload = codes[N,row_bytes] (even-padded) then
//                      f16 scales[N, ceil(K/group)]. Quantised tensors stay
//                      quantised in RAM (mmap = zero-copy); only 2-D weight
//                      matrices are kept quantised, anything else is expanded to f32.
// =============================================================================
#include "tensor.hpp"
#include "mmap_file.hpp"
#include "f16c.hpp"
#include "quant.hpp"
#include "numa_place.hpp"
#include <cstdlib>
#include <unordered_map>
#include <string>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <memory>
#include <cstdio>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sys/sysinfo.h>
#endif

namespace nf {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
static constexpr uint32_t NFW_MAGIC = 0x4E465746;
static constexpr uint32_t NFW_VERSION1 = 1;
static constexpr uint32_t NFW_VERSION2 = 2;
// v3 = v2 + a per-tensor pad (u8 count + bytes) after the dtype byte so every
// tensor's data starts on a 64-byte boundary. Aligned weights keep 32-byte AVX
// loads inside one cache line (unaligned mmap'd weights split ~half of them).
static constexpr uint32_t NFW_VERSION3 = 3;
static constexpr uint32_t NFW_VERSION4 = 4; // v3 + quantised dtypes (see quant.hpp)
static constexpr uint32_t NFW_VERSION5 = 5; // v4 + per-tensor scale-format byte (f16 | pow2), see quant.hpp

enum class LoadMode {
    AUTO,   // auto-detect based on available RAM
    MMAP,   // memory-map the file (recommended)
    STREAM, // stream one layer at a time (minimum RAM)
    FULL    // load everything into heap (legacy / testing)
};

// ---------------------------------------------------------------------------
// Float16 → Float32 conversion  (pure software, no hardware FP16 needed)
// ---------------------------------------------------------------------------
namespace detail {

inline float f16_to_f32 (uint16_t h) noexcept {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa = h & 0x03FFu;
    uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0) {
            result = sign;
        }
        else {
            exponent = 1;
            while (!(mantissa & 0x0400u)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FFu;
            result = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
        }
    }
    else if (exponent == 31u) {
        result = sign | 0x7F800000u | (mantissa << 13);
    }
    else {
        result = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy (&f, &result, 4);
    return f;
}

inline void convert_f16_block (const uint16_t* src, float* dst, int64_t n) noexcept {
    nf::simd::convert_f16_to_f32 (src, dst, n); // F16C when available
}

} // namespace detail

// ---------------------------------------------------------------------------
// Available physical RAM query
// ---------------------------------------------------------------------------
inline int64_t available_ram_bytes () {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof (ms);
    if (GlobalMemoryStatusEx (&ms))
        return static_cast<int64_t> (ms.ullAvailPhys);
    return 4LL * 1024 * 1024 * 1024;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache; freeram+bufferram does not,
    // which made a warm model file look "too big" and forced slow STREAM mode.
    if (FILE* mf = std::fopen ("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets (line, sizeof (line), mf)) {
            long long kb = 0;
            if (std::sscanf (line, "MemAvailable: %lld kB", &kb) == 1) {
                std::fclose (mf);
                return static_cast<int64_t> (kb) * 1024;
            }
        }
        std::fclose (mf);
    }
    struct sysinfo si;
    if (sysinfo (&si) == 0)
        return static_cast<int64_t> (si.freeram + si.bufferram) *
               static_cast<int64_t> (si.mem_unit);
    return 4LL * 1024 * 1024 * 1024;
#else
    return 4LL * 1024 * 1024 * 1024;
#endif
}

// ---------------------------------------------------------------------------
// TensorDescriptor — metadata only, no data allocation
// ---------------------------------------------------------------------------
struct TensorDescriptor {
    std::string name;
    Shape shape;
    uint8_t dtype{NFW_DTYPE_F32};
    int group{0};           // v4 quantised: elements per scale
    uint8_t sfmt{0};        // v5: scale slot format (SFMT_F16 / SFMT_POW2); always 0 for v<=4
    int64_t nbytes{0};      // payload size on disk
    int64_t data_offset{0}; // byte offset in file where data starts
    int64_t numel{0};
    int layer_idx{-1}; // -1 = global (embed / ln_final / lm_head)
    int file{-1};      // -1: the main .nfw mapping; >=0: index into WeightMap's external mappings (load_external)
};

// ---------------------------------------------------------------------------
// WeightMap
// ---------------------------------------------------------------------------
class WeightMap {
public:
    using Map = std::unordered_map<std::string, Tensor>;
    Map tensors;
    LoadMode load_mode{LoadMode::AUTO};
    int streamed_layer{-1};

    WeightMap () = default;
    ~WeightMap () = default;
    WeightMap (WeightMap&&) = default;
    WeightMap& operator= (WeightMap&&) = default;

    // ---- Tensor access ------------------------------------------------------
    Tensor& get (std::string const& name) {
        auto it = tensors.find (name);
        if (it != tensors.end ()) return it->second;

        // Streaming mode: auto-load the needed layer
        if (active_mode_ == LoadMode::STREAM) {
            int l = layer_from_name (name);
            if (l >= 0 && l != streamed_layer)
                load_layer_internal (l);
            it = tensors.find (name);
            if (it != tensors.end ()) return it->second;
        }
        throw std::runtime_error ("WeightMap: missing tensor '" + name + "'");
    }

    Tensor const& get (std::string const& name) const {
        auto it = tensors.find (name);
        if (it != tensors.end ()) return it->second;
        throw std::runtime_error ("WeightMap: missing tensor '" + name + "'");
    }

    bool has (std::string const& name) const {
        // Check resident tensors first
        if (tensors.count (name)) return true;
        // In stream mode, check descriptors (hash lookup, was a linear scan)
        if (active_mode_ == LoadMode::STREAM)
            return desc_index_.count (name) != 0;
        return false;
    }

    int64_t total_params () const {
        int64_t n = 0;
        for (auto const& d : descriptors_) n += d.numel;
        return n;
    }

    bool is_streaming () const { return active_mode_ == LoadMode::STREAM; }
    bool is_mmap () const { return active_mode_ == LoadMode::MMAP; }

    // Explicit streaming control (called by transformer.hpp)
    void load_layer (int l) {
        if (active_mode_ == LoadMode::STREAM) load_layer_internal (l);
    }

    void free_layer (int l) {
        if (active_mode_ != LoadMode::STREAM) return;
        if (streamed_layer != l) return;
        std::string pfx = "layers." + std::to_string (l) + ".";
        for (auto it = tensors.begin (); it != tensors.end ();) {
            if (it->first.compare (0, pfx.size (), pfx) == 0)
                it = tensors.erase (it);
            else
                ++it;
        }
        streamed_layer = -1;
    }

    // ---- Save (always v1 float32) -------------------------------------------
    void save (std::string const& path) const {
        std::ofstream f (path, std::ios::binary);
        if (!f) throw std::runtime_error (
            "WeightMap: cannot write '" + path + "'");

        uint32_t n = (uint32_t) tensors.size (), rsv = 0;
        f.write ((char const*) &NFW_MAGIC, 4);
        f.write ((char const*) &NFW_VERSION1, 4);
        f.write ((char const*) &n, 4);
        f.write ((char const*) &rsv, 4);

        for (auto const& kv : tensors) {
            auto const& nm = kv.first;
            auto const& t = kv.second;
            uint16_t nl = (uint16_t) nm.size ();
            f.write ((char const*) &nl, 2);
            f.write (nm.data (), nl);
            uint8_t nd = (uint8_t) t.ndim ();
            f.write ((char const*) &nd, 1);
            for (int i = 0; i < t.ndim (); ++i) {
                int32_t d = t.dim (i);
                f.write ((char const*) &d, 4);
            }
            int64_t ne = t.numel ();
            f.write ((char const*) &ne, 8);
            if (t.is_half ()) { // save() always writes f32
                std::vector<float> tmp ((size_t) ne);
                nf::simd::convert_f16_to_f32 (t.half, tmp.data (), ne);
                f.write ((char const*) tmp.data (), ne * 4);
            }
            else {
                f.write ((char const*) t.data_ptr (), ne * 4);
            }
        }
    }

    // ---- Load ---------------------------------------------------------------
    void load (std::string const& path, LoadMode mode = LoadMode::AUTO) {
        file_path_ = path;
        tensors.clear ();
        descriptors_.clear ();
        desc_index_.clear ();
        mmap_.reset ();
        streamed_layer = -1;

        parse_header (path);

        // Estimate model size
        int64_t model_bytes = 0;
        for (auto const& d : descriptors_)
            model_bytes += d.nbytes;

        int64_t avail = available_ram_bytes ();

        if (mode == LoadMode::AUTO) {
            // Use mmap if available RAM >= 60% of model size (OS handles paging)
            // Use streaming if memory is tight
            if (avail >= (int64_t) (model_bytes * 0.6))
                mode = LoadMode::MMAP;
            else
                mode = LoadMode::STREAM;
        }
        active_mode_ = mode;

        printf ("[WeightMap] model=%.1f GB  avail_ram=%.1f GB  strategy=%s\n",
                model_bytes / 1e9, avail / 1e9,
                mode == LoadMode::MMAP ? "mmap" : mode == LoadMode::STREAM ? "stream"
                                                                           : "full");

        switch (mode) {
            case LoadMode::MMAP: load_mmap (path); break;
            case LoadMode::STREAM: load_globals_streaming (path); break;
            default: load_full (path); break;
        }
    }

    // Random-init (defined in transformer.hpp after ModelConfig is complete)
    static WeightMap random_init (struct ModelConfig const& cfg);

private:
    std::string file_path_;
    std::vector<TensorDescriptor> descriptors_;
    std::unordered_map<std::string, size_t> desc_index_;
    std::unique_ptr<MmapFile> mmap_;
    std::vector<std::unique_ptr<MmapFile>> ext_maps_; // native safetensors shards (load_external)
    bool bf16_matrices_as_f16_{false};
    uint32_t file_version_{NFW_VERSION1};
    LoadMode active_mode_{LoadMode::FULL};

    // ---- Header parser -------------------------------------------------------
    void parse_header (std::string const& path) {
        std::ifstream f (path, std::ios::binary);
        if (!f) throw std::runtime_error (
            "WeightMap: cannot open '" + path + "'");

        f.seekg (0, std::ios::end);
        const int64_t file_size = (int64_t) f.tellg ();
        f.seekg (0, std::ios::beg);

        uint32_t magic = 0, version = 0, n = 0, reserved = 0;
        f.read ((char*) &magic, 4);
        f.read ((char*) &version, 4);
        f.read ((char*) &n, 4);
        f.read ((char*) &reserved, 4);

        if (magic != NFW_MAGIC) {
            char buf[64];
            snprintf (buf, sizeof (buf), "0x%08X", magic);
            throw std::runtime_error (
                std::string ("WeightMap: bad magic ") + buf +
                " (expected 0x4E465746) in '" + path + "'");
        }
        if (version < NFW_VERSION1 || version > NFW_VERSION5)
            throw std::runtime_error (
                "WeightMap: unsupported version " + std::to_string (version) +
                " in '" + path + "'");

        file_version_ = version;
        descriptors_.reserve (n);

        for (uint32_t i = 0; i < n; ++i) {
            TensorDescriptor desc;
            uint16_t nl = 0;
            f.read ((char*) &nl, 2);
            desc.name.resize (nl);
            f.read (desc.name.data (), nl);

            uint8_t nd = 0;
            f.read ((char*) &nd, 1);
            if (!f || nd > Shape::MAX_DIMS)
                throw std::runtime_error ("WeightMap: corrupt header (bad rank) in '" + path + "'");
            desc.shape.ndim = nd;
            for (int d = 0; d < nd; ++d) {
                int32_t dim = 0;
                f.read ((char*) &dim, 4);
                desc.shape[d] = dim;
            }

            int64_t ne = 0;
            f.read ((char*) &ne, 8);
            desc.numel = ne;
            desc.dtype = NFW_DTYPE_F32;
            if (version >= NFW_VERSION2)
                f.read ((char*) &desc.dtype, 1);
            if (version >= NFW_VERSION4) { // v4: quantisation group size
                uint16_t g = 0;
                f.read ((char*) &g, 2);
                desc.group = g;
            }
            if (version >= NFW_VERSION5) { f.read ((char*) &desc.sfmt, 1); } // v5: scale format
            if (version >= NFW_VERSION3) {                                   // alignment padding
                uint8_t pad = 0;
                f.read ((char*) &pad, 1);
                f.seekg ((std::streamoff) pad, std::ios::cur);
            }
            if (!f) throw std::runtime_error ("WeightMap: truncated header in '" + path + "'");

            desc.data_offset = (int64_t) f.tellg ();
            desc.layer_idx = layer_from_name (desc.name);

            // Validate untrusted sizes BEFORE anything allocates or maps from them.
            if (!dtype_valid (desc.dtype) || (desc.dtype >= NFW_DTYPE_BF16 && version < NFW_VERSION4))
                throw std::runtime_error ("WeightMap: tensor '" + desc.name + "' has unknown dtype " +
                                          std::to_string ((int) desc.dtype) + " in '" + path + "'");
            if (desc.sfmt > SFMT_POW2 || (desc.sfmt != 0 && !dtype_is_quant (desc.dtype)))
                throw std::runtime_error ("WeightMap: tensor '" + desc.name + "' has invalid scale format " +
                                          std::to_string ((int) desc.sfmt) + " in '" + path + "'");
            int64_t lastdim = desc.shape.ndim ? (int64_t) desc.shape[desc.shape.ndim - 1] : 0;
            if (dtype_is_quant (desc.dtype) && (desc.shape.ndim < 2 || lastdim <= 0 || desc.group <= 0 ||
                                                ne % lastdim != 0))
                throw std::runtime_error ("WeightMap: quantised tensor '" + desc.name +
                                          "' needs rank>=2 and a positive group size in '" + path + "'");
            int64_t bytes = quant::payload_bytes (desc.dtype, ne, lastdim, desc.group);
            desc.nbytes = bytes;
            if (bytes < 0 || ne < 0 || desc.shape.numel () != ne || desc.data_offset < 0 ||
                bytes > file_size || desc.data_offset > file_size - bytes)
                throw std::runtime_error ("WeightMap: tensor '" + desc.name +
                                          "' has inconsistent size/offset in '" + path + "'");
            f.seekg (bytes, std::ios::cur);
            desc_index_[desc.name] = descriptors_.size ();
            descriptors_.push_back (std::move (desc));
        }
    }

    // ---- MMAP strategy ------------------------------------------------------
    void load_mmap (std::string const& path) {
        mmap_ = std::make_unique<MmapFile> (path);
        mmap_->prefetch (); // async read-ahead (WILLNEED / PrefetchVirtualMemory)
        for (auto const& desc : descriptors_)
            tensors[desc.name] = make_tensor_mmap (desc);
        // NF_NUMA=split|interleave: bind/migrate weight pages (no-op otherwise).
        if (numa::config ().place ()) numa::place_weights (tensors, numa::config ());
    }

    MmapFile& map_for (TensorDescriptor const& d) {
        return d.file >= 0 ? *ext_maps_[(size_t) d.file] : *mmap_;
    }

public:
    // ---- EXTERNAL strategy (native safetensors) ------------------------------
    // Tensors are views (file, offset, dtype, shape) into one or more mapped files;
    // nothing is converted on disk. F32/F16 stay zero-copy (a misaligned view is
    // copied), BF16 matrices are narrowed to F16 (what the converter stores:
    // half the RAM of f32; bf16 has f16-sized storage) and the rest expand to F32.
    void load_external (std::vector<std::string> const& files, std::vector<TensorDescriptor> descs,
                        bool bf16_matrices_as_f16 = true) {
        tensors.clear ();
        descriptors_.clear ();
        desc_index_.clear ();
        mmap_.reset ();
        ext_maps_.clear ();
        streamed_layer = -1;
        bf16_matrices_as_f16_ = bf16_matrices_as_f16;
        file_path_ = files.empty () ? std::string () : files[0];
        for (auto const& f : files) {
            ext_maps_.push_back (std::make_unique<MmapFile> (f));
            ext_maps_.back ()->prefetch ();
        }
        int64_t bytes = 0;
        for (auto& d : descs) {
            if (d.file < 0 || (size_t) d.file >= ext_maps_.size ())
                throw std::runtime_error ("WeightMap::load_external: bad file index for '" + d.name + "'");
            d.numel = d.shape.numel ();
            d.layer_idx = layer_from_name (d.name);
            bytes += d.nbytes;
            desc_index_[d.name] = descriptors_.size ();
            descriptors_.push_back (std::move (d));
        }
        active_mode_ = LoadMode::MMAP;
        printf ("[WeightMap] native safetensors: %zu tensors, %zu file(s), %.1f GB, strategy=mmap\n",
                descriptors_.size (), files.size (), bytes / 1e9);
        for (auto const& d : descriptors_)
            tensors[d.name] = make_tensor_mmap (d);
        if (numa::config ().place ()) numa::place_weights (tensors, numa::config ());
    }

private:
    Tensor make_tensor_mmap (TensorDescriptor const& desc) {
        if (desc.dtype == NFW_DTYPE_F32) {
            // Zero-copy: point into mmap region
            float* ptr = const_cast<float*> (
                map_for (desc).ptr_at<float> ((size_t) desc.data_offset));
            if (((uintptr_t) ptr & 3u) != 0) { // safetensors views may be misaligned: copy
                Tensor t = Tensor::uninit (desc.shape);
                std::memcpy (t.data_ptr (), ptr, (size_t) desc.numel * sizeof (float));
                return t;
            }
            return Tensor::from_ptr (ptr, desc.shape);
        }
        else if (dtype_is_quant (desc.dtype)) {
            const uint8_t* codes = map_for (desc).ptr_at<uint8_t> ((size_t) desc.data_offset);
            const int64_t K = desc.shape[desc.shape.ndim - 1], rows = desc.numel / K;
            const uint16_t* scales = reinterpret_cast<const uint16_t*> (
                codes + quant::code_bytes (desc.dtype, rows, K));
            if (keep_quant (desc)) // zero-copy: stays quantised in the mapped file
                return Tensor::from_quant_ptr (desc.dtype, desc.group, codes, scales, desc.shape, nullptr, desc.sfmt);
            Tensor t = Tensor::uninit (desc.shape);
            quant::dequant_rows (desc.dtype, codes, scales, (int) K, desc.group, 0, rows, t.data_ptr (), desc.sfmt);
            return t;
        }
        else if (desc.dtype == NFW_DTYPE_BF16) {
            const uint16_t* src = map_for (desc).ptr_at<uint16_t> ((size_t) desc.data_offset);
            if (bf16_matrices_as_f16_ && is_matrix_weight (desc) && !expand_f16_env ()) {
                // bf16 -> f16 (clamped: bf16's range exceeds f16's), owned buffer
                std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) desc.numel], std::default_delete<uint16_t[]> ());
                for (int64_t i = 0; i < desc.numel; ++i) {
                    uint32_t bits = (uint32_t) src[i] << 16;
                    float f;
                    std::memcpy (&f, &bits, 4);
                    f = std::min (65504.f, std::max (-65504.f, f));
                    buf.get ()[i] = nf::simd::float_to_half_sw (f);
                }
                return Tensor::from_half_ptr (buf.get (), desc.shape, buf);
            }
            Tensor t = Tensor::uninit (desc.shape);
            bf16_to_f32 (src, t.data_ptr (), desc.numel);
            return t;
        }
        else {
            const uint16_t* src = map_for (desc).ptr_at<uint16_t> ((size_t) desc.data_offset);
            if (((uintptr_t) src & 1u) != 0) { // misaligned view: copy (rare)
                Tensor t = Tensor::uninit (desc.shape);
                for (int64_t i = 0; i < desc.numel; ++i) {
                    uint16_t h;
                    std::memcpy (&h, (const char*) src + 2 * i, 2);
                    t.data_ptr ()[i] = detail::f16_to_f32 (h);
                }
                return t;
            }
            if (keep_half (desc)) // zero-copy f16: stays half in RAM, streamed by the f16 kernels
                return Tensor::from_half_ptr (src, desc.shape, nullptr);
            Tensor t = Tensor::uninit (desc.shape);
            detail::convert_f16_block (src, t.data_ptr (), desc.numel);
            return t;
        }
    }

    // ---- FULL strategy (heap) -----------------------------------------------
    void load_full (std::string const& path) {
        std::ifstream f (path, std::ios::binary);
        if (!f) throw std::runtime_error (
            "WeightMap: cannot open '" + path + "'");
        for (auto const& desc : descriptors_)
            tensors[desc.name] = read_tensor (f, desc);
    }

    // ---- STREAM strategy ----------------------------------------------------
    void load_globals_streaming (std::string const& path) {
        // Load only tensors with layer_idx == -1 (embed, ln_final, lm_head, etc.)
        std::ifstream f (path, std::ios::binary);
        if (!f) throw std::runtime_error ("WeightMap: cannot open '" + path + "'");
        for (auto const& desc : descriptors_) {
            if (desc.layer_idx < 0)
                tensors[desc.name] = read_tensor (f, desc);
        }
        printf ("[WeightMap] streaming: %zu global tensors resident, "
                "layers loaded on demand\n",
                tensors.size ());
    }

    void load_layer_internal (int l) {
        if (streamed_layer >= 0 && streamed_layer != l)
            free_layer (streamed_layer);

        // ONE file handle per layer (was one open/close per tensor, per token).
        std::ifstream f (file_path_, std::ios::binary);
        if (!f) throw std::runtime_error ("WeightMap: cannot open '" + file_path_ + "'");
        for (auto const& desc : descriptors_) {
            if (desc.layer_idx == l)
                tensors[desc.name] = read_tensor (f, desc);
        }
        streamed_layer = l;
    }

    // Which f16 tensors stay in half precision (weight matrices consumed via
    // compute::linear / embedding_lookup). Norms, biases and position tables
    // are tiny and read through data_ptr(), so they are expanded to f32.
    // Set NF_EXPAND_F16=1 to expand everything (old behaviour).
    static bool expand_f16_env () {
        static const bool off = [] { const char* e = std::getenv("NF_EXPAND_F16"); return e && *e && *e != '0'; }();
        return off;
    }
    static bool keep_half (TensorDescriptor const& d) {
        if (expand_f16_env () || d.dtype != NFW_DTYPE_F16) return false;
        return is_matrix_weight (d);
    }

    // Quantised tensors stay quantised only when they are 2-D weight matrices
    // consumed by compute::linear / embedding_lookup. Set NF_DEQUANT_LOAD=1 to
    // expand everything to f32 at load (debugging / GPU-only runs).
    static bool keep_quant (TensorDescriptor const& d) {
        static const bool off = [] { const char* e = std::getenv("NF_DEQUANT_LOAD"); return e && *e && *e != '0'; }();
        if (off || !dtype_is_quant (d.dtype)) return false;
        return is_matrix_weight (d);
    }

    static void bf16_to_f32 (const uint16_t* src, float* dst, int64_t n) noexcept {
        for (int64_t i = 0; i < n; ++i) {
            uint32_t b = (uint32_t) src[i] << 16;
            std::memcpy (dst + i, &b, 4);
        }
    }

    static bool is_matrix_weight (TensorDescriptor const& d) {
        if (d.shape.ndim != 2) return false;
        auto ends = [&] (const char* suf) {
            size_t n = std::strlen (suf);
            return d.name.size () >= n && d.name.compare (d.name.size () - n, n, suf) == 0;
        };
        if (d.name == "embed.weight" || d.name == "lm_head.weight") return true;
        return ends ("_proj.weight") || ends (".fc1.weight") || ends (".fc2.weight") || ends (".gate.weight");
    }

    static Tensor read_tensor (std::ifstream& f,
                               TensorDescriptor const& desc) {
        // Always seek to the exact offset — this makes load_full safe regardless
        // of the order descriptors are processed (unordered_map iteration order).
        f.seekg ((std::streamoff) desc.data_offset);
        if (!f) throw std::runtime_error (
            "WeightMap: seekg failed for '" + desc.name + "'");

        if (dtype_is_quant (desc.dtype)) {
            const int64_t K = desc.shape[desc.shape.ndim - 1], rows = desc.numel / K;
            // 2-byte aligned heap buffer (uint16_t[]) holding codes then scales.
            std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (desc.nbytes + 1) / 2](),
                                           std::default_delete<uint16_t[]> ());
            f.read ((char*) buf.get (), desc.nbytes);
            if (!f) throw std::runtime_error ("WeightMap: read error on '" + desc.name + "'");
            const uint8_t* codes = reinterpret_cast<const uint8_t*> (buf.get ());
            const uint16_t* scales = reinterpret_cast<const uint16_t*> (codes + quant::code_bytes (desc.dtype, rows, K));
            if (keep_quant (desc))
                return Tensor::from_quant_ptr (desc.dtype, desc.group, codes, scales, desc.shape, buf, desc.sfmt);
            Tensor t = Tensor::uninit (desc.shape);
            quant::dequant_rows (desc.dtype, codes, scales, (int) K, desc.group, 0, rows, t.data_ptr (), desc.sfmt);
            return t;
        }
        if (desc.dtype == NFW_DTYPE_BF16) {
            std::vector<uint16_t> buf ((size_t) desc.numel);
            f.read ((char*) buf.data (), desc.numel * 2);
            if (!f) throw std::runtime_error ("WeightMap: read error on '" + desc.name + "'");
            Tensor t = Tensor::uninit (desc.shape);
            bf16_to_f32 (buf.data (), t.data_ptr (), desc.numel);
            return t;
        }
        if (desc.dtype == NFW_DTYPE_F16) {
            std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) desc.numel],
                                           std::default_delete<uint16_t[]> ());
            f.read ((char*) buf.get (), desc.numel * 2);
            if (!f) throw std::runtime_error (
                "WeightMap: read error on '" + desc.name + "'");
            if (keep_half (desc))
                return Tensor::from_half_ptr (buf.get (), desc.shape, buf);
            Tensor t = Tensor::uninit (desc.shape);
            detail::convert_f16_block (buf.get (), t.data_ptr (), desc.numel);
            return t;
        }
        Tensor t = Tensor::uninit (desc.shape); // fully overwritten below
        f.read ((char*) t.data_ptr (), desc.numel * 4);
        if (!f) throw std::runtime_error (
            "WeightMap: read error on '" + desc.name + "'");
        return t;
    }

    // ---- Helpers ------------------------------------------------------------
    static int layer_from_name (std::string const& name) {
        if (name.size () > 7 && name.compare (0, 7, "layers.") == 0) {
            size_t dot = name.find ('.', 7);
            if (dot != std::string::npos) {
                try {
                    return std::stoi (name.substr (7, dot - 7));
                }
                catch (...) {
                }
            }
        }
        return -1;
    }
};

} // namespace nf
