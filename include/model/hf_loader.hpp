#pragma once
// =============================================================================
// NanoForge — native Hugging Face safetensors loader (v1.2.2)
//
// Load a model DIRECTORY (config.json + *.safetensors shards) or a single
// .safetensors file straight into a WeightMap, with no .nfw conversion step.
//
//   * Tensors stay memory-mapped: F32/F16 are zero-copy views, BF16 matrices are
//     narrowed to F16 (same as the converter's default; half the RAM of f32),
//     small tensors expand to F32. MoE expert slices of fused 3-D tensors are
//     views by offset arithmetic -- nothing is copied or rearranged.
//   * The translation (config.json -> ModelConfig, tensor names, zero biases) is
//     a port of tools/converter/convert_safetensors.py and gives the same model.
//   * Supported: llama, mistral, codellama, qwen2, granite, granitemoe,
//     granitemoehybrid (attention layers only), mixtral, qwen2_moe.
//     Everything else (gpt2/neox/phi/falcon/gemma, Mamba layers, QK-norm models
//     such as qwen3 / olmoe) is REFUSED with a message instead of silently
//     loading a wrong model; use the Python converter for the older families.
//   * Not covered: the tokenizer (pass a .nft as before), quantised checkpoints
//     (GPTQ/AWQ), rope_scaling (ignored, exactly like the converter -- a warning
//     is printed), GGUF.
// Input files are untrusted: header size, offsets and shapes are validated
// before anything is mapped, and the JSON parser is depth-limited.
// =============================================================================
#include "weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nf {
namespace hf {

// ------------------------------------------------------------------ mini JSON
struct Json {
    enum Type { NUL,
                BOOL,
                NUM,
                STR,
                ARR,
                OBJ } t{NUL};
    bool b{false};
    double n{0};
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    Json const* get (std::string const& k) const {
        if (t != OBJ) return nullptr;
        for (auto const& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    // Typed accessors with defaults. A one-element-or-more ARRAY yields its first
    // number (HF writes eos_token_id as a list in newer configs).
    double num (std::string const& k, double def) const {
        Json const* v = get (k);
        if (!v) return def;
        if (v->t == NUM) return v->n;
        if (v->t == BOOL) return v->b ? 1 : 0;
        if (v->t == ARR && !v->a.empty () && v->a[0].t == NUM) return v->a[0].n;
        return def;
    }
    bool boolean (std::string const& k, bool def) const {
        Json const* v = get (k);
        return (v && v->t == BOOL) ? v->b : def;
    }
    std::string str (std::string const& k, std::string const& def) const {
        Json const* v = get (k);
        return (v && v->t == STR) ? v->s : def;
    }
    bool has (std::string const& k) const { return get (k) != nullptr; }
};

class JsonParser {
public:
    explicit JsonParser (std::string const& text) : s_ (text) {}
    Json parse () {
        Json v = value (0);
        ws ();
        if (i_ != s_.size ()) fail ("trailing characters");
        return v;
    }

private:
    std::string const& s_;
    size_t i_{0};
    [[noreturn]] void fail (const char* m) const {
        throw std::runtime_error (std::string ("JSON parse error at byte ") + std::to_string (i_) + ": " + m);
    }
    void ws () {
        while (i_ < s_.size () && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }
    bool lit (const char* w) {
        size_t n = std::char_traits<char>::length (w);
        if (s_.compare (i_, n, w) == 0) {
            i_ += n;
            return true;
        }
        return false;
    }
    Json value (int depth) {
        if (depth > 64) fail ("nesting too deep");
        ws ();
        if (i_ >= s_.size ()) fail ("unexpected end");
        Json v;
        char c = s_[i_];
        if (c == '{') {
            ++i_;
            v.t = Json::OBJ;
            ws ();
            if (i_ < s_.size () && s_[i_] == '}') {
                ++i_;
                return v;
            }
            for (;;) {
                ws ();
                if (i_ >= s_.size () || s_[i_] != '"') fail ("expected string key");
                std::string k = string ();
                ws ();
                if (i_ >= s_.size () || s_[i_] != ':') fail ("expected ':'");
                ++i_;
                v.o.emplace_back (std::move (k), value (depth + 1));
                ws ();
                if (i_ < s_.size () && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size () && s_[i_] == '}') {
                    ++i_;
                    return v;
                }
                fail ("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i_;
            v.t = Json::ARR;
            ws ();
            if (i_ < s_.size () && s_[i_] == ']') {
                ++i_;
                return v;
            }
            for (;;) {
                v.a.push_back (value (depth + 1));
                ws ();
                if (i_ < s_.size () && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size () && s_[i_] == ']') {
                    ++i_;
                    return v;
                }
                fail ("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.t = Json::STR;
            v.s = string ();
            return v;
        }
        if (lit ("true")) {
            v.t = Json::BOOL;
            v.b = true;
            return v;
        }
        if (lit ("false")) {
            v.t = Json::BOOL;
            v.b = false;
            return v;
        }
        if (lit ("null")) return v;
        if (lit ("NaN") || lit ("Infinity")) {
            v.t = Json::NUM;
            v.n = 0;
            return v;
        } // tolerated, never used
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* b = s_.c_str () + i_;
            char* e = nullptr;
            v.n = std::strtod (b, &e);
            if (e == b) fail ("bad number");
            i_ += (size_t) (e - b);
            v.t = Json::NUM;
            return v;
        }
        fail ("unexpected character");
    }
    std::string string () {
        ++i_; // opening quote
        std::string out;
        while (i_ < s_.size () && s_[i_] != '"') {
            char c = s_[i_++];
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size ()) fail ("bad escape");
            char e = s_[i_++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    if (i_ + 4 > s_.size ()) fail ("bad \\u escape");
                    unsigned cp = (unsigned) std::strtoul (s_.substr (i_, 4).c_str (), nullptr, 16);
                    i_ += 4;
                    if (cp < 0x80)
                        out += (char) cp;
                    else if (cp < 0x800) {
                        out += (char) (0xC0 | (cp >> 6));
                        out += (char) (0x80 | (cp & 0x3F));
                    }
                    else {
                        out += (char) (0xE0 | (cp >> 12));
                        out += (char) (0x80 | ((cp >> 6) & 0x3F));
                        out += (char) (0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: out += e; break; // \" \\ \/
            }
        }
        if (i_ >= s_.size ()) fail ("unterminated string");
        ++i_;
        return out;
    }
};

inline std::string read_text_file (std::string const& path, size_t max_bytes = (size_t) 256 << 20) {
    std::ifstream f (path, std::ios::binary);
    if (!f) throw std::runtime_error ("cannot open '" + path + "'");
    f.seekg (0, std::ios::end);
    auto n = (std::streamoff) f.tellg ();
    if (n < 0 || (uint64_t) n > max_bytes) throw std::runtime_error ("'" + path + "' is too large to be a config/header");
    f.seekg (0);
    std::string s ((size_t) n, '\0');
    f.read (&s[0], n);
    return s;
}

// ---------------------------------------------------------- safetensors header
struct StTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t begin{0}, end{0}; // relative to the data section
    int file{0};
};
struct StFile {
    std::string path;
    uint64_t size{0}, data_start{0};
};

inline int64_t st_elt_size (std::string const& d) {
    if (d == "F32" || d == "I32" || d == "U32") return 4;
    if (d == "F16" || d == "BF16" || d == "I16" || d == "U16") return 2;
    if (d == "F64" || d == "I64" || d == "U64") return 8;
    if (d == "I8" || d == "U8" || d == "BOOL" || d == "F8_E4M3" || d == "F8_E5M2") return 1;
    return 0;
}

inline void read_safetensors_header (std::string const& path, int file_idx, std::vector<StFile>& files,
                                     std::vector<StTensor>& out) {
    std::ifstream f (path, std::ios::binary);
    if (!f) throw std::runtime_error ("cannot open '" + path + "'");
    f.seekg (0, std::ios::end);
    const uint64_t fsize = (uint64_t) f.tellg ();
    f.seekg (0);
    unsigned char lb[8];
    f.read ((char*) lb, 8);
    if (!f) throw std::runtime_error ("'" + path + "' is too short to be a safetensors file");
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | lb[i];
    if (hlen == 0 || hlen > ((uint64_t) 128 << 20) || 8 + hlen > fsize)
        throw std::runtime_error ("'" + path + "': invalid safetensors header length");
    std::string hdr ((size_t) hlen, '\0');
    f.read (&hdr[0], (std::streamsize) hlen);
    if (!f) throw std::runtime_error ("'" + path + "': truncated header");
    Json j = JsonParser (hdr).parse ();
    if (j.t != Json::OBJ) throw std::runtime_error ("'" + path + "': header is not a JSON object");

    StFile sf;
    sf.path = path;
    sf.size = fsize;
    sf.data_start = 8 + hlen;
    const uint64_t data_bytes = fsize - sf.data_start;
    files.push_back (sf);

    for (auto const& kv : j.o) {
        if (kv.first == "__metadata__") continue;
        Json const& m = kv.second;
        Json const* dt = m.get ("dtype");
        Json const* sh = m.get ("shape");
        Json const* of = m.get ("data_offsets");
        if (!dt || dt->t != Json::STR || !sh || sh->t != Json::ARR || !of || of->t != Json::ARR || of->a.size () != 2 ||
            of->a[0].t != Json::NUM || of->a[1].t != Json::NUM)
            throw std::runtime_error ("'" + path + "': malformed entry for tensor '" + kv.first + "'");
        StTensor t;
        t.name = kv.first;
        t.dtype = dt->s;
        t.file = file_idx;
        double b = of->a[0].n, e = of->a[1].n;
        if (!(b >= 0) || !(e >= b) || e > (double) data_bytes)
            throw std::runtime_error ("'" + path + "': tensor '" + kv.first + "' lies outside the file");
        t.begin = (uint64_t) b;
        t.end = (uint64_t) e;
        int64_t numel = 1;
        for (auto const& d : sh->a) {
            if (d.t != Json::NUM || d.n < 0 || d.n > 2147483647.0)
                throw std::runtime_error ("'" + path + "': bad shape for '" + kv.first + "'");
            t.shape.push_back ((int64_t) d.n);
            if (d.n != 0 && numel > (int64_t) (((uint64_t) 1 << 62) / (uint64_t) d.n))
                throw std::runtime_error ("'" + path + "': shape overflow for '" + kv.first + "'");
            numel *= (int64_t) d.n;
        }
        const int64_t es = st_elt_size (t.dtype);
        if (es == 0 || (uint64_t) (numel * es) != t.end - t.begin)
            throw std::runtime_error ("'" + path + "': size of '" + kv.first + "' does not match its dtype/shape");
        out.push_back (std::move (t));
    }
}

// ------------------------------------------------------------------ discovery
inline bool ends_with (std::string const& s, std::string const& suf) {
    return s.size () >= suf.size () && s.compare (s.size () - suf.size (), suf.size (), suf) == 0;
}

// True for a directory holding *.safetensors, or a *.safetensors file.
inline bool is_hf_path (std::string const& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_directory (path, ec)) {
        for (auto const& e : fs::directory_iterator (path, ec))
            if (e.path ().extension () == ".safetensors") return true;
        return false;
    }
    return ends_with (path, ".safetensors");
}

inline std::vector<std::string> list_shards (std::string const& path, std::string& dir_out) {
    namespace fs = std::filesystem;
    std::vector<std::string> v;
    std::error_code ec;
    if (fs::is_directory (path, ec)) {
        dir_out = path;
        for (auto const& e : fs::directory_iterator (path, ec))
            if (e.path ().extension () == ".safetensors") v.push_back (e.path ().string ());
        std::sort (v.begin (), v.end ());
    }
    else {
        dir_out = fs::path (path).parent_path ().string ();
        if (dir_out.empty ()) dir_out = ".";
        v.push_back (path);
    }
    if (v.empty ()) throw std::runtime_error ("no .safetensors files in '" + path + "'");
    return v;
}

// ------------------------------------------------- config.json -> NF config
inline bool arch_supported (std::string const& a) {
    static const std::set<std::string> ok = {"llama", "mistral", "codellama", "qwen2", "granite", "granitemoe",
                                             "granitemoehybrid", "mixtral", "qwen2_moe"};
    return ok.count (a) > 0;
}

inline std::string fmt_num (double v) {
    char b[64];
    std::snprintf (b, sizeof (b), "%.9g", v);
    return b;
}

struct NfConfigResult {
    std::string json, arch;
    int n_experts{0};
    int d{0}, d_ff{0}, n_heads{0}, kv_heads{0}, n_layers{0};
    int64_t vocab{0};
};

// Port of build_nf_config() for the supported families (same keys, same values).
inline NfConfigResult hf_to_nf_config (Json const& hf, std::string const& path_for_msgs) {
    const std::string arch = [&] {
        std::string a = hf.str ("model_type", "llama");
        for (auto& c : a) c = (char) std::tolower ((unsigned char) c);
        return a;
    }();
    if (!arch_supported (arch))
        throw std::runtime_error (
            "native loading does not support model_type '" + arch + "' (" + path_for_msgs +
            "). Supported: llama, mistral, codellama, qwen2, granite, granitemoe, granitemoehybrid (attention only), "
            "mixtral, qwen2_moe. Convert other families with tools/converter/convert_safetensors.py.");
    if (arch == "granitemoehybrid") {
        if (Json const* lt = hf.get ("layer_types"))
            for (auto const& x : lt->a)
                if (x.t == Json::STR && x.s != "attention")
                    throw std::runtime_error ("granitemoehybrid with Mamba layers is not supported (layer_types contains '" + x.s + "')");
    }
    if (hf.has ("rope_scaling") && hf.get ("rope_scaling")->t == Json::OBJ)
        std::fprintf (stderr, "[NanoForge] warning: rope_scaling in config.json is ignored (as in the converter); "
                              "long-context behaviour of this model may differ from the reference.\n");

    const int d = (int) hf.num ("hidden_size", 4096);
    const int n_heads = (int) hf.num ("num_attention_heads", 32);
    if (d <= 0 || n_heads <= 0 || d % n_heads != 0)
        throw std::runtime_error ("config.json: hidden_size must be a positive multiple of num_attention_heads");
    if (hf.has ("head_dim") && (int) hf.num ("head_dim", d / n_heads) != d / n_heads)
        throw std::runtime_error ("config.json: head_dim != hidden_size / num_attention_heads is not supported");
    const int kv_heads = (int) hf.num ("num_key_value_heads", n_heads);
    const int n_layers = (int) hf.num ("num_hidden_layers", 32);
    if (kv_heads <= 0 || n_heads % kv_heads != 0 || n_layers <= 0 || n_layers > 4096)
        throw std::runtime_error ("config.json: inconsistent num_key_value_heads / num_hidden_layers");
    int d_ff;
    if ((arch == "granitemoehybrid" || arch == "granitemoe") && hf.has ("shared_intermediate_size"))
        d_ff = (int) hf.num ("shared_intermediate_size", 0);
    else
        d_ff = (int) hf.num ("intermediate_size", hf.num ("n_inner", 4.0 * d));
    int n_experts = (int) (hf.num ("num_local_experts", 0) != 0 ? hf.num ("num_local_experts", 0) : hf.num ("num_experts", 0));
    if (n_experts > 0) d_ff = (int) hf.num ("moe_intermediate_size", hf.num ("intermediate_size", d_ff));
    const bool norm_topk = hf.boolean ("norm_topk_prob", arch != "qwen2_moe");
    int bos = (int) hf.num ("bos_token_id", 1);
    if (bos == 0) bos = 1;
    int eos = (int) hf.num ("eos_token_id", 2);
    if (eos == 0) eos = 2;

    std::ostringstream o;
    auto kv = [&] (const char* k, std::string const& v, bool last = false) { o << "  \"" << k << "\": " << v << (last ? "\n" : ",\n"); };
    auto q = [] (std::string s) { std::string r = "\""; for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r + "\""; };
    o << "{\n";
    kv ("model_name", q (hf.str ("_name_or_path", arch)));
    kv ("vocab_size", fmt_num (hf.num ("vocab_size", 32000)));
    kv ("d_model", std::to_string (d));
    kv ("d_ff", std::to_string (d_ff));
    kv ("n_heads", std::to_string (n_heads));
    kv ("n_kv_heads", std::to_string (kv_heads));
    kv ("n_layers", std::to_string (n_layers));
    kv ("max_seq_len", fmt_num (hf.num ("max_position_embeddings", hf.num ("n_positions", 2048))));
    kv ("bos_token_id", std::to_string (bos));
    kv ("eos_token_id", std::to_string (eos));
    kv ("pad_token_id", std::to_string ((int) hf.num ("pad_token_id", 0)));
    kv ("layer_norm_eps", fmt_num (hf.num ("rms_norm_eps", hf.num ("layer_norm_epsilon", 1e-5))));
    kv ("pre_norm", "true");
    kv ("use_rms_norm", "true");
    kv ("embedding_multiplier", fmt_num (hf.num ("embedding_multiplier", 1.0)));
    kv ("attention_multiplier", fmt_num (hf.num ("attention_multiplier", 0.0)));
    kv ("residual_multiplier", fmt_num (hf.num ("residual_multiplier", 1.0)));
    kv ("logits_scaling", fmt_num (hf.num ("logits_scaling", 1.0)));
    kv ("n_experts", std::to_string (n_experts));
    kv ("n_experts_per_tok", std::to_string (n_experts > 0 ? (int) hf.num ("num_experts_per_tok", 2) : 0));
    kv ("moe_norm_topk", norm_topk ? "true" : "false");
    kv ("tie_embeddings", hf.boolean ("tie_word_embeddings", false) ? "true" : "false");
    kv ("pos_embedding", q ("rotary"));
    kv ("activation", q ("silu"));
    kv ("rope_theta", fmt_num (hf.num ("rope_theta", 10000.0)));
    kv ("temperature", "0.8");
    kv ("top_p", "0.9");
    kv ("top_k", "50");
    kv ("max_new_tokens", "256", true);
    o << "}\n";
    NfConfigResult r;
    r.json = o.str ();
    r.arch = arch;
    r.n_experts = n_experts;
    r.d = d;
    r.d_ff = d_ff;
    r.n_heads = n_heads;
    r.kv_heads = kv_heads;
    r.n_layers = n_layers;
    r.vocab = (int64_t) hf.num ("vocab_size", 32000);
    return r;
}

// ------------------------------------------------------- tensor-name mapping
struct Mapped {
    std::string name; // NanoForge name
    int file{0};
    uint8_t dtype{NFW_DTYPE_F32};
    Shape shape;
    uint64_t offset{0}; // absolute byte offset in the file
    int64_t nbytes{0};
};

struct MapCtx {
    bool moe{false};
    std::vector<StFile> const* files{nullptr};
    std::map<std::string, Mapped> out;
    std::vector<std::string> skipped;
};

inline Shape make_shape (std::vector<int64_t> const& s) {
    std::vector<int32_t> v (s.begin (), s.end ());
    if (v.empty () || v.size () > (size_t) Shape::MAX_DIMS) throw std::runtime_error ("unsupported tensor rank");
    return Shape (v);
}

// Add a whole tensor, or a slice of it: `view_dims` re-shapes the bytes
// [elem_off, elem_off + prod(view_dims)) of the source.
inline void add_view (MapCtx& c, StTensor const& t, std::string const& nf, std::vector<int64_t> const& view_dims,
                      int64_t elem_off = 0) {
    uint8_t dt;
    if (t.dtype == "F32")
        dt = NFW_DTYPE_F32;
    else if (t.dtype == "F16")
        dt = NFW_DTYPE_F16;
    else if (t.dtype == "BF16")
        dt = NFW_DTYPE_BF16;
    else
        throw std::runtime_error ("tensor '" + t.name + "' has dtype " + t.dtype +
                                  " (native loading reads F32/F16/BF16 only; quantised checkpoints need conversion)");
    const int64_t es = st_elt_size (t.dtype);
    int64_t n = 1;
    for (auto d : view_dims) n *= d;
    if ((elem_off + n) * es > (int64_t) (t.end - t.begin)) throw std::runtime_error ("internal: view outside tensor '" + t.name + "'");
    Mapped m;
    m.name = nf;
    m.file = t.file;
    m.dtype = dt;
    m.shape = make_shape (view_dims);
    m.offset = (*c.files)[(size_t) t.file].data_start + t.begin + (uint64_t) (elem_off * es);
    m.nbytes = n * es;
    if (!c.out.emplace (nf, m).second) throw std::runtime_error ("two checkpoint tensors map to '" + nf + "' (last: " + t.name + ")");
}
inline void add_whole (MapCtx& c, StTensor const& t, std::string const& nf, int rank) {
    if ((int) t.shape.size () != rank)
        throw std::runtime_error ("tensor '" + t.name + "' has rank " + std::to_string (t.shape.size ()) + ", expected " + std::to_string (rank));
    add_view (c, t, nf, t.shape);
}

// Routed-expert tensors (see remap_moe_tail in convert_safetensors.py for the per-family notes).
inline bool map_moe_tail (MapCtx& c, std::string const& tail, StTensor const& t, std::string const& dst) {
    const std::string f = dst + ".ffn";
    if (tail == "block_sparse_moe.gate.weight" || tail == "mlp.gate.weight" || tail == "block_sparse_moe.router.layer.weight") {
        add_whole (c, t, f + ".router.weight", 2);
        return true;
    }
    auto starts = [&] (const char* p) { return tail.compare (0, std::strlen (p), p) == 0; };
    if (starts ("block_sparse_moe.experts.") || starts ("mlp.experts.")) {
        size_t p = tail.find ("experts.") + 8;
        size_t dot = tail.find ('.', p);
        if (dot != std::string::npos && dot > p && tail.find_first_not_of ("0123456789", p) == dot) {
            const std::string e = tail.substr (p, dot - p), rest = tail.substr (dot + 1);
            const char* slot = nullptr;
            if (rest == "w1.weight" || rest == "gate_proj.weight")
                slot = "gate";
            else if (rest == "w3.weight" || rest == "up_proj.weight")
                slot = "fc1";
            else if (rest == "w2.weight" || rest == "down_proj.weight")
                slot = "fc2";
            if (slot) {
                add_whole (c, t, f + ".experts." + e + "." + slot + ".weight", 2);
                return true;
            }
        }
    }
    if (tail == "mlp.experts.gate_up_proj" || tail == "block_sparse_moe.input_linear.weight") { // [E, 2ff, d]: gate = first half
        if (t.shape.size () != 3 || t.shape[1] % 2) throw std::runtime_error (t.name + ": expected [E, 2*ff, d]");
        const int64_t E = t.shape[0], ff = t.shape[1] / 2, d = t.shape[2];
        for (int64_t e = 0; e < E; ++e) {
            add_view (c, t, f + ".experts." + std::to_string (e) + ".gate.weight", {ff, d}, e * 2 * ff * d);
            add_view (c, t, f + ".experts." + std::to_string (e) + ".fc1.weight", {ff, d}, e * 2 * ff * d + ff * d);
        }
        return true;
    }
    if (tail == "mlp.experts.down_proj" || tail == "block_sparse_moe.output_linear.weight") { // [E, d, ff]
        if (t.shape.size () != 3) throw std::runtime_error (t.name + ": expected [E, d, ff]");
        const int64_t E = t.shape[0], d = t.shape[1], ff = t.shape[2];
        for (int64_t e = 0; e < E; ++e) add_view (c, t, f + ".experts." + std::to_string (e) + ".fc2.weight", {d, ff}, e * d * ff);
        return true;
    }
    for (const char* sp : {"gate_proj", "up_proj", "down_proj"})
        if (tail == std::string ("mlp.shared_expert.") + sp + ".weight") {
            const char* slot = sp[0] == 'g' ? "gate" : sp[0] == 'u' ? "fc1"
                                                                    : "fc2";
            add_whole (c, t, f + ".shared." + slot + ".weight", 2);
            return true;
        }
    if (tail == "mlp.shared_expert_gate.weight") {
        add_whole (c, t, f + ".shared_gate.weight", 2);
        return true;
    }
    return false;
}

inline void map_tensor (MapCtx& c, StTensor const& t) {
    auto const& name = t.name;
    if (name == "model.embed_tokens.weight") {
        add_whole (c, t, "embed.weight", 2);
        return;
    }
    if (name == "model.norm.weight" || name == "norm.weight") {
        add_whole (c, t, "ln_final.weight", 1);
        return;
    }
    if (name == "lm_head.weight") {
        add_whole (c, t, "lm_head.weight", 2);
        return;
    }
    for (const char* pfx : {"model.layers.", "layers."}) {
        const size_t pl = std::strlen (pfx);
        if (name.compare (0, pl, pfx) != 0) continue;
        const size_t dot = name.find ('.', pl);
        if (dot == std::string::npos || name.find_first_not_of ("0123456789", pl) != dot) break;
        const std::string dst = "layers." + name.substr (pl, dot - pl), tail = name.substr (dot + 1);
        struct R {
            const char* tail;
            const char* nf;
            int rank;
        };
        static const R simple[] = {
            {"input_layernorm.weight", "ln1.weight", 1}, {"post_attention_layernorm.weight", "ln2.weight", 1}, {"self_attn.q_proj.weight", "attn.q_proj.weight", 2}, {"self_attn.k_proj.weight", "attn.k_proj.weight", 2}, {"self_attn.v_proj.weight", "attn.v_proj.weight", 2}, {"self_attn.o_proj.weight", "attn.o_proj.weight", 2}, {"self_attn.q_proj.bias", "attn.q_proj.bias", 1}, {"self_attn.k_proj.bias", "attn.k_proj.bias", 1}, {"self_attn.v_proj.bias", "attn.v_proj.bias", 1}, {"self_attn.o_proj.bias", "attn.o_proj.bias", 1}};
        for (auto const& r : simple)
            if (tail == r.tail) {
                add_whole (c, t, dst + "." + r.nf, r.rank);
                return;
            }
        if (tail == "self_attn.q_norm.weight" || tail == "self_attn.k_norm.weight")
            throw std::runtime_error (name + ": QK-norm is not implemented in the NanoForge attention block; loading would give a wrong model");
        if (tail.compare (0, 6, "mamba.") == 0 || tail.find (".mamba.") != std::string::npos)
            throw std::runtime_error (name + ": Mamba layers are not supported");
        if (c.moe && map_moe_tail (c, tail, t, dst)) return;
        if (tail == "mlp.gate_proj.weight") {
            add_whole (c, t, dst + ".ffn.gate.weight", 2);
            return;
        }
        if (tail == "mlp.up_proj.weight") {
            add_whole (c, t, dst + ".ffn.fc1.weight", 2);
            return;
        }
        if (tail == "mlp.down_proj.weight") {
            add_whole (c, t, dst + ".ffn.fc2.weight", 2);
            return;
        }
        if (tail == "mlp.up_proj.bias") {
            add_whole (c, t, dst + ".ffn.fc1.bias", 1);
            return;
        }
        if (tail == "mlp.down_proj.bias") {
            add_whole (c, t, dst + ".ffn.fc2.bias", 1);
            return;
        }
        if (tail == "mlp.gate_proj.bias") {
            add_whole (c, t, dst + ".ffn.gate.bias", 1);
            return;
        }
        if (tail == "shared_mlp.input_linear.weight") { // [2*sff, d]: gate = first half
            if (t.shape.size () != 2 || t.shape[0] % 2) throw std::runtime_error (name + ": expected [2*ff, d]");
            const std::string sp = c.moe ? dst + ".ffn.shared" : dst + ".ffn";
            const int64_t h = t.shape[0] / 2, d = t.shape[1];
            add_view (c, t, sp + ".gate.weight", {h, d}, 0);
            add_view (c, t, sp + ".fc1.weight", {h, d}, h * d);
            return;
        }
        if (tail == "shared_mlp.output_linear.weight") {
            add_whole (c, t, (c.moe ? dst + ".ffn.shared" : dst + ".ffn") + ".fc2.weight", 2);
            return;
        }
        break;
    }
    if (name.find ("rotary_emb.inv_freq") == std::string::npos) c.skipped.push_back (name);
}

// The engine trusts that tensor shapes agree with the config (a mismatch is an
// out-of-bounds read), so a checkpoint is checked against its own config.json here.
inline void validate_shapes (MapCtx const& c, NfConfigResult const& nc) {
    auto bad = [&] (Mapped const& m, std::string const& want) {
        std::string got = "[";
        for (int i = 0; i < m.shape.ndim; ++i) got += (i ? ", " : "") + std::to_string (m.shape[i]);
        throw std::runtime_error ("tensor '" + m.name + "' has shape " + got + "], config.json implies " + want);
    };
    auto expect2 = [&] (Mapped const& m, int64_t r, int64_t cc) {
        if (m.shape.ndim != 2 || m.shape[0] != r || m.shape[1] != cc)
            bad (m, "[" + std::to_string (r) + ", " + std::to_string (cc) + "]");
    };
    auto expect1 = [&] (Mapped const& m, int64_t n) {
        if (m.shape.ndim != 1 || m.shape[0] != n) bad (m, "[" + std::to_string (n) + "]");
    };
    const int64_t d = nc.d, hd = nc.d / nc.n_heads, kvd = (int64_t) nc.kv_heads * hd;
    auto ends = [] (std::string const& s, const char* suf) { return ends_with (s, suf); };
    for (auto const& kv : c.out) {
        Mapped const& m = kv.second;
        std::string const& n = m.name;
        if (n == "embed.weight" || n == "lm_head.weight")
            expect2 (m, nc.vocab, d);
        else if (n == "ln_final.weight")
            expect1 (m, d);
        else if (ends (n, ".ln1.weight") || ends (n, ".ln2.weight"))
            expect1 (m, d);
        else if (ends (n, ".attn.q_proj.weight") || ends (n, ".attn.o_proj.weight"))
            expect2 (m, d, d);
        else if (ends (n, ".attn.k_proj.weight") || ends (n, ".attn.v_proj.weight"))
            expect2 (m, kvd, d);
        else if (ends (n, ".attn.q_proj.bias") || ends (n, ".attn.o_proj.bias"))
            expect1 (m, d);
        else if (ends (n, ".attn.k_proj.bias") || ends (n, ".attn.v_proj.bias"))
            expect1 (m, kvd);
        else if (ends (n, ".ffn.router.weight"))
            expect2 (m, nc.n_experts, d);
        else if (n.find (".ffn.shared") != std::string::npos) { // width of the shared MLP is its own
            if (ends (n, ".shared_gate.weight"))
                expect2 (m, 1, d);
            else if (ends (n, ".fc2.weight")) {
                if (m.shape.ndim != 2 || m.shape[0] != d) bad (m, "[d_model, shared_ff]");
            }
            else if (ends (n, ".fc1.weight") || ends (n, ".gate.weight")) {
                if (m.shape.ndim != 2 || m.shape[1] != d) bad (m, "[shared_ff, d_model]");
            }
        }
        else if (ends (n, ".fc1.weight") || ends (n, ".gate.weight"))
            expect2 (m, nc.d_ff, d);
        else if (ends (n, ".fc2.weight"))
            expect2 (m, d, nc.d_ff);
    }
}

// ------------------------------------------------------------------- the entry
struct HfModel {
    WeightMap wm;
    std::string nf_json; // NanoForge-format config, ready for load_config_json
    std::string arch;
    int n_experts{0};
};

inline HfModel load_hf (std::string const& path) {
    std::string dir;
    auto shards = list_shards (path, dir);
    const std::string cfg_path = (std::filesystem::path (dir) / "config.json").string ();
    if (!std::filesystem::exists (cfg_path))
        throw std::runtime_error ("native loading needs config.json next to the weights (not found: " + cfg_path + ")");
    Json hf = JsonParser (read_text_file (cfg_path, (size_t) 64 << 20)).parse ();
    if (hf.t != Json::OBJ) throw std::runtime_error ("config.json is not a JSON object");
    NfConfigResult nc = hf_to_nf_config (hf, cfg_path);

    std::vector<StFile> files;
    std::vector<StTensor> tensors;
    for (size_t i = 0; i < shards.size (); ++i) read_safetensors_header (shards[i], (int) i, files, tensors);

    MapCtx ctx;
    ctx.moe = nc.n_experts > 0;
    ctx.files = &files;
    for (auto const& t : tensors) map_tensor (ctx, t);

    const int n_layers = (int) hf.num ("num_hidden_layers", 32);
    auto have = [&] (std::string const& k) { return ctx.out.count (k) > 0; };
    if (!have ("embed.weight") || !have ("ln_final.weight"))
        throw std::runtime_error ("checkpoint lacks model.embed_tokens.weight / model.norm.weight");
    for (int l = 0; l < n_layers; ++l)
        if (!have ("layers." + std::to_string (l) + ".attn.q_proj.weight"))
            throw std::runtime_error ("checkpoint lacks layer " + std::to_string (l) + " (config says " + std::to_string (n_layers) + " layers)");
    validate_shapes (ctx, nc);
    if (!ctx.skipped.empty ()) {
        std::fprintf (stderr, "[NanoForge] note: %zu checkpoint tensor(s) not used (e.g. %s)\n", ctx.skipped.size (), ctx.skipped[0].c_str ());
    }

    std::vector<TensorDescriptor> descs;
    descs.reserve (ctx.out.size ());
    for (auto& kv : ctx.out) {
        TensorDescriptor d;
        d.name = kv.second.name;
        d.shape = kv.second.shape;
        d.dtype = kv.second.dtype;
        d.nbytes = kv.second.nbytes;
        d.data_offset = (int64_t) kv.second.offset;
        d.file = kv.second.file;
        descs.push_back (std::move (d));
    }
    HfModel m;
    m.wm.load_external (shards, std::move (descs));

    // Zero biases for tensors the checkpoint lacks, exactly like fill_missing_biases()
    // (the attention/FFN code expects them for dense layers; MoE layers have no fc1/fc2).
    auto zeros_like_rows = [&] (std::string const& bias, std::string const& weight) {
        if (m.wm.tensors.count (bias) || !m.wm.tensors.count (weight)) return;
        m.wm.tensors[bias] = Tensor (Shape{m.wm.tensors.at (weight).dim (0)});
    };
    zeros_like_rows ("ln_final.bias", "ln_final.weight");
    for (int l = 0; l < n_layers; ++l) {
        const std::string L = "layers." + std::to_string (l);
        for (const char* n : {"ln1", "ln2"}) zeros_like_rows (L + "." + n + ".bias", L + "." + n + ".weight");
        for (const char* p : {"q_proj", "k_proj", "v_proj", "o_proj"}) zeros_like_rows (L + ".attn." + p + ".bias", L + ".attn." + p + ".weight");
        for (const char* p : {"fc1", "fc2"}) zeros_like_rows (L + ".ffn." + p + ".bias", L + ".ffn." + p + ".weight");
    }
    m.nf_json = std::move (nc.json);
    m.arch = nc.arch;
    m.n_experts = nc.n_experts;
    return m;
}

} // namespace hf
} // namespace nf
