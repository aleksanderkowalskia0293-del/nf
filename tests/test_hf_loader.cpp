// =============================================================================
// NanoForge Tests — native Hugging Face safetensors loader (unit level)
// (End-to-end numeric checks against a numpy reference live in
//  tools/converter/test_moe_convert.py; hostile-file checks in test_native_malformed.py.)
// =============================================================================
#include "hf_loader.hpp"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>

using namespace nf::hf;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                \
    do {                                                           \
        if (!(cond)) {                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " #cond "\n"; \
            ++g_fail;                                              \
        }                                                          \
        else                                                       \
            ++g_pass;                                              \
    } while (0)
template <class F>
static bool throws (F&& f, const char* needle = nullptr) {
    try {
        f ();
    }
    catch (std::exception const& e) {
        return !needle || std::string (e.what ()).find (needle) != std::string::npos;
    }
    return false;
}
static Json J (std::string const& s) { return JsonParser (s).parse (); }

static void test_json () {
    Json j = J (R"({"a":1,"b":[1,2.5,-3e2],"c":{"d":"x\"y\\z\n\u00e9"},"e":true,"f":null,"g":[7,8]})");
    CHECK (j.num ("a", 0) == 1);
    CHECK (j.get ("b")->a.size () == 3 && j.get ("b")->a[2].n == -300);
    CHECK (j.get ("c")->str ("d", "") == "x\"y\\z\n\xC3\xA9");
    CHECK (j.boolean ("e", false) && !j.has ("zzz") && j.get ("f")->t == Json::NUL);
    CHECK (j.num ("g", -1) == 7); // eos_token_id given as a list -> first element
    CHECK (j.num ("missing", 42) == 42);
    CHECK (throws ([] { J ("{"); }));
    CHECK (throws ([] { J ("{\"a\":1} x"); }, "trailing"));
    CHECK (throws ([] { J (std::string (5000, '[')); }, "deep"));
    CHECK (throws ([] { J ("{\"a\" 1}"); }));
    CHECK (throws ([] { J ("\"unterminated"); }));
    CHECK (throws ([] { J ("[1,]"); }));
}

static fs::path tmpdir () {
    auto d = fs::temp_directory_path () / ("nf_hf_test_" + std::to_string ((long long) std::chrono::steady_clock::now ().time_since_epoch ().count ()));
    fs::create_directories (d);
    return d;
}
static void write_st (fs::path const& p, std::string hdr, size_t data_bytes, int64_t hlen_override = -1) {
    std::ofstream f (p, std::ios::binary);
    uint64_t n = hlen_override >= 0 ? (uint64_t) hlen_override : hdr.size ();
    f.write ((const char*) &n, 8);
    f << hdr << std::string (data_bytes, '\0');
}

static void test_header () {
    auto d = tmpdir ();
    std::vector<StFile> files;
    std::vector<StTensor> ts;
    const std::string okhdr = R"({"__metadata__":{"x":"y"},"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}})";
    write_st (d / "ok.safetensors", okhdr, 32);
    read_safetensors_header ((d / "ok.safetensors").string (), 0, files, ts);
    CHECK (ts.size () == 2 && files[0].data_start == 8 + okhdr.size () && files[0].size == 8 + okhdr.size () + 32);
    CHECK (ts[0].shape == (std::vector<int64_t>{2, 3}) && ts[1].dtype == "BF16");
    struct Bad {
        const char* hdr;
        size_t data;
        const char* why;
    };
    const Bad bad[] = {
        {R"({"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})", 8, "outside"},
        {R"({"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,20]}})", 64, "match"},
        {R"({"a":{"dtype":"F32","shape":[-2,3],"data_offsets":[0,24]}})", 64, "shape"},
        {R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,24]}})", 64, "shape"},
        {R"({"a":{"dtype":"XX","shape":[1],"data_offsets":[0,4]}})", 64, "match"},
        {R"({"a":{"dtype":"F32","shape":[1]}})", 64, "malformed"},
        {R"([1,2])", 64, "object"},
    };
    int i = 0;
    for (auto const& b : bad) {
        auto p = d / ("bad" + std::to_string (i++) + ".safetensors");
        write_st (p, b.hdr, b.data);
        std::vector<StFile> f2;
        std::vector<StTensor> t2;
        CHECK (throws ([&] { read_safetensors_header (p.string (), 0, f2, t2); }, b.why));
    }
    write_st (d / "huge.safetensors", "{}", 8, (int64_t) 1 << 40);
    CHECK (throws ([&] { std::vector<StFile> f2; std::vector<StTensor> t2; read_safetensors_header ((d / "huge.safetensors").string (), 0, f2, t2); }, "header length"));
    fs::remove_all (d);
}

static void test_config () {
    auto r = hf_to_nf_config (J (R"({"model_type":"llama","hidden_size":64,"num_attention_heads":8,"num_key_value_heads":2,
        "num_hidden_layers":3,"intermediate_size":172,"vocab_size":1000,"eos_token_id":[9,10],"bos_token_id":5,"rope_theta":500000.0,
        "max_position_embeddings":4096,"rms_norm_eps":1e-6,"tie_word_embeddings":true})"),
                              "t");
    CHECK (r.d == 64 && r.d_ff == 172 && r.kv_heads == 2 && r.n_layers == 3 && r.vocab == 1000 && r.n_experts == 0);
    Json out = J (r.json);
    CHECK (out.num ("eos_token_id", 0) == 9 && out.num ("bos_token_id", 0) == 5 && out.num ("rope_theta", 0) == 500000.0);
    CHECK (out.boolean ("tie_embeddings", false) && out.str ("activation", "") == "silu" && out.str ("pos_embedding", "") == "rotary");
    CHECK (out.num ("n_experts", -1) == 0 && out.num ("n_experts_per_tok", -1) == 0);

    auto m = hf_to_nf_config (J (R"({"model_type":"qwen2_moe","hidden_size":32,"num_attention_heads":4,"num_hidden_layers":2,
        "intermediate_size":999,"moe_intermediate_size":24,"num_experts":8,"num_experts_per_tok":2,"norm_topk_prob":false,"vocab_size":50})"),
                              "t");
    CHECK (m.n_experts == 8 && m.d_ff == 24);
    Json mo = J (m.json);
    CHECK (mo.num ("n_experts_per_tok", 0) == 2 && !mo.boolean ("moe_norm_topk", true));
    auto g = hf_to_nf_config (J (R"({"model_type":"granitemoe","hidden_size":32,"num_attention_heads":4,"num_hidden_layers":2,
        "intermediate_size":24,"num_local_experts":4,"num_experts_per_tok":2,"vocab_size":50,"logits_scaling":8.0,"embedding_multiplier":12.0})"),
                              "t");
    CHECK (g.n_experts == 4 && J (g.json).boolean ("moe_norm_topk", false) && J (g.json).num ("logits_scaling", 0) == 8.0);

    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"gpt2"})"), "t"); }, "does not support"));
    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"qwen3","hidden_size":8,"num_attention_heads":2})"), "t"); }, "does not support"));
    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"granitemoehybrid","layer_types":["attention","mamba"]})"), "t"); }, "Mamba"));
    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"llama","hidden_size":30,"num_attention_heads":8})"), "t"); }, "multiple"));
    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"llama","hidden_size":64,"num_attention_heads":8,"head_dim":16})"), "t"); }, "head_dim"));
    CHECK (throws ([] { hf_to_nf_config (J (R"({"model_type":"llama","hidden_size":64,"num_attention_heads":8,"num_key_value_heads":3})"), "t"); }, "inconsistent"));
}

static void test_detect () {
    auto d = tmpdir ();
    CHECK (!is_hf_path (d.string ()));
    write_st (d / "m.safetensors", "{}", 0);
    CHECK (is_hf_path (d.string ()) && is_hf_path ((d / "m.safetensors").string ()) && !is_hf_path ((d / "m.nfw").string ()));
    fs::remove_all (d);
}

int main () {
    std::cout << "=== NanoForge native HF loader unit tests ===\n";
    test_json ();
    test_header ();
    test_config ();
    test_detect ();
    std::cout << "\n"
              << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}
