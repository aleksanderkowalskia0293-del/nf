// =============================================================================
// NanoForge CLI  — nf_cli.cpp
// Usage:
//   nf_cli init    [disabled] throws — download weights from huggingface.co
//                  and use tools/converter/ instead.
//   nf_cli run     --model model.nfw [--tok tok.nft] --prompt "..." [--tokens 128]
//   nf_cli info    --model model.nfw
// =============================================================================
#include "../include/model/transformer.hpp"
#include "../include/model/tokenizer.hpp"
#include "../include/api/nanoforge.h"
#include <iostream>
#include <string>
#include <vector>
#include <cstring>
#include <chrono>
#include <stdexcept>

// Simple arg parser
struct Args {
    std::string command;
    std::string model_path;
    std::string tok_path;
    std::string out_path;
    std::string prompt;
    std::string config_name = "small";
    int max_tokens = 128;
    int ctx_len = 0;        // 0 = use model default (capped by RAM)
    float temperature = 0.8f;
    bool greedy = false;
    unsigned int seed = 42;
    std::string backend = "auto";   // auto|cpu|opencl|sycl
    std::string kv_cache = "f32";   // f32|f16|q8_0 — see NfKVCacheType
    float repeat_penalty = 1.0f;    // 1.0 = off. See GenerationConfig.
    float freq_penalty = 0.0f;      // 0.0 = off.
    float presence_penalty = 0.0f;  // 0.0 = off.
    int no_repeat_ngram = 0;        // 0 = off.
    std::vector<std::string> stop_strings; // repeatable --stop "..."
};

// Maps the --kv-cache string to an NfKVCacheType. Returns false (and prints
// an error) on an unrecognized value.
static bool parse_kv_cache_type(std::string const& name, NfKVCacheType& out) {
    if (name == "f32")       out = NF_KV_F32;
    else if (name == "f16")  out = NF_KV_F16;
    else if (name == "q8_0" || name == "q8") out = NF_KV_Q8_0;
    else {
        std::cerr << "Unknown --kv-cache '" << name << "' (expected f32|f16|q8_0)\n";
        return false;
    }
    return true;
}

// Maps the --backend string to an NfBackend and applies it via
// nf_set_backend(). Prints what was requested and what actually ended up
// active (auto/opencl/sycl can silently fall back to CPU if unavailable
// or not compiled in), so the user isn't left guessing from
// nf_backend_capabilities() output alone.
static bool apply_backend(std::string const& name) {
    NfBackend b;
    if (name == "auto")   b = NF_BACKEND_AUTO;
    else if (name == "cpu")    b = NF_BACKEND_CPU;
    else if (name == "opencl") b = NF_BACKEND_OPENCL;
    else if (name == "sycl")   b = NF_BACKEND_SYCL;
    else {
        std::cerr << "Unknown --backend '" << name << "' (expected auto|cpu|opencl|sycl)\n";
        return false;
    }

    NfStatus st = nf_set_backend(b);
    if (st != NF_OK) {
        std::cerr << "Warning: nf_set_backend(\"" << name << "\") failed: "
            << nf_status_str(st) << " — staying on previous backend\n";
    }

    std::cout << "Backend requested: " << name << "\n";
    std::cout << "Backend active   : " << nf_backend_info() << "\n";
    return true;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) a.model_path = argv[++i];
        if (s == "--tok" && i + 1 < argc) a.tok_path = argv[++i];
        if (s == "--out" && i + 1 < argc) a.out_path = argv[++i];
        if (s == "--prompt" && i + 1 < argc) a.prompt = argv[++i];
        if (s == "--config" && i + 1 < argc) a.config_name = argv[++i];
        if (s == "--tokens" && i + 1 < argc) a.max_tokens = std::stoi(argv[++i]);
        if (s == "--ctx" && i + 1 < argc) a.ctx_len = std::stoi(argv[++i]);
        if (s == "--temp" && i + 1 < argc) a.temperature = std::stof(argv[++i]);
        if (s == "--seed" && i + 1 < argc) a.seed = std::stoul(argv[++i]);
        if (s == "--backend" && i + 1 < argc) a.backend = argv[++i];
        if (s == "--kv-cache" && i + 1 < argc) a.kv_cache = argv[++i];
        if (s == "--repeat-penalty" && i + 1 < argc) a.repeat_penalty = std::stof(argv[++i]);
        if (s == "--freq-penalty" && i + 1 < argc) a.freq_penalty = std::stof(argv[++i]);
        if (s == "--presence-penalty" && i + 1 < argc) a.presence_penalty = std::stof(argv[++i]);
        if (s == "--no-repeat-ngram" && i + 1 < argc) a.no_repeat_ngram = std::stoi(argv[++i]);
        if (s == "--stop" && i + 1 < argc) a.stop_strings.push_back(argv[++i]);
        if (s == "--greedy")               a.greedy = true;
    }
    return a;
}

static void print_usage() {
    std::cout <<
        "NanoForge CLI v1.1.0\n\n"
        "Commands:\n"
        "  init   [disabled] Random weights aren't a usable model.\n"
        "         Download pretrained weights from https://huggingface.co and\n"
        "         convert them with tools/converter/ instead (see below).\n\n"
        "  run    --model <file.nfw> [--tok <file.nft>] --prompt \"...\"\n"
        "         [--tokens N] [--ctx N] [--temp F] [--seed N] [--greedy]\n"
        "         [--backend auto|cpu|opencl|sycl] [--kv-cache f32|f16|q8_0]\n"
        "         [--repeat-penalty F] [--freq-penalty F] [--presence-penalty F]\n"
        "         [--no-repeat-ngram N] [--stop \"...\"]  (--stop is repeatable)\n"
        "         Run inference on a prompt.\n\n"
        "  info   --model <file.nfw> [--backend auto|cpu|opencl|sycl] [--kv-cache f32|f16|q8_0]\n"
        "         Print model architecture summary.\n\n"
        "Getting a model:\n"
        "  Download pretrained weights from https://huggingface.co and use the\n"
        "  converters in tools/converter/ (convert_safetensors.py, convert_gguf.py,\n"
        "  convert_llama.py, convert_gpt2.py) to produce a .nfw file.\n\n"
        "KV cache dtype (--kv-cache):\n"
        "  f32   full precision, default, largest memory footprint\n"
        "  f16   half precision, ~2x smaller, effectively lossless\n"
        "  q8_0  8-bit + per-token scale, ~4x smaller, small quantization noise\n"
        "  Lower precision lets a longer --ctx fit in the same RAM budget.\n\n"
        "Repetition control (no hard limits enforced — practical ranges):\n"
        "  --repeat-penalty    1.0 = off (default). Useful range 1.0-1.5;\n"
        "                      above ~2.0 tends to degrade coherence.\n"
        "                      Negative values invert the effect (encourage\n"
        "                      repeats instead of discouraging them) — avoid.\n"
        "  --freq-penalty      0.0 = off (default). Useful range 0.0-2.0.\n"
        "  --presence-penalty  0.0 = off (default). Useful range 0.0-2.0.\n"
        "                      Both scale a raw logit subtraction, so very\n"
        "                      large values (100+) can permanently exclude\n"
        "                      a token; negative values invert the effect.\n"
        "  --no-repeat-ngram   0 = off (default). Useful range 2-4. Values\n"
        "                      <=1 are always a no-op (by design).\n\n"
        "Examples:\n"
        "  nf_cli run    --model small.nfw --prompt \"int main\" --tokens 64\n"
        "  nf_cli run    --model small.nfw --prompt \"int main\" --kv-cache q8_0 --ctx 8192\n"
        "  nf_cli info   --model small.nfw\n";
}

// ---------------------------------------------------------------------------
// Command: init
// ---------------------------------------------------------------------------
static int cmd_init(Args const& a) {
    throw std::runtime_error(
        "nf_cli init is disabled: randomly-initialised weights are not a usable model.\n"
        "Download pretrained weights from https://huggingface.co and convert them with\n"
        "the scripts in tools/converter/ (e.g. convert_safetensors.py, convert_gguf.py,\n"
        "convert_llama.py, convert_gpt2.py) to produce a .nfw file for `nf_cli run`."
    );
}

// ---------------------------------------------------------------------------
// Command: run
// ---------------------------------------------------------------------------
static int cmd_run(Args const& a) {
    if (a.model_path.empty()) {
        std::cerr << "No --model specified\n";
        return 1;
    }
    if (a.prompt.empty()) {
        std::cerr << "No --prompt specified\n";
        return 1;
    }

    // ---- Load model -------------------------------------------------------
    std::cout << "Loading model from " << a.model_path << " ...\n";

    NfModel h = nf_create_model();
    if (!h) { std::cerr << "Failed to allocate model\n"; return 1; }

    // Select compute backend before loading weights / running inference.
    // The backend registry is a process-wide singleton (not per-model), so
    // it just needs to be set once, before the first op runs.
    if (!apply_backend(a.backend)) { nf_free_model(h); return 1; }

    // If --ctx specified, patch config.json or override after load
    // by setting max_seq_len before KV cache allocation.
    // We do this by writing a temporary override via nf_set_ctx (added below),
    // or simply by capping in nf_load_weights via params.
    // Simplest: override max_new_tokens and context via NfModelParams after load.
    NfStatus st = nf_load_weights(h, a.model_path.c_str(),
        a.tok_path.empty() ? nullptr : a.tok_path.c_str());
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str(st) << "\n";
        nf_free_model(h);
        return 1;
    }

    // Apply --ctx override (auto-cap already happened inside nf_load_weights)
    if (a.ctx_len > 0) {
        NfStatus cs = nf_set_ctx(h, a.ctx_len);
        if (cs == NF_OK)
            std::cout << "Context set to " << a.ctx_len << " tokens\n";
    }

    // Apply --kv-cache dtype (default f32 is a no-op vs. what nf_load_weights
    // already allocated; f16/q8_0 reallocate the cache at the smaller size).
    {
        NfKVCacheType kvt;
        if (!parse_kv_cache_type(a.kv_cache, kvt)) { nf_free_model(h); return 1; }
        NfStatus ks = nf_set_kv_cache_type(h, kvt);
        if (ks != NF_OK) {
            std::cerr << "Warning: nf_set_kv_cache_type(\"" << a.kv_cache
                << "\") failed: " << nf_status_str(ks) << "\n";
        }
        else {
            std::cout << "KV cache dtype   : " << a.kv_cache
                << "  (" << (nf_kv_cache_bytes(h) / 1024 / 1024) << " MB)\n";
        }
    }

    std::cout << nf_model_summary(h) << "\n";
    std::cout << "SIMD kernel: " << nf_simd_kernel_info() << "\n";
    std::cout << "Capabilities (GPU/CPU): " << nf_backend_capabilities() << "\n";
    nf_set_seed(h, a.seed);

    // Apply repetition-control overrides. Only touches generation/sampling
    // fields (see nf_set_generation_params doc) — start from whatever the
    // model's config.json set as defaults, then layer the CLI's explicit
    // choices on top so a config.json without these fields still works
    // (they default to "off" — see NfModelParams/GenerationConfig).
    {
        NfModelParams p{};
        nf_get_params(h, &p); // seed p with the model's current settings
        p.repetition_penalty = a.repeat_penalty;
        p.frequency_penalty = a.freq_penalty;
        p.presence_penalty = a.presence_penalty;
        p.no_repeat_ngram_size = a.no_repeat_ngram;
        if (a.greedy) p.use_sampling = 0;
        NfStatus gs = nf_set_generation_params(h, &p);
        if (gs != NF_OK) {
            std::cerr << "Warning: nf_set_generation_params failed: "
                << nf_status_str(gs) << "\n";
        }
    }

    if (!a.stop_strings.empty()) {
        std::vector<const char*> stop_ptrs;
        stop_ptrs.reserve(a.stop_strings.size());
        for (auto const& s : a.stop_strings) stop_ptrs.push_back(s.c_str());
        NfStatus ss = nf_set_stop_strings(h, stop_ptrs.data(), (int32_t)stop_ptrs.size());
        if (ss != NF_OK) {
            std::cerr << "Warning: nf_set_stop_strings failed: "
                << nf_status_str(ss) << "\n";
        }
        else {
            std::cout << "Stop strings     : " << a.stop_strings.size() << " configured\n";
        }
    }

    // ---- Generate ---------------------------------------------------------
    char out_buf[65536] = {};
    int max_tokens = a.max_tokens;

    // Streaming callback: prints each token's text as it's generated. Note
    // that with --stop configured, the matched stop string itself gets
    // printed here in real time (tokens are streamed as they're sampled,
    // before NanoForge knows a stop condition will be hit) — it's only
    // trimmed from the RETURNED text (out_buf / stopped.text), which is
    // what any programmatic caller actually receives. This is a real,
    // unavoidable property of streaming: you can't un-print output that's
    // already been flushed to the terminal or sent to a caller.
    auto cb = [](void* /*ud*/, int32_t /*id*/, const char* tok_str) -> int {
        if (tok_str && tok_str[0]) std::cout << tok_str << std::flush;
        return 1;
        };

    std::cout << "\n--- Prompt ---\n" << a.prompt << "\n--- Output ---\n";

    auto t0 = std::chrono::steady_clock::now();
    st = nf_generate_text(h, a.prompt.c_str(), out_buf, sizeof(out_buf),
        max_tokens, cb, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "\n";

    if (st != NF_OK)
        std::cerr << "Generation error: " << nf_status_str(st) << "\n";

    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    int ctx = nf_context_length(h);
    std::cout << "\n[" << ctx << " tokens in context, "
        << std::fixed << elapsed << "s]\n";

    nf_free_model(h);
    return st == NF_OK ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Command: info
// ---------------------------------------------------------------------------
static int cmd_info(Args const& a) {
    if (a.model_path.empty()) {
        std::cerr << "No --model specified\n";
        return 1;
    }

    NfModel h = nf_create_model();
    if (!h) { std::cerr << "Failed to allocate model\n"; return 1; }
    if (!apply_backend(a.backend)) { nf_free_model(h); return 1; }

    NfStatus st = nf_load_weights(h, a.model_path.c_str(), nullptr);
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str(st) << "\n";
        nf_free_model(h);
        return 1;
    }

    // Apply --kv-cache so the printed estimate reflects the dtype the user
    // is actually asking about, not just whatever nf_load_weights defaulted to.
    {
        NfKVCacheType kvt;
        if (!parse_kv_cache_type(a.kv_cache, kvt)) { nf_free_model(h); return 1; }
        nf_set_kv_cache_type(h, kvt);  // best-effort; falls back silently on error
    }

    NfModelParams p{};
    nf_get_params(h, &p);

    std::cout << "=== NanoForge Model Info ===\n";
    std::cout << nf_model_summary(h) << "\n\n";
    std::cout << "Architecture:\n";
    std::cout << "  Vocabulary size  : " << p.vocab_size << "\n";
    std::cout << "  Embedding dim    : " << p.d_model << "\n";
    std::cout << "  FFN hidden dim   : " << p.d_ff << "\n";
    std::cout << "  Attention heads  : " << p.n_heads << "\n";
    std::cout << "  KV heads         : " << p.n_kv_heads << "\n";
    std::cout << "  Layers           : " << p.n_layers << "\n";
    std::cout << "  Context window   : " << p.max_seq_len << " tokens\n";

    // Show KV cache memory at the currently-configured dtype (accurate for
    // f32/f16/q8_0, unlike a hardcoded sizeof(float) estimate).
    std::cout << "  KV cache dtype   : " << a.kv_cache << "\n";
    std::cout << "  KV cache size    : " << (nf_kv_cache_bytes(h) / 1024 / 1024)
        << " MB  (at max context)\n\n";
    std::cout << "Sampling defaults:\n";
    std::cout << "  Temperature      : " << p.temperature << "\n";
    std::cout << "  Top-p            : " << p.top_p << "\n";
    std::cout << "  Top-k            : " << p.top_k << "\n";
    std::cout << "  Max new tokens   : " << p.max_new_tokens << "\n";
    std::cout << "\nBackend: " << nf_backend_info() << "\n";
    std::cout << "SIMD kernel: " << nf_simd_kernel_info() << "\n";
    std::cout << "\nPer-op dispatch:\n  " << nf_backend_capabilities() << "\n";

    nf_free_model(h);
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 0; }
    Args a = parse_args(argc, argv);

    try {
        if (a.command == "init") return cmd_init(a);
        if (a.command == "run")  return cmd_run(a);
        if (a.command == "info") return cmd_info(a);
    }
    catch (std::exception const& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    std::cerr << "Unknown command '" << a.command << "'\n\n";
    print_usage();
    return 1;
}