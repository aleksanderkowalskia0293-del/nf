// =============================================================================
// NanoForge CLI  — nf_cli.cpp
// Usage:
//   nf_cli init    --config tiny|small|medium|large  --out model.nfw [--tok tok.nft]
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

// Simple arg parser
struct Args {
    std::string command;
    std::string model_path;
    std::string tok_path;
    std::string out_path;
    std::string prompt;
    std::string config_name = "small";
    int max_tokens = 128;
    int ctx_len    = 0;        // 0 = use model default (capped by RAM)
    float temperature = 0.8f;
    bool greedy = false;
    unsigned int seed = 42;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model"  && i+1 < argc) a.model_path  = argv[++i];
        if (s == "--tok"    && i+1 < argc) a.tok_path     = argv[++i];
        if (s == "--out"    && i+1 < argc) a.out_path     = argv[++i];
        if (s == "--prompt" && i+1 < argc) a.prompt       = argv[++i];
        if (s == "--config" && i+1 < argc) a.config_name  = argv[++i];
        if (s == "--tokens" && i+1 < argc) a.max_tokens   = std::stoi(argv[++i]);
        if (s == "--ctx"    && i+1 < argc) a.ctx_len      = std::stoi(argv[++i]);
        if (s == "--temp"   && i+1 < argc) a.temperature  = std::stof(argv[++i]);
        if (s == "--seed"   && i+1 < argc) a.seed         = std::stoul(argv[++i]);
        if (s == "--greedy")               a.greedy       = true;
    }
    return a;
}

static void print_usage() {
    std::cout <<
        "NanoForge CLI v1.0.0\n\n"
        "Commands:\n"
        "  init   --config <tiny|small|medium|large> --out <file.nfw> [--tok file.nft]\n"
        "         Create a randomly-initialised model and save weights.\n\n"
        "  run    --model <file.nfw> [--tok <file.nft>] --prompt \"...\"\n"
        "         [--tokens N] [--ctx N] [--temp F] [--seed N] [--greedy]\n"
        "         Run inference on a prompt.\n\n"
        "  info   --model <file.nfw>\n"
        "         Print model architecture summary.\n\n"
        "Examples:\n"
        "  nf_cli init   --config small  --out small.nfw\n"
        "  nf_cli run    --model small.nfw --prompt \"int main\" --tokens 64\n"
        "  nf_cli info   --model small.nfw\n";
}

// ---------------------------------------------------------------------------
// Command: init
// ---------------------------------------------------------------------------
static int cmd_init(Args const& a) {
    nf::ModelConfig cfg;
    if      (a.config_name == "tiny")   cfg = nf::ModelConfig::tiny();
    else if (a.config_name == "small")  cfg = nf::ModelConfig::small();
    else if (a.config_name == "medium") cfg = nf::ModelConfig::medium();
    else if (a.config_name == "large")  cfg = nf::ModelConfig::large();
    else {
        std::cerr << "Unknown config '" << a.config_name << "'\n";
        return 1;
    }

    std::cout << "Creating " << cfg.summary() << "\n";
    std::cout << "Initialising random weights...\n";

    auto t0 = std::chrono::steady_clock::now();
    nf::WeightMap wm = nf::WeightMap::random_init(cfg);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count();

    std::string out = a.out_path.empty() ? "model.nfw" : a.out_path;
    wm.save(out);
    std::cout << "Saved to " << out << "  (" << ms << " ms)\n";
    std::cout << "Total params: " << wm.total_params() / 1e6f << "M\n";

    // Save a byte-level tokenizer if requested
    if (!a.tok_path.empty()) {
        nf::Tokenizer tok;
        tok.init_byte_vocab();
        tok.save(a.tok_path);
        std::cout << "Saved tokenizer to " << a.tok_path << "\n";
    }
    return 0;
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

    std::cout << nf_model_summary(h) << "\n";
    std::cout << "SIMD kernel: " << nf_simd_kernel_info() << "\n";
    nf_set_seed(h, a.seed);

    // ---- Generate ---------------------------------------------------------
    char out_buf[65536] = {};
    int max_tokens = a.max_tokens;

    // Streaming callback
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

    double elapsed = std::chrono::duration<double>(t1-t0).count();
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
    NfStatus st = nf_load_weights(h, a.model_path.c_str(), nullptr);
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str(st) << "\n";
        nf_free_model(h);
        return 1;
    }

    NfModelParams p{};
    nf_get_params(h, &p);

    std::cout << "=== NanoForge Model Info ===\n";
    std::cout << nf_model_summary(h) << "\n\n";
    std::cout << "Architecture:\n";
    std::cout << "  Vocabulary size  : " << p.vocab_size   << "\n";
    std::cout << "  Embedding dim    : " << p.d_model      << "\n";
    std::cout << "  FFN hidden dim   : " << p.d_ff         << "\n";
    std::cout << "  Attention heads  : " << p.n_heads      << "\n";
    std::cout << "  KV heads         : " << p.n_kv_heads   << "\n";
    std::cout << "  Layers           : " << p.n_layers     << "\n";
    std::cout << "  Context window   : " << p.max_seq_len  << " tokens\n";

    // Show KV cache memory estimate
    int d_head = (p.n_heads > 0) ? (p.d_model / p.n_heads) : 64;
    int64_t kv_bytes = (int64_t)p.n_layers * 2 * p.max_seq_len *
                       p.n_kv_heads * d_head * sizeof(float);
    std::cout << "  KV cache size    : " << (kv_bytes / 1024 / 1024)
              << " MB  (at max context)\n\n";
    std::cout << "Sampling defaults:\n";
    std::cout << "  Temperature      : " << p.temperature  << "\n";
    std::cout << "  Top-p            : " << p.top_p        << "\n";
    std::cout << "  Top-k            : " << p.top_k        << "\n";
    std::cout << "  Max new tokens   : " << p.max_new_tokens << "\n";
    std::cout << "\nBackend: "    << nf_backend_info()     << "\n";
    std::cout <<   "SIMD kernel: " << nf_simd_kernel_info() << "\n";

    nf_free_model(h);
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 0; }
    Args a = parse_args(argc, argv);

    if (a.command == "init") return cmd_init(a);
    if (a.command == "run")  return cmd_run(a);
    if (a.command == "info") return cmd_info(a);

    std::cerr << "Unknown command '" << a.command << "'\n\n";
    print_usage();
    return 1;
}
