// =============================================================================
// NanoForge CLI  — nf_cli.cpp
// Usage:
//   nf_cli init    [disabled] throws — download weights from huggingface.co
//                  and use tools/converter/ instead.
//   nf_cli run     --model model.nfw [--tok tok.nft] --prompt "..." [--tokens 128]
//   nf_cli batch   --model model.nfw [--tok tok.nft] (--prompt "..." ... | --prompts-file f.txt)
//                  [--tokens 128] [--batch-size 8] [--prefill-chunk 512]
//   nf_cli chat    --model model.nfw --tok tok.nft [--template plain|chatml|llama2]
//                  [--system "..."] [--ensemble 2] [--show-drafts]
//   nf_cli info    --model model.nfw
//   nf_cli agent   --model model.nfw [--tok tok.nft] --task "..." [--agent-config agent.json]
// =============================================================================
#include "transformer.hpp"
#include "tokenizer.hpp"
#include "nanoforge.h"
#include "chat_util.hpp"
#include "agent_config.hpp"
#include "agent_loop.hpp"
#include "sandbox_factory.hpp"
#include <iostream>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <memory>

// Simple arg parser
struct Args {
    std::string command;
    std::string model_path;
    std::string tok_path;
    std::string out_path;
    std::string prompt;
    std::vector<std::string> prompts; // every --prompt occurrence (used by `batch`)
    std::string prompts_file;         // --prompts-file: one prompt per line (used by `batch`)
    int batch_size = 8;               // --batch-size: sequences decoded together
    int prefill_chunk = 0;            // --prefill-chunk: 0 = library default, <0 = unlimited
    std::string config_name = "small";
    int max_tokens = 128;
    int ctx_len = 0; // 0 = use model default (capped by RAM)
    float temperature = 0.8f;
    bool greedy = false;
    unsigned int seed = 42;
    std::string backend = "auto";          // auto|cpu|opencl|sycl
    std::string kv_cache = "f32";          // f32|f16|q8_0 — see NfKVCacheType
    float repeat_penalty = 1.0f;           // 1.0 = off. See GenerationConfig.
    float freq_penalty = 0.0f;             // 0.0 = off.
    float presence_penalty = 0.0f;         // 0.0 = off.
    int no_repeat_ngram = 0;               // 0 = off.
    int spec = 0;                          // --spec N: speculative decoding, up to N drafted tokens/pass (0 = off)
    std::string draft_model;               // --draft-model <file.nfw|self>: draft with a second model (lossless)
    std::string draft_tok;                 // --draft-tok <file.nft>: tokenizer of the draft model (default: --tok)
    std::string ensemble_from = "main";    // --ensemble-from main|draft: which model writes the N chat drafts
    std::vector<std::string> stop_strings; // repeatable --stop "..."

    // chat command
    std::string system;                  // --system "..." (system prompt)
    std::string chat_template = "plain"; // --template plain|chatml|llama2
    int ensemble = 1;                    // --ensemble N: N parallel drafts then merge (1 = off)
    bool show_drafts = false;            // --show-drafts: print each draft before the merged answer
    int merge_tokens = 0;                // --merge-tokens: max tokens of the merged answer (0 = --tokens)

    // agent command
    std::string task;                     // --task "..." (the coding task for the agent)
    std::string agent_config_path;        // --agent-config agent.json (optional; defaults below)
    std::string sandbox_backend_override; // --sandbox auto|hyperv|podman|none (overrides config file)
};

// Maps the --kv-cache string to an NfKVCacheType. Returns false (and prints
// an error) on an unrecognized value.
static bool parse_kv_cache_type (std::string const& name, NfKVCacheType& out) {
    if (name == "f32")
        out = NF_KV_F32;
    else if (name == "f16")
        out = NF_KV_F16;
    else if (name == "q8_0" || name == "q8")
        out = NF_KV_Q8_0;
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
static bool apply_backend (std::string const& name) {
    NfBackend b;
    if (name == "auto")
        b = NF_BACKEND_AUTO;
    else if (name == "cpu")
        b = NF_BACKEND_CPU;
    else if (name == "opencl")
        b = NF_BACKEND_OPENCL;
    else if (name == "sycl")
        b = NF_BACKEND_SYCL;
    else {
        std::cerr << "Unknown --backend '" << name << "' (expected auto|cpu|opencl|sycl)\n";
        return false;
    }

    NfStatus st = nf_set_backend (b);
    if (st != NF_OK) {
        std::cerr << "Warning: nf_set_backend(\"" << name << "\") failed: "
                  << nf_status_str (st) << " — staying on previous backend\n";
    }

    std::cout << "Backend requested: " << name << "\n";
    std::cout << "Backend active   : " << nf_backend_info () << "\n";
    return true;
}

static Args parse_args (int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) a.model_path = argv[++i];
        if (s == "--tok" && i + 1 < argc) a.tok_path = argv[++i];
        if (s == "--out" && i + 1 < argc) a.out_path = argv[++i];
        if (s == "--prompt" && i + 1 < argc) {
            a.prompt = argv[++i];
            a.prompts.push_back (a.prompt);
        }
        if (s == "--prompts-file" && i + 1 < argc) a.prompts_file = argv[++i];
        if (s == "--batch-size" && i + 1 < argc) a.batch_size = std::stoi (argv[++i]);
        if (s == "--prefill-chunk" && i + 1 < argc) a.prefill_chunk = std::stoi (argv[++i]);
        if (s == "--config" && i + 1 < argc) a.config_name = argv[++i];
        if (s == "--tokens" && i + 1 < argc) a.max_tokens = std::stoi (argv[++i]);
        if (s == "--ctx" && i + 1 < argc) a.ctx_len = std::stoi (argv[++i]);
        if (s == "--temp" && i + 1 < argc) a.temperature = std::stof (argv[++i]);
        if (s == "--seed" && i + 1 < argc) a.seed = std::stoul (argv[++i]);
        if (s == "--backend" && i + 1 < argc) a.backend = argv[++i];
        if (s == "--kv-cache" && i + 1 < argc) a.kv_cache = argv[++i];
        if (s == "--repeat-penalty" && i + 1 < argc) a.repeat_penalty = std::stof (argv[++i]);
        if (s == "--freq-penalty" && i + 1 < argc) a.freq_penalty = std::stof (argv[++i]);
        if (s == "--presence-penalty" && i + 1 < argc) a.presence_penalty = std::stof (argv[++i]);
        if (s == "--no-repeat-ngram" && i + 1 < argc) a.no_repeat_ngram = std::stoi (argv[++i]);
        if (s == "--spec" && i + 1 < argc) a.spec = std::stoi (argv[++i]);
        if (s == "--draft-model" && i + 1 < argc) a.draft_model = argv[++i];
        if (s == "--draft-tok" && i + 1 < argc) a.draft_tok = argv[++i];
        if (s == "--ensemble-from" && i + 1 < argc) a.ensemble_from = argv[++i];
        if (s == "--stop" && i + 1 < argc) a.stop_strings.push_back (argv[++i]);
        if (s == "--greedy") a.greedy = true;
        if (s == "--system" && i + 1 < argc) a.system = argv[++i];
        if (s == "--template" && i + 1 < argc) a.chat_template = argv[++i];
        if (s == "--ensemble" && i + 1 < argc) a.ensemble = std::stoi (argv[++i]);
        if (s == "--show-drafts") a.show_drafts = true;
        if (s == "--merge-tokens" && i + 1 < argc) a.merge_tokens = std::stoi (argv[++i]);
        if (s == "--task" && i + 1 < argc) a.task = argv[++i];
        if (s == "--agent-config" && i + 1 < argc) a.agent_config_path = argv[++i];
        if (s == "--sandbox" && i + 1 < argc) a.sandbox_backend_override = argv[++i];
    }
    return a;
}

static void print_usage () {
    std::cout << "NanoForge CLI v1.2.2\n\n"
                 "Commands:\n"
                 "  init   [disabled] Random weights aren't a usable model.\n"
                 "         Download pretrained weights from https://huggingface.co and\n"
                 "         convert them with tools/converter/ instead (see below).\n\n"
                 "  run    --model <file.nfw> [--tok <file.nft>] --prompt \"...\"\n"
                 "         [--tokens N] [--ctx N] [--temp F] [--seed N] [--greedy]\n"
                 "         [--backend auto|cpu|opencl|sycl] [--kv-cache f32|f16|q8_0]\n"
                 "         [--repeat-penalty F] [--freq-penalty F] [--presence-penalty F]\n"
                 "         [--no-repeat-ngram N] [--stop \"...\"]  (--stop is repeatable)\n"
                 "         [--spec N] [--draft-model <file.nfw|self>] [--draft-tok <file.nft>]\n"
                 "         Run inference on a prompt. --spec N turns on speculative decoding: up to\n"
                 "         N tokens guessed from the text so far (prompt-lookup) are verified in ONE\n"
                 "         forward pass, so output that copies/repeats the context (code edits,\n"
                 "         quotes, tool output) decodes faster. Lossless: same text with --greedy,\n"
                 "         same distribution when sampling. Typical N = 4-8. (run and chat only.)\n"
                 "         --draft-model <file.nfw> lets a SECOND model (smaller, or a lower-bit quant\n"
                 "         of the same model, same tokenizer) write the guesses instead; the main model\n"
                 "         still verifies every token, so output is identical to running it alone.\n"
                 "         '--draft-model self' loads the main file again as its own drafter (always\n"
                 "         accepted; proves losslessness, gives no speedup). --draft-tok overrides the\n"
                 "         draft tokenizer (default: --tok). Implies --spec 5 unless --spec is given.\n\n"
                 "  batch  --model <file.nfw> [--tok <file.nft>]\n"
                 "         (--prompt \"...\" [--prompt \"...\" ...] | --prompts-file <file>)\n"
                 "         [--tokens N] [--batch-size N] [--prefill-chunk N] [--ctx N] [--temp F]\n"
                 "         [--seed N] [--greedy] [--backend ...] [--kv-cache ...] [repetition/stop opts]\n"
                 "         Generate for many prompts at once. Prompts are decoded TOGETHER, so the\n"
                 "         model weights are read once per step for all of them: throughput rises\n"
                 "         with --batch-size (default 8) instead of every prompt paying for its own\n"
                 "         pass over the weights. --prompts-file holds one prompt per line (blank\n"
                 "         lines skipped). More prompts than --batch-size queue up and start as\n"
                 "         earlier ones finish. --prefill-chunk caps prompt tokens fed per step\n"
                 "         (default 512, -1 = unlimited) so a long prompt can't stall the others.\n"
                 "         Results are printed in input order (--prompt arguments first, then the\n"
                 "         lines of --prompts-file).\n\n"
                 "  chat   --model <file.nfw> --tok <file.nft> [--template plain|chatml|llama2]\n"
                 "         [--system \"...\"] [--tokens N] [--ctx N] [--temp F] [--seed N] [--greedy]\n"
                 "         [--ensemble N] [--show-drafts] [--merge-tokens N] [--stop \"...\"] [...]\n"
                 "         Interactive chat. The conversation history is formatted with the chosen\n"
                 "         template and re-sent each turn; when it would not fit the context window\n"
                 "         (minus room for the reply) the OLDEST turns are dropped automatically.\n"
                 "         The system prompt and your newest message are never dropped.\n"
                 "         --ensemble N (N >= 2) answers each message with N independent drafts\n"
                 "         generated IN PARALLEL as one batch (sampling is forced on so they differ),\n"
                 "         then asks the model to merge the best ideas of all drafts into one final\n"
                 "         answer, which is what gets printed and kept in the history. --show-drafts\n"
                 "         also prints the drafts. --ensemble-from draft (needs --draft-model) lets\n"
                 "         the cheap draft model write the N drafts while the main model merges them.\n"
                 "         --draft-model also speeds up single replies and the merge step losslessly.\n"
                 "         Chat commands: /help /reset /system <text>\n"
                 "         /ensemble <n> /history /quit\n\n"
                 "  info   --model <file.nfw> [--backend auto|cpu|opencl|sycl] [--kv-cache f32|f16|q8_0]\n"
                 "         Print model architecture summary.\n\n"
                 "  agent  --model <file.nfw> [--tok <file.nft>] --task \"...\"\n"
                 "         [--agent-config agent.json] [--sandbox auto|hyperv|podman|none]\n"
                 "         Run the coding-agent loop: the model calls exec/write_file/\n"
                 "         read_file/finish as JSON tool-call blocks; each exec runs inside\n"
                 "         an isolated sandbox (Hyper-V on Windows, Podman on Linux by\n"
                 "         default -- see --sandbox and agent-config-example.json).\n\n"
                 "Getting a model:\n"
                 "  Download pretrained weights from https://huggingface.co and use the\n"
                 "  converters in tools/converter/ (convert_safetensors.py, convert_gguf.py,\n"
                 "  convert_llama.py, convert_gpt2.py) to produce a .nfw file.\n\n"
                 "KV cache dtype (--kv-cache):\n"
                 "  f32   full precision, default, largest memory footprint\n"
                 "  f16   half precision, ~2x smaller, effectively lossless\n"
                 "  q8_0  8-bit + per-token scale, ~4x smaller, small quantization noise\n"
                 "  Lower precision lets a longer --ctx fit in the same RAM budget.\n\n"
                 "Weight formats (.nfw, chosen at conversion time -- the loader auto-detects):\n"
                 "  f16 / f32 (v3)   plain weights\n"
                 "  v4 quantised     int8 | int4 | fp8 (E4M3) | fp8_e5m2 | fp4 (E2M1) | nf4, one f16\n"
                 "                   scale per --group (default 32) elements; weights STAY quantised\n"
                 "                   in RAM (~2x / ~4x less memory + DRAM traffic than f16 / f32).\n"
                 "    convert:   python tools/converter/convert_safetensors.py --model <dir> --out <dir> --quant int4\n"
                 "    re-quant:  python tools/converter/quantize_nfw.py in.nfw out.nfw --quant int8 [--group 64]\n"
                 "    NF_DEQUANT_LOAD=1 expands quantised weights to f32 at load (debugging).\n"
                 "    Dedicated fused dequant GEMV/GEMM kernels: AVX2+FMA, or AVX1+F16C (Ivy Bridge);\n"
                 "    NF_QK_ISA=avx1|off forces a lower kernel set, NF_QGEMM=off disables them.\n\n"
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
                 "  nf_cli batch  --model small.nfw --prompts-file prompts.txt --tokens 64 --batch-size 8\n"
                 "  nf_cli chat   --model small.nfw --tok small.nft --template chatml --ensemble 2\n"
                 "  nf_cli info   --model small.nfw\n";
}

// ---------------------------------------------------------------------------
// Command: init
// ---------------------------------------------------------------------------
static int cmd_init (Args const& a) {
    throw std::runtime_error (
        "nf_cli init is disabled: randomly-initialised weights are not a usable model.\n"
        "Download pretrained weights from https://huggingface.co and convert them with\n"
        "the scripts in tools/converter/ (e.g. convert_safetensors.py, convert_gguf.py,\n"
        "convert_llama.py, convert_gpt2.py) to produce a .nfw file for `nf_cli run`.");
}

// ---------------------------------------------------------------------------
// Shared by `run` and `batch`: applies --ctx / --kv-cache / --seed /
// repetition-control / --stop to a freshly loaded model and prints the usual
// model banner. Returns false on a fatal option error (already reported).
// ---------------------------------------------------------------------------
// ---- draft model (--draft-model) -------------------------------------------
// The draft handle is owned by the CLI for the life of the process. Freeing the
// main model first is fine: nf_free_model() detaches the pair on either side.
static NfModel g_draft = nullptr;
static void free_draft_at_exit () {
    if (g_draft) nf_free_model (g_draft);
    g_draft = nullptr;
}

// Loads --draft-model ("self" = the main file again; mmap shares its pages) and
// attaches it to `h`. Output stays identical to the main model alone; see
// nf_set_draft_model. Returns false (after printing why) on any failure.
static bool attach_draft_model (NfModel h, Args const& a) {
    if (a.draft_model.empty ()) return true;
    const bool self = (a.draft_model == "self");
    const std::string path = self ? a.model_path : a.draft_model;
    const std::string tok = !a.draft_tok.empty () ? a.draft_tok : a.tok_path;
    std::cout << "Loading draft model from " << path << (self ? "  (same model: lossless check only, no speedup)" : "") << " ...\n";
    NfModel d = nf_create_model ();
    if (!d) {
        std::cerr << "Failed to allocate draft model\n";
        return false;
    }
    NfStatus st = nf_load_weights (d, path.c_str (), tok.empty () ? nullptr : tok.c_str ());
    if (st != NF_OK) {
        std::cerr << "Draft model load failed: " << nf_status_str (st) << "\n";
        nf_free_model (d);
        return false;
    }
    if (a.ctx_len > 0) nf_set_ctx (d, a.ctx_len);
    {
        NfKVCacheType kvt;
        if (parse_kv_cache_type (a.kv_cache, kvt)) nf_set_kv_cache_type (d, kvt); // best effort
    }
    st = nf_set_draft_model (h, d);
    if (st != NF_OK) {
        std::cerr << "Draft model is not usable with the main model (" << nf_status_str (st)
                  << "): it must use the same tokenizer/vocabulary.\n";
        nf_free_model (d);
        return false;
    }
    g_draft = d;
    std::atexit (free_draft_at_exit);
    std::cout << "Speculative decoding: draft model attached ("
              << (a.spec > 0 ? a.spec : 5) << " tokens/pass max)\n";
    return true;
}

static bool setup_loaded_model (NfModel h, Args const& a) {
    // Apply --ctx override (auto-cap already happened inside nf_load_weights)
    if (a.ctx_len > 0) {
        NfStatus cs = nf_set_ctx (h, a.ctx_len);
        if (cs == NF_OK)
            std::cout << "Context set to " << a.ctx_len << " tokens\n";
    }

    // Apply --kv-cache dtype (default f32 is a no-op vs. what nf_load_weights
    // already allocated; f16/q8_0 reallocate the cache at the smaller size).
    {
        NfKVCacheType kvt;
        if (!parse_kv_cache_type (a.kv_cache, kvt)) return false;
        NfStatus ks = nf_set_kv_cache_type (h, kvt);
        if (ks != NF_OK) {
            std::cerr << "Warning: nf_set_kv_cache_type(\"" << a.kv_cache
                      << "\") failed: " << nf_status_str (ks) << "\n";
        }
        else {
            std::cout << "KV cache dtype   : " << a.kv_cache
                      << "  (" << (nf_kv_cache_bytes (h) / 1024 / 1024) << " MB)\n";
        }
    }

    std::cout << nf_model_summary (h) << "\n";
    std::cout << "SIMD kernel: " << nf_simd_kernel_info () << "\n";
    std::cout << "Capabilities (GPU/CPU): " << nf_backend_capabilities () << "\n";
    nf_set_seed (h, a.seed);

    // Apply repetition-control overrides. Only touches generation/sampling
    // fields (see nf_set_generation_params doc) — start from whatever the
    // model's config.json set as defaults, then layer the CLI's explicit
    // choices on top so a config.json without these fields still works
    // (they default to "off" — see NfModelParams/GenerationConfig).
    {
        NfModelParams p{};
        nf_get_params (h, &p); // seed p with the model's current settings
        p.repetition_penalty = a.repeat_penalty;
        p.frequency_penalty = a.freq_penalty;
        p.presence_penalty = a.presence_penalty;
        p.no_repeat_ngram_size = a.no_repeat_ngram;
        p.spec_draft_tokens = a.spec;
        if (a.greedy) p.use_sampling = 0;
        NfStatus gs = nf_set_generation_params (h, &p);
        if (gs != NF_OK) {
            std::cerr << "Warning: nf_set_generation_params failed: "
                      << nf_status_str (gs) << "\n";
        }
    }

    if (!a.stop_strings.empty ()) {
        std::vector<const char*> stop_ptrs;
        stop_ptrs.reserve (a.stop_strings.size ());
        for (auto const& s : a.stop_strings) stop_ptrs.push_back (s.c_str ());
        NfStatus ss = nf_set_stop_strings (h, stop_ptrs.data (), (int32_t) stop_ptrs.size ());
        if (ss != NF_OK) {
            std::cerr << "Warning: nf_set_stop_strings failed: "
                      << nf_status_str (ss) << "\n";
        }
        else {
            std::cout << "Stop strings     : " << a.stop_strings.size () << " configured\n";
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Command: run
// ---------------------------------------------------------------------------
static int cmd_run (Args const& a) {
    if (a.model_path.empty ()) {
        std::cerr << "No --model specified\n";
        return 1;
    }
    if (a.prompt.empty ()) {
        std::cerr << "No --prompt specified\n";
        return 1;
    }

    // ---- Load model -------------------------------------------------------
    std::cout << "Loading model from " << a.model_path << " ...\n";

    NfModel h = nf_create_model ();
    if (!h) {
        std::cerr << "Failed to allocate model\n";
        return 1;
    }

    // Select compute backend before loading weights / running inference.
    // The backend registry is a process-wide singleton (not per-model), so
    // it just needs to be set once, before the first op runs.
    if (!apply_backend (a.backend)) {
        nf_free_model (h);
        return 1;
    }

    // If --ctx specified, patch config.json or override after load
    // by setting max_seq_len before KV cache allocation.
    // We do this by writing a temporary override via nf_set_ctx (added below),
    // or simply by capping in nf_load_weights via params.
    // Simplest: override max_new_tokens and context via NfModelParams after load.
    NfStatus st = nf_load_weights (h, a.model_path.c_str (),
                                   a.tok_path.empty () ? nullptr : a.tok_path.c_str ());
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        return 1;
    }

    if (!setup_loaded_model (h, a)) {
        nf_free_model (h);
        return 1;
    }
    if (!attach_draft_model (h, a)) {
        nf_free_model (h);
        return 1;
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
    auto cb = [] (void* /*ud*/, int32_t /*id*/, const char* tok_str) -> int {
        if (tok_str && tok_str[0]) std::cout << tok_str << std::flush;
        return 1;
    };

    std::cout << "\n--- Prompt ---\n"
              << a.prompt << "\n--- Output ---\n";

    auto t0 = std::chrono::steady_clock::now ();
    st = nf_generate_text (h, a.prompt.c_str (), out_buf, sizeof (out_buf),
                           max_tokens, cb, nullptr);
    auto t1 = std::chrono::steady_clock::now ();
    std::cout << "\n";

    if (st != NF_OK)
        std::cerr << "Generation error: " << nf_status_str (st) << "\n";

    double elapsed = std::chrono::duration<double> (t1 - t0).count ();
    int ctx = nf_context_length (h);
    std::cout << "\n[" << ctx << " tokens in context, "
              << std::fixed << elapsed << "s]\n";

    if (a.spec > 0 || !a.draft_model.empty ()) {
        NfSpecStats ss{};
        if (nf_get_spec_stats (h, &ss) == NF_OK && ss.passes > 0) {
            std::cout << "[speculative: " << ss.accepted << "/" << ss.proposed
                      << " drafted tokens accepted, " << ss.generated << " tokens in "
                      << ss.passes << " passes = " << std::setprecision (2)
                      << ((double) ss.generated / ss.passes) << " tok/pass]\n";
        }
    }

    nf_free_model (h);
    return st == NF_OK ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Command: batch
// ---------------------------------------------------------------------------
// Generates for many prompts in one nf_generate_batch() call. Prompts come
// from repeated --prompt and/or --prompts-file (one per line). Output is
// printed per prompt, in input order, after the whole batch finishes (tokens
// of different prompts are produced interleaved, so live streaming of a single
// text would be meaningless here).
static int cmd_batch (Args const& a) {
    if (a.model_path.empty ()) {
        std::cerr << "No --model specified\n";
        return 1;
    }

    std::vector<std::string> prompts = a.prompts;
    if (!a.prompts_file.empty ()) {
        std::ifstream f (a.prompts_file);
        if (!f) {
            std::cerr << "Cannot open --prompts-file '" << a.prompts_file << "'\n";
            return 1;
        }
        std::string line;
        while (std::getline (f, line)) {
            if (!line.empty () && line.back () == '\r') line.pop_back (); // tolerate CRLF files
            if (!line.empty ()) prompts.push_back (line);
        }
    }
    if (prompts.empty ()) {
        std::cerr << "No prompts: give at least one --prompt or a --prompts-file\n";
        return 1;
    }
    if (a.batch_size < 1) {
        std::cerr << "--batch-size must be >= 1\n";
        return 1;
    }

    std::cout << "Loading model from " << a.model_path << " ...\n";
    NfModel h = nf_create_model ();
    if (!h) {
        std::cerr << "Failed to allocate model\n";
        return 1;
    }
    if (!apply_backend (a.backend)) {
        nf_free_model (h);
        return 1;
    }

    NfStatus st = nf_load_weights (h, a.model_path.c_str (),
                                   a.tok_path.empty () ? nullptr : a.tok_path.c_str ());
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        return 1;
    }
    if (!setup_loaded_model (h, a)) {
        nf_free_model (h);
        return 1;
    }

    // ---- Build items --------------------------------------------------------
    constexpr int kOutText = 16384;
    std::vector<NfBatchItem> items (prompts.size ());
    std::memset (items.data (), 0, items.size () * sizeof (NfBatchItem));
    std::vector<std::vector<char>> text_bufs (prompts.size (), std::vector<char> (kOutText, 0));
    for (size_t i = 0; i < prompts.size (); ++i) {
        items[i].prompt = prompts[i].c_str ();
        items[i].max_tokens = a.max_tokens;
        items[i].out_text = text_bufs[i].data ();
        items[i].out_text_cap = kOutText;
    }

    std::cout << "\n--- Batch: " << prompts.size () << " prompt(s), batch size "
              << a.batch_size << " ---\n"
              << std::flush;

    auto t0 = std::chrono::steady_clock::now ();
    st = nf_generate_batch (h, items.data (), (int32_t) items.size (),
                            a.batch_size, a.prefill_chunk, nullptr, nullptr);
    auto t1 = std::chrono::steady_clock::now ();
    double elapsed = std::chrono::duration<double> (t1 - t0).count ();

    if (st != NF_OK) {
        std::cerr << "Batch generation error: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        return 1;
    }

    // ---- Report ---------------------------------------------------------------
    long long total_gen = 0;
    int failed = 0;
    for (size_t i = 0; i < items.size (); ++i) {
        std::cout << "\n[" << i << "] " << prompts[i] << "\n";
        if (items[i].status != NF_OK) {
            std::cout << "    (not run: " << nf_status_str (items[i].status) << ")\n";
            ++failed;
            continue;
        }
        std::cout << "--> " << text_bufs[i].data () << "\n"
                  << "    [" << items[i].n_generated << " tokens"
                  << (items[i].hit_eos ? ", EOS" : "") << "]\n";
        total_gen += items[i].n_generated;
    }
    std::cout << "\n[" << total_gen << " tokens generated across "
              << (items.size () - failed) << " prompt(s) in "
              << std::fixed << elapsed << "s";
    if (elapsed > 0) std::cout << " = " << std::setprecision (1) << (total_gen / elapsed) << " tok/s aggregate";
    std::cout << "]\n";

    nf_free_model (h);
    return failed == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Command: chat
// ---------------------------------------------------------------------------
// Ctrl+C while a reply is being generated stops that reply (the conversation
// continues); Ctrl+C at the input prompt exits as usual.
static volatile std::sig_atomic_t g_chat_generating = 0;
static volatile std::sig_atomic_t g_chat_interrupt = 0;
static void chat_on_sigint (int) {
    if (g_chat_generating) {
        g_chat_interrupt = 1;
        std::signal (SIGINT, chat_on_sigint); // re-arm (Windows resets to default)
    }
    else {
        std::signal (SIGINT, SIG_DFL);
        std::raise (SIGINT);
    }
}

static int chat_single_cb (void* ud, int32_t /*id*/, const char* piece) {
    if (g_chat_interrupt) return 0;
    return static_cast<nfchat::StreamFilter*> (ud)->feed (piece) ? 1 : 0;
}
static int chat_batch_cb (void* ud, int32_t item, int32_t /*id*/, const char* piece) {
    if (g_chat_interrupt) return 0;
    return (*static_cast<std::vector<nfchat::StreamFilter>*> (ud))[(size_t) item].feed (piece) ? 1 : 0;
}

// Token count of `text` as the model will see it (BOS included); < 0 on error.
static int chat_count_tokens (NfModel h, std::string const& text) {
    std::vector<int32_t> ids (text.size () + 16);
    int32_t n = (int32_t) ids.size ();
    if (nf_encode (h, text.c_str (), ids.data (), &n, 1) != NF_OK) return -1;
    return (int) n;
}

// Streams one reply for `prompt` into `f` (prints as it goes if f has a sink).
static NfStatus chat_generate_stream (NfModel h, std::string const& prompt, int max_tokens,
                                      nfchat::StreamFilter& f) {
    char dummy[16] = {}; // nf_generate_text requires an output buffer; we use the filter's text
    g_chat_generating = 1;
    NfStatus st = nf_generate_text (h, prompt.c_str (), dummy, (int32_t) sizeof (dummy),
                                    max_tokens, chat_single_cb, &f);
    g_chat_generating = 0;
    f.finish ();
    return st;
}

static int cmd_chat (Args const& a) {
    using namespace nfchat;
    if (a.model_path.empty ()) {
        std::cerr << "No --model specified\n";
        return 1;
    }
    TemplateKind kind;
    if (!parse_template (a.chat_template, kind)) {
        std::cerr << "Unknown --template '" << a.chat_template << "' (plain|chatml|llama2)\n";
        return 1;
    }
    if (a.ensemble < 1 || a.ensemble > 16) {
        std::cerr << "--ensemble must be in [1, 16]\n";
        return 1;
    }
    if (a.ensemble_from != "main" && a.ensemble_from != "draft") {
        std::cerr << "--ensemble-from must be 'main' or 'draft'\n";
        return 1;
    }
    if (a.ensemble_from == "draft" && a.draft_model.empty ()) {
        std::cerr << "--ensemble-from draft needs --draft-model <file.nfw|self>\n";
        return 1;
    }
    if (a.max_tokens < 1) {
        std::cerr << "--tokens must be >= 1\n";
        return 1;
    }

    std::cout << "Loading model from " << a.model_path << " ...\n";
    NfModel h = nf_create_model ();
    if (!h) {
        std::cerr << "Failed to allocate model\n";
        return 1;
    }
    if (!apply_backend (a.backend)) {
        nf_free_model (h);
        return 1;
    }
    NfStatus st = nf_load_weights (h, a.model_path.c_str (),
                                   a.tok_path.empty () ? nullptr : a.tok_path.c_str ());
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        return 1;
    }
    if (!setup_loaded_model (h, a)) {
        nf_free_model (h);
        return 1;
    }
    if (!attach_draft_model (h, a)) {
        nf_free_model (h);
        return 1;
    }

    if (chat_count_tokens (h, "hello") < 0) {
        std::cerr << "chat needs a tokenizer: pass --tok <file.nft>\n";
        nf_free_model (h);
        return 1;
    }

    // Chat-specific sampling: honour --temp, and force sampling on when drafts
    // must differ (identical greedy drafts would make the merge pointless).
    int ensemble = a.ensemble;
    {
        NfModelParams p{};
        nf_get_params (h, &p);
        p.temperature = a.temperature;
        if (ensemble > 1) {
            if (a.greedy)
                std::cout << "Note: --greedy ignored while --ensemble > 1 (drafts would be identical)\n";
            p.use_sampling = 1;
        }
        nf_set_generation_params (h, &p);
    }
    // --ensemble-from draft: the draft model writes the N drafts (cheap), the main
    // model merges them (and is itself sped up by the draft model, losslessly).
    // The batch uses its own per-sequence state, so it cannot disturb the draft
    // model's KV cache that speculative decoding relies on.
    NfModel batch_h = h;
    if (a.ensemble_from == "draft") {
        batch_h = g_draft;
        NfModelParams dp{};
        nf_get_params (batch_h, &dp);
        dp.temperature = a.temperature;
        dp.use_sampling = 1;
        nf_set_generation_params (batch_h, &dp);
        nf_set_seed (batch_h, a.seed + 1);
    }
    NfModelParams mp{};
    nf_get_params (h, &mp);
    const int max_ctx = mp.max_seq_len;
    // Room kept free for the reply: the prompt must fit in (context - reply).
    auto budget_for = [&] (int reply_tokens) { return max_ctx - std::min (reply_tokens, max_ctx / 2); };
    const int merge_tokens = a.merge_tokens > 0 ? a.merge_tokens : a.max_tokens;

    std::vector<std::string> stops = default_stops (kind);
    stops.insert (stops.end (), a.stop_strings.begin (), a.stop_strings.end ());
    auto count = [&] (std::string const& t) { return chat_count_tokens (h, t); };
    auto print_sink = [] (std::string const& t) { std::cout << t << std::flush; };

    std::vector<Turn> history;
    std::string system = a.system;

    std::cout << "\n=== NanoForge chat ===  template: " << template_name (kind)
              << "  context: " << max_ctx << " tokens  reply: up to " << a.max_tokens << "\n";
    if (ensemble > 1)
        std::cout << "Ensemble: " << ensemble << " parallel drafts, then merged\n";
    std::cout << "Oldest turns are dropped automatically when the history outgrows the context.\n"
                 "Type /help for commands, /quit to exit.\n";

    std::signal (SIGINT, chat_on_sigint);

    std::string line;
    for (;;) {
        std::cout << "\nYou> " << std::flush;
        if (!std::getline (std::cin, line)) break; // EOF
        while (!line.empty () && (line.back () == '\r' || line.back () == ' ' || line.back () == '\t')) line.pop_back ();
        size_t b = line.find_first_not_of (" \t");
        if (b == std::string::npos) continue;
        line.erase (0, b);

        // ---- slash commands -------------------------------------------------
        if (line[0] == '/') {
            std::string cmd = line.substr (0, line.find (' '));
            std::string arg = line.size () > cmd.size () ? line.substr (cmd.size () + 1) : "";
            if (cmd == "/quit" || cmd == "/exit")
                break;
            else if (cmd == "/reset") {
                history.clear ();
                std::cout << "[conversation cleared]\n";
            }
            else if (cmd == "/system") {
                if (arg.empty ())
                    std::cout << "[system prompt: " << (system.empty () ? "(none)" : system) << "]\n";
                else {
                    system = arg;
                    std::cout << "[system prompt set]\n";
                }
            }
            else if (cmd == "/ensemble") {
                int n = arg.empty () ? 0 : std::atoi (arg.c_str ());
                if (n < 1 || n > 16)
                    std::cout << "[usage: /ensemble <1-16>   (1 = off); now " << ensemble << "]\n";
                else {
                    ensemble = n;
                    if (n > 1) {
                        NfModelParams p{};
                        nf_get_params (h, &p);
                        p.use_sampling = 1;
                        nf_set_generation_params (h, &p);
                    }
                    std::cout << "[ensemble: " << (n > 1 ? std::to_string (n) + " drafts, merged" : "off") << "]\n";
                }
            }
            else if (cmd == "/history") {
                int t = chat_count_tokens (h, render (kind, system, history, ""));
                std::cout << "[" << history.size () << " turn(s) kept, ~" << t << " of " << max_ctx << " context tokens]\n";
            }
            else if (cmd == "/help") {
                std::cout << "  /reset            forget the conversation\n"
                             "  /system <text>    set the system prompt (no text: show it)\n"
                             "  /ensemble <n>     n parallel drafts merged into one answer (1 = off)\n"
                             "  /history          show how much context the conversation uses\n"
                             "  /quit             exit\n"
                             "  Ctrl+C            stop the reply being generated\n";
            }
            else
                std::cout << "[unknown command " << cmd << "; try /help]\n";
            continue;
        }

        // ---- fit the new message: trim oldest turns if needed ----------------
        std::vector<Turn> trial = history;
        FitResult fr = fit_history (kind, system, trial, line, budget_for (a.max_tokens), count);
        if (fr.count_error) {
            std::cerr << "[tokenizer error]\n";
            continue;
        }
        if (!fr.ok) {
            std::cout << "[message too long for the context window (" << fr.tokens
                      << " tokens vs " << budget_for (a.max_tokens) << " available) - not sent]\n";
            continue;
        }
        history = std::move (trial);
        if (fr.trimmed > 0)
            std::cout << "[context full: dropped the " << fr.trimmed << " oldest turn(s)]\n";

        std::string answer;

        if (ensemble <= 1) {
            // ---- single reply, streamed ---------------------------------------
            std::cout << "Assistant> " << std::flush;
            StreamFilter f (stops, print_sink);
            g_chat_interrupt = 0;
            auto t0 = std::chrono::steady_clock::now ();
            st = chat_generate_stream (h, fr.prompt, a.max_tokens, f);
            double el = std::chrono::duration<double> (std::chrono::steady_clock::now () - t0).count ();
            std::cout << "\n";
            if (st != NF_OK) {
                std::cerr << "[generation error: " << nf_status_str (st) << "]\n";
                continue;
            }
            if (g_chat_interrupt) {
                std::cout << "[interrupted]\n";
                g_chat_interrupt = 0;
            }
            std::cout << "[" << std::fixed << std::setprecision (2) << el << "s]\n";
            answer = f.text ();
        }
        else {
            // ---- N drafts of the SAME prompt as one batch ---------------------
            std::cout << "[generating " << ensemble << " drafts in parallel"
                      << (batch_h != h ? " with the draft model" : "") << " ...]\n"
                      << std::flush;
            std::vector<StreamFilter> fs;
            for (int i = 0; i < ensemble; ++i) fs.emplace_back (stops, nullptr);
            std::vector<NfBatchItem> items ((size_t) ensemble);
            std::memset (items.data (), 0, items.size () * sizeof (NfBatchItem));
            for (auto& it : items) {
                it.prompt = fr.prompt.c_str ();
                it.max_tokens = a.max_tokens;
            }

            g_chat_interrupt = 0;
            g_chat_generating = 1;
            auto t0 = std::chrono::steady_clock::now ();
            st = nf_generate_batch (batch_h, items.data (), ensemble, ensemble, 0, chat_batch_cb, &fs);
            double el = std::chrono::duration<double> (std::chrono::steady_clock::now () - t0).count ();
            g_chat_generating = 0;
            for (auto& f : fs) f.finish ();
            if (st != NF_OK) {
                std::cerr << "[batch error: " << nf_status_str (st) << "]\n";
                continue;
            }
            if (g_chat_interrupt) {
                std::cout << "[interrupted]\n";
                g_chat_interrupt = 0;
                continue;
            }

            std::vector<std::string> drafts;
            long long toks = 0;
            for (int i = 0; i < ensemble; ++i) {
                toks += items[i].n_generated;
                if (items[i].status == NF_OK && !fs[i].text ().empty ()) drafts.push_back (fs[i].text ());
            }
            std::cout << "[" << drafts.size () << " draft(s), " << toks << " tokens in "
                      << std::fixed << std::setprecision (2) << el << "s";
            if (el > 0) std::cout << " = " << std::setprecision (1) << (toks / el) << " tok/s aggregate";
            std::cout << "]\n";
            if (a.show_drafts)
                for (size_t i = 0; i < drafts.size (); ++i)
                    std::cout << "\n--- Draft " << (i + 1) << " ---\n"
                              << drafts[i] << "\n";

            if (drafts.empty ()) {
                std::cout << "[no usable draft was produced]\n";
                continue;
            }
            if (drafts.size () == 1) {
                std::cout << "Assistant> " << drafts[0] << "\n[only one usable draft; nothing to merge]\n";
                answer = drafts[0];
            }
            else {
                // ---- merge: ask the model to combine the drafts -----------------
                // Trim a COPY of the history for the merge prompt: one big merge
                // prompt must not make the real conversation forget turns.
                std::vector<Turn> hcopy = history;
                SynthFit sf = fit_synthesis (kind, system, hcopy, line, drafts,
                                             budget_for (merge_tokens), count);
                if (sf.count_error) {
                    std::cerr << "[tokenizer error]\n";
                    continue;
                }
                if (!sf.ok) {
                    std::cout << "[drafts too long to merge in this context; using draft 1]\n";
                    std::cout << "Assistant> " << drafts[0] << "\n";
                    answer = drafts[0];
                }
                else {
                    if (sf.trimmed_turns > 0 || sf.shrink_rounds > 0)
                        std::cout << "[merge prompt tight: dropped " << sf.trimmed_turns
                                  << " older turn(s) from it, shortened drafts " << sf.shrink_rounds << "x]\n";
                    std::cout << "\nAssistant (merged)> " << std::flush;
                    StreamFilter mf (stops, print_sink);
                    g_chat_interrupt = 0;
                    st = chat_generate_stream (h, sf.prompt, merge_tokens, mf);
                    std::cout << "\n";
                    if (st != NF_OK) {
                        std::cerr << "[merge error: " << nf_status_str (st) << "]\n";
                        continue;
                    }
                    if (g_chat_interrupt) {
                        std::cout << "[interrupted]\n";
                        g_chat_interrupt = 0;
                    }
                    answer = mf.text ();
                }
            }
        }

        if (answer.empty ()) std::cout << "[empty reply]\n";
        history.push_back ({line, answer});
    }

    std::cout << "\nBye.\n";
    nf_free_model (h);
    return 0;
}

// ---------------------------------------------------------------------------
// Command: info
// ---------------------------------------------------------------------------
static int cmd_info (Args const& a) {
    if (a.model_path.empty ()) {
        std::cerr << "No --model specified\n";
        return 1;
    }

    NfModel h = nf_create_model ();
    if (!h) {
        std::cerr << "Failed to allocate model\n";
        return 1;
    }
    if (!apply_backend (a.backend)) {
        nf_free_model (h);
        return 1;
    }

    NfStatus st = nf_load_weights (h, a.model_path.c_str (), nullptr);
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        return 1;
    }

    // Apply --kv-cache so the printed estimate reflects the dtype the user
    // is actually asking about, not just whatever nf_load_weights defaulted to.
    {
        NfKVCacheType kvt;
        if (!parse_kv_cache_type (a.kv_cache, kvt)) {
            nf_free_model (h);
            return 1;
        }
        nf_set_kv_cache_type (h, kvt); // best-effort; falls back silently on error
    }

    NfModelParams p{};
    nf_get_params (h, &p);

    std::cout << "=== NanoForge Model Info ===\n";
    std::cout << nf_model_summary (h) << "\n\n";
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
    std::cout << "  KV cache size    : " << (nf_kv_cache_bytes (h) / 1024 / 1024)
              << " MB  (at max context)\n\n";
    std::cout << "Sampling defaults:\n";
    std::cout << "  Temperature      : " << p.temperature << "\n";
    std::cout << "  Top-p            : " << p.top_p << "\n";
    std::cout << "  Top-k            : " << p.top_k << "\n";
    std::cout << "  Max new tokens   : " << p.max_new_tokens << "\n";
    std::cout << "\nBackend: " << nf_backend_info () << "\n";
    std::cout << "SIMD kernel: " << nf_simd_kernel_info () << "\n";
    std::cout << "\nPer-op dispatch:\n  " << nf_backend_capabilities () << "\n";

    nf_free_model (h);
    return 0;
}

// ---------------------------------------------------------------------------
// Command: agent
// ---------------------------------------------------------------------------
// Runs the coding-agent loop: load model -> resolve+create a sandbox
// (HyperV on Windows, Podman on Linux, chosen by AgentConfig -- see
// include/agent/agent_config.hpp for how "auto" resolves) -> generate,
// parse tool calls out of the model's own output, execute them in the
// sandbox, feed results back, repeat until the model calls "finish" or
// max_agent_turns is hit.
static int cmd_agent (Args const& a) {
    if (a.model_path.empty ()) {
        std::cerr << "No --model specified\n";
        return 1;
    }
    if (a.task.empty ()) {
        std::cerr << "No --task specified (what should the agent do?)\n";
        return 1;
    }

    // ---- Load agent config --------------------------------------------
    nf::agent::AgentConfig cfg;
    try {
        if (!a.agent_config_path.empty ()) {
            cfg = nf::agent::AgentConfig::load_from_file (a.agent_config_path);
            std::cout << "Loaded agent config from " << a.agent_config_path << "\n";
        }
        else {
            std::cout << "No --agent-config given; using built-in defaults "
                         "(sandbox_backend=auto, workspace=./nf_agent_workspace)\n";
        }
        if (!a.sandbox_backend_override.empty ()) {
            if (a.sandbox_backend_override == "auto")
                cfg.sandbox_backend = nf::agent::SandboxBackendKind::Auto;
            else if (a.sandbox_backend_override == "hyperv")
                cfg.sandbox_backend = nf::agent::SandboxBackendKind::HyperV;
            else if (a.sandbox_backend_override == "podman")
                cfg.sandbox_backend = nf::agent::SandboxBackendKind::Podman;
            else if (a.sandbox_backend_override == "none")
                cfg.sandbox_backend = nf::agent::SandboxBackendKind::None;
            else {
                std::cerr << "Unknown --sandbox '" << a.sandbox_backend_override
                          << "' (expected auto|hyperv|podman|none)\n";
                return 1;
            }
        }
    }
    catch (std::exception const& e) {
        std::cerr << "Agent config error: " << e.what () << "\n";
        return 1;
    }

    std::cout << "Sandbox capabilities: " << nf::agent::agent_sandbox_capabilities () << "\n";
    std::cout << "Sandbox backend requested: " << nf::agent::to_string (cfg.sandbox_backend) << "\n";

    // ---- Create sandbox (before loading the model -- fail fast if the
    // chosen backend isn't available on this host/build, rather than
    // paying model-load time first) --------------------------------------
    std::unique_ptr<nf::agent::ISandbox> sandbox;
    try {
        sandbox = nf::agent::make_sandbox (cfg);
    }
    catch (std::exception const& e) {
        std::cerr << "Sandbox resolution failed: " << e.what () << "\n";
        return 1;
    }
    if (!sandbox) {
        std::cerr << "sandbox_backend=\"none\" -- agent loop requires a sandbox to execute "
                     "tool calls. Set sandbox_backend to \"hyperv\" or \"podman\" in the "
                     "agent config, or pass --sandbox.\n";
        return 1;
    }

    if (!sandbox->create (cfg.workspace_dir, cfg.limits)) {
        std::cerr << "Failed to create " << sandbox->backend_name ()
                  << " sandbox: " << sandbox->last_error () << "\n";
        return 1;
    }
    std::cout << "Sandbox active: " << sandbox->backend_name ()
              << " (workspace: " << cfg.workspace_dir << ")\n";

    // ---- Load model ------------------------------------------------------
    std::cout << "Loading model from " << a.model_path << " ...\n";
    NfModel h = nf_create_model ();
    if (!h) {
        std::cerr << "Failed to allocate model\n";
        sandbox->destroy ();
        return 1;
    }
    if (!apply_backend (a.backend)) {
        nf_free_model (h);
        sandbox->destroy ();
        return 1;
    }

    NfStatus st = nf_load_weights (h, a.model_path.c_str (),
                                   a.tok_path.empty () ? nullptr : a.tok_path.c_str ());
    if (st != NF_OK) {
        std::cerr << "Load failed: " << nf_status_str (st) << "\n";
        nf_free_model (h);
        sandbox->destroy ();
        return 1;
    }
    std::cout << nf_model_summary (h) << "\n";

    // ---- Run the agent loop ------------------------------------------
    std::cout << "\n--- Agent task ---\n"
              << a.task << "\n--- Session ---\n";

    auto trace = [] (std::string const& line) { std::cout << line << "\n"; };
    auto t0 = std::chrono::steady_clock::now ();
    nf::agent::AgentSessionResult result =
        nf::agent::run_agent_session (h, *sandbox, cfg, a.task, trace);
    auto t1 = std::chrono::steady_clock::now ();
    double elapsed = std::chrono::duration<double> (t1 - t0).count ();

    std::cout << "\n--- Result ---\n";
    if (result.completed) {
        std::cout << "Finished after " << result.turns.size () << " turn(s): "
                  << result.final_summary << "\n";
    }
    else if (result.hit_turn_limit) {
        std::cout << "Stopped: hit max_agent_turns (" << cfg.max_agent_turns
                  << ") without the model calling finish.\n";
    }
    std::cout << "[" << std::fixed << elapsed << "s elapsed]\n";

    // Workspace is left on disk for inspection even on failure/turn-limit;
    // only the sandbox process/container/VM itself is torn down here.
    sandbox->destroy ();
    nf_free_model (h);
    return result.completed ? 0 : 1;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main (int argc, char** argv) {
    if (argc < 2) {
        print_usage ();
        return 0;
    }
    Args a = parse_args (argc, argv);

    try {
        if (a.command == "init") return cmd_init (a);
        if (a.command == "run") return cmd_run (a);
        if (a.command == "batch") return cmd_batch (a);
        if (a.command == "chat") return cmd_chat (a);
        if (a.command == "info") return cmd_info (a);
        if (a.command == "agent") return cmd_agent (a);
    }
    catch (std::exception const& e) {
        std::cerr << "Error: " << e.what () << "\n";
        return 1;
    }

    std::cerr << "Unknown command '" << a.command << "'\n\n";
    print_usage ();
    return 1;
}
