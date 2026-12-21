// =============================================================================
// NanoForge — API Implementation  (nanoforge_api.cpp)
// Bridges the pure-C interface in nanoforge.h to the C++ model internals.
// NF_BUILD_DLL is set by CMake via target_compile_definitions — do not redefine.
// =============================================================================
#ifndef NF_BUILD_DLL
#  define NF_BUILD_DLL
#endif
#include "nanoforge.h"
#include "transformer.hpp"
#include "tokenizer.hpp"
#include "generation_config.hpp"
#include "kv_cache.hpp"
#include "batch.hpp"
#include "draft_model.hpp"
#include "hf_loader.hpp"
#include <filesystem>
#include "backend.hpp"
#include "simd_gemm.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Forward declaration of helper (defined at bottom of this file)
// ---------------------------------------------------------------------------
static nf::ModelConfig infer_config_from_weights (nf::WeightMap const& wm);
static nf::ModelConfig config_from_json_text (std::string const& json, nf::WeightMap const& wm);
static nf::ModelConfig load_config_json (std::string const& path,
                                         nf::WeightMap const& wm);

// Cap max_seq_len so KV cache fits in available RAM.
// Leaves at least 1 GB headroom beyond the model weights.
static int cap_ctx_to_ram (int desired_ctx, nf::ModelConfig const& cfg) {
    int d_head = (cfg.n_heads > 0) ? (cfg.d_model / cfg.n_heads) : 64;
    // KV cache per token (all layers, K+V, both heads), at whichever dtype
    // cfg.kv_cache_dtype selects — F16/Q8_0 shrink this and so let more
    // context fit in the same RAM budget than the old fixed-F32 assumption did.
    auto kv_dtype = static_cast<nf::KVCacheDType> (cfg.kv_cache_dtype);
    double bytes_per_elem = nf::kv_cache_bytes_per_element (kv_dtype);
    int64_t bytes_per_token = (int64_t) (cfg.n_layers * 2.0 *
                                         cfg.n_kv_heads * d_head * bytes_per_elem);
    // Q8_0 also carries a small per-token scale (2 floats/token/layer,
    // K+V) — fold it in so the estimate isn't optimistic.
    if (kv_dtype == nf::KVCacheDType::Q8_0)
        bytes_per_token += (int64_t) cfg.n_layers * 2 * sizeof (float);
    if (bytes_per_token <= 0) return desired_ctx;

    int64_t avail = nf::available_ram_bytes ();
    // Reserve 1.5 GB for OS + app + activations, rest available for KV cache
    int64_t headroom = (int64_t) 1536 * 1024 * 1024;
    int64_t kv_budget = avail - headroom;
    if (kv_budget <= 0) kv_budget = (int64_t) 512 * 1024 * 1024; // floor 512 MB

    int max_ctx = (int) (kv_budget / bytes_per_token);
    // Round down to nearest 256
    max_ctx = (max_ctx / 256) * 256;
    if (max_ctx < 256) max_ctx = 256;

    if (max_ctx < desired_ctx) {
        fprintf (stderr,
                 "[NanoForge] Context capped %d -> %d tokens "
                 "(KV cache would need %.1f GB, only %.1f GB available)\n",
                 desired_ctx, max_ctx,
                 (bytes_per_token * desired_ctx) / 1e9,
                 avail / 1e9);
        return max_ctx;
    }
    return desired_ctx;
}

// ---------------------------------------------------------------------------
// Internal per-model context
// ---------------------------------------------------------------------------
struct NfModel_t {
    std::unique_ptr<nf::TransformerModel> model;
    std::unique_ptr<nf::Tokenizer> tokenizer;
    std::string summary_cache;
    std::mutex mtx;
    // Set via nf_set_stop_strings(); consumed by nf_generate_text/_ids.
    // Persists across generate calls until changed/cleared, matching the
    // header doc — unaffected by nf_reset_context() since that only
    // touches the KV cache, not generation config.
    std::vector<std::string> stop_strings;
    // Speculative-decoding stats of the last nf_generate_text/_ids call.
    NfSpecStats last_spec{};
    // Draft-model speculation (nf_set_draft_model). Raw, non-owning, mutual
    // back-pointers so nf_free_model() on either side can detach the pair.
    NfModel_t* draft{nullptr};    // the model drafting for us
    NfModel_t* draft_of{nullptr}; // the model we are drafting for

    bool ready () const { return model != nullptr; }
};

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------
static NfModelParams config_to_params (nf::ModelConfig const& c) {
    NfModelParams p{};
    p.vocab_size = c.vocab_size;
    p.d_model = c.d_model;
    p.d_ff = c.d_ff;
    p.n_heads = c.n_heads;
    p.n_kv_heads = c.n_kv_heads;
    p.n_layers = c.n_layers;
    p.max_seq_len = c.max_seq_len;
    p.bos_token_id = c.bos_token_id;
    p.eos_token_id = c.eos_token_id;
    p.pad_token_id = c.pad_token_id;
    p.temperature = c.temperature;
    p.top_p = c.top_p;
    p.top_k = c.top_k;
    p.max_new_tokens = c.max_new_tokens;
    p.use_sampling = c.do_sample ? 1 : 0;
    p.kv_cache_dtype = c.kv_cache_dtype;
    p.repetition_penalty = c.repetition_penalty;
    p.frequency_penalty = c.frequency_penalty;
    p.presence_penalty = c.presence_penalty;
    p.no_repeat_ngram_size = c.no_repeat_ngram_size;
    p.spec_draft_tokens = c.spec_draft_tokens;
    p.spec_ngram_max = c.spec_ngram_max;
    p.spec_ngram_min = c.spec_ngram_min;
    return p;
}

static nf::ModelConfig params_to_config (NfModelParams const& p) {
    nf::ModelConfig c;
    c.vocab_size = p.vocab_size;
    c.d_model = p.d_model;
    c.d_ff = p.d_ff;
    c.n_heads = p.n_heads;
    c.n_kv_heads = p.n_kv_heads;
    c.n_layers = p.n_layers;
    c.max_seq_len = p.max_seq_len;
    c.bos_token_id = p.bos_token_id;
    c.eos_token_id = p.eos_token_id;
    c.pad_token_id = p.pad_token_id;
    c.temperature = p.temperature;
    c.top_p = p.top_p;
    c.top_k = p.top_k;
    c.max_new_tokens = p.max_new_tokens;
    c.do_sample = p.use_sampling != 0;
    c.kv_cache_dtype = p.kv_cache_dtype;
    c.repetition_penalty = p.repetition_penalty;
    c.frequency_penalty = p.frequency_penalty;
    c.presence_penalty = p.presence_penalty;
    c.no_repeat_ngram_size = p.no_repeat_ngram_size;
    c.spec_draft_tokens = p.spec_draft_tokens;
    c.spec_ngram_max = p.spec_ngram_max > 0 ? p.spec_ngram_max : 3; // 0 (zero-init) -> default
    c.spec_ngram_min = p.spec_ngram_min > 0 ? p.spec_ngram_min : 2;
    return c;
}

// Error-wrapping macros
#define NF_GUARD(h)                            \
      do {                                     \
          if (!(h)) return NF_ERR_INVALID_ARG; \
      } while (0)
#define NF_READY(h)                                   \
      do {                                            \
          if (!(h)->ready ()) return NF_ERR_NOT_INIT; \
      } while (0)

#define NF_TRY try {
#define NF_CATCH                                                     \
      }                                                              \
      catch (std::bad_alloc const&) {                                \
          return NF_ERR_OUT_OF_MEMORY;                               \
      }                                                              \
      catch (std::ios_base::failure const& e) {                      \
          fprintf (stderr, "[NanoForge] IO error: %s\n", e.what ()); \
          return NF_ERR_IO;                                          \
      }                                                              \
      catch (std::exception const& e) {                              \
          fprintf (stderr, "[NanoForge] Error: %s\n", e.what ());    \
          return NF_ERR_UNKNOWN;                                     \
      }                                                              \
      catch (...) {                                                  \
          fprintf (stderr, "[NanoForge] Unknown exception\n");       \
          return NF_ERR_UNKNOWN;                                     \
      }

// ---------------------------------------------------------------------------
// C API implementations
// ---------------------------------------------------------------------------
extern "C" {

// ---- Lifecycle ------------------------------------------------------------

NF_API NfModel nf_create_model (void) {
    try {
        return new NfModel_t ();
    }
    catch (...) {
        return nullptr;
    }
}

static void install_drafter (NfModel_t* h); // defined with the draft-model API below

NF_API NfStatus nf_init_random (NfModel h, NfModelParams const* params) {
    NF_GUARD (h);
    NF_GUARD (params);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    nf::ModelConfig cfg = params_to_config (*params);
    cfg.max_seq_len = cap_ctx_to_ram (cfg.max_seq_len, cfg);
    cfg.check ();

    h->model = std::make_unique<nf::TransformerModel> ();
    h->model->init (cfg);
    h->model->wm = nf::WeightMap::random_init (cfg);
    h->model->bind_weights ();
    h->summary_cache = cfg.summary ();
    install_drafter (h); // the model object was replaced: keep an attached draft model working
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_load_weights (NfModel h,
                                 const char* weights_path,
                                 const char* tokenizer_path) {
    NF_GUARD (h);
    NF_GUARD (weights_path);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);

    nf::WeightMap wm;
    // Native Hugging Face safetensors (a model directory or a .safetensors file):
    // no .nfw conversion; the NanoForge config is derived from the HF config.json.
    const bool native_hf = nf::hf::is_hf_path (weights_path);
    std::string hf_cfg_json;
    if (native_hf) {
        nf::hf::HfModel hm = nf::hf::load_hf (weights_path);
        wm = std::move (hm.wm);
        hf_cfg_json = std::move (hm.nf_json);
        fprintf (stderr, "[NanoForge] Loaded Hugging Face %s checkpoint natively (no .nfw conversion)\n", hm.arch.c_str ());
    }
    else {
        if (std::filesystem::is_directory (weights_path))
            throw std::runtime_error (std::string (weights_path) + " is a directory with no .safetensors files "
                                                                   "(expected a .nfw file, a .safetensors file, or a Hugging Face model directory)");
        wm.load (weights_path);
    }

    // Try loading config.json from same directory as the .nfw file
    // This is the recommended path — avoids fragile shape inference.
    nf::ModelConfig cfg;
    bool cfg_loaded = false;
    if (native_hf) {
        cfg = config_from_json_text (hf_cfg_json, wm);
        cfg_loaded = true;
    }
    else {
        std::string cfg_path = weights_path;
        // Replace filename with config.json
        size_t slash = cfg_path.find_last_of ("/\\");
        if (slash != std::string::npos)
            cfg_path = cfg_path.substr (0, slash + 1) + "config.json";
        else
            cfg_path = "config.json";

        std::ifstream cf (cfg_path);
        if (cf.good ()) {
            cfg = load_config_json (cfg_path, wm);
            cfg_loaded = true;
            fprintf (stderr, "[NanoForge] Loaded config from %s\n", cfg_path.c_str ());
        }
    }
    if (!cfg_loaded) {
        fprintf (stderr, "[NanoForge] config.json not found, inferring from weights\n");
        cfg = infer_config_from_weights (wm);
    }
    // Cap context window to what fits in RAM before allocating KV caches
    cfg.max_seq_len = cap_ctx_to_ram (cfg.max_seq_len, cfg);
    cfg.check ();

    h->model = std::make_unique<nf::TransformerModel> ();
    h->model->init (cfg);
    h->model->wm = std::move (wm);
    h->model->bind_weights ();
    h->summary_cache = cfg.summary ();
    install_drafter (h); // the model object was replaced: keep an attached draft model working

    if (tokenizer_path && tokenizer_path[0] != '\0') {
        h->tokenizer = std::make_unique<nf::Tokenizer> ();
        h->tokenizer->load (tokenizer_path);
    }
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_save_weights (NfModel h, const char* weights_path) {
    NF_GUARD (h);
    NF_GUARD (weights_path);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    h->model->wm.save (weights_path);
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_get_params (NfModel h, NfModelParams* out) {
    NF_GUARD (h);
    NF_GUARD (out);
    NF_READY (h);
    *out = config_to_params (h->model->cfg);
    return NF_OK;
}

NF_API NfStatus nf_set_generation_params (NfModel h, NfModelParams const* p) {
    NF_GUARD (h);
    NF_GUARD (p);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    auto& c = h->model->cfg;
    // Only touch generation/sampling fields — see header doc for why
    // architecture and kv_cache_dtype are deliberately excluded here.
    c.temperature = p->temperature;
    c.top_p = p->top_p;
    c.top_k = p->top_k;
    c.max_new_tokens = p->max_new_tokens;
    c.do_sample = p->use_sampling != 0;
    c.repetition_penalty = p->repetition_penalty;
    c.frequency_penalty = p->frequency_penalty;
    c.presence_penalty = p->presence_penalty;
    c.no_repeat_ngram_size = p->no_repeat_ngram_size;
    c.spec_draft_tokens = p->spec_draft_tokens;
    c.spec_ngram_max = p->spec_ngram_max > 0 ? p->spec_ngram_max : 3;
    c.spec_ngram_min = p->spec_ngram_min > 0 ? p->spec_ngram_min : 2;
    return NF_OK;
    NF_CATCH
}

// Override the context window at runtime (must be called before first inference).
// Useful when you know you only need a short context and want to save RAM.
NF_API NfStatus nf_set_ctx (NfModel h, int32_t ctx_len) {
    NF_GUARD (h);
    NF_READY (h);
    if (ctx_len <= 0) return NF_ERR_INVALID_ARG;
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    // Allow explicit user override — they take responsibility for RAM
    h->model->cfg.max_seq_len = ctx_len;
    h->model->reset_kv_cache ();
    h->summary_cache = h->model->cfg.summary ();
    return NF_OK;
    NF_CATCH
}

// Change KV cache storage dtype at runtime (reallocates all layers' caches,
// discarding any in-progress conversation — same caveat as nf_set_ctx).
NF_API NfStatus nf_set_kv_cache_type (NfModel h, NfKVCacheType dtype) {
    NF_GUARD (h);
    NF_READY (h);
    if (dtype != NF_KV_F32 && dtype != NF_KV_F16 && dtype != NF_KV_Q8_0)
        return NF_ERR_INVALID_ARG;
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    h->model->cfg.kv_cache_dtype = (int32_t) dtype;
    h->model->reset_kv_cache ();
    h->summary_cache = h->model->cfg.summary ();
    return NF_OK;
    NF_CATCH
}

NF_API int64_t nf_kv_cache_bytes (NfModel h) {
    if (!h || !h->ready ()) return -1;
    std::lock_guard<std::mutex> lk (h->mtx);
    return h->model->kv_cache_bytes ();
}

// ---- Draft model -----------------------------------------------------------

static bool draft_compatible (NfModel_t* target, NfModel_t* draft) {
    if (!target->model || !draft->model) return false;
    const int V = target->model->cfg.vocab_size;
    if (V != draft->model->cfg.vocab_size) return false;
    if (target->tokenizer && draft->tokenizer) {
        if (target->tokenizer->vocab_size () != draft->tokenizer->vocab_size ()) return false;
        const int step = std::max (1, V / 512);
        for (int id = 0; id < V; id += step)
            if (target->tokenizer->decode_token (id) != draft->tokenizer->decode_token (id)) return false;
    }
    return true;
}

// (Re)install the drafter closure on h->model. The closure holds the draft
// HANDLE, not its model, so reloading the draft's weights stays safe.
static void install_drafter (NfModel_t* h) {
    if (!h->model) return;
    if (!h->draft) {
        h->model->set_drafter (nullptr);
        return;
    }
    NfModel_t* d = h->draft;
    if (!draft_compatible (h, d)) { // e.g. the main model was reloaded with another vocabulary
        d->draft_of = nullptr;
        h->draft = nullptr;
        h->model->set_drafter (nullptr);
        return;
    }
    h->model->set_drafter ([d] (std::vector<int> const& toks, int k, std::vector<int>& out) {
        out.clear ();
        if (d->model) nf::DraftModelDrafter (d->model.get ()) (toks, k, out);
    });
}

static void detach_draft (NfModel_t* h) {
    if (h->draft) h->draft->draft_of = nullptr;
    h->draft = nullptr;
    install_drafter (h);
}

// Speculation length for h: the configured value, or 5 when a draft model is
// attached and none was configured (attaching a draft model turns it on).
static int effective_spec_tokens (NfModel_t* h) {
    const int k = h->model->cfg.spec_draft_tokens;
    return k > 0 ? k : (h->draft ? 5 : 0);
}

NF_API NfStatus nf_set_draft_model (NfModel h, NfModel d) {
    NF_GUARD (h);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    if (!d) {
        detach_draft (h);
        return NF_OK;
    }
    if (d == h) return NF_ERR_INVALID_ARG; // use a second handle loaded from the same file
    NF_READY (d);
    if (d->draft_of && d->draft_of != h) return NF_ERR_INVALID_ARG; // one KV cache, one target
    if (d->draft) return NF_ERR_INVALID_ARG;                        // no draft chains
    if (h->draft_of) return NF_ERR_INVALID_ARG;                     // h is itself someone's draft
    if (!draft_compatible (h, d)) return NF_ERR_INVALID_ARG;
    detach_draft (h);
    h->draft = d;
    d->draft_of = h;
    install_drafter (h);
    return NF_OK;
    NF_CATCH
}

NF_API int32_t nf_has_draft_model (NfModel h) {
    return (h && h->draft) ? 1 : 0;
}

NF_API void nf_free_model (NfModel h) {
    if (h) {
        if (h->draft_of) { // we are somebody's draft: detach them first
            NfModel_t* t = h->draft_of;
            t->draft = nullptr;
            h->draft_of = nullptr;
            install_drafter (t);
        }
        if (h->draft) detach_draft (h);
    }
    delete h;
}

// ---- Tokenizer ------------------------------------------------------------

NF_API NfStatus nf_encode (NfModel h,
                           const char* text,
                           int32_t* out_ids,
                           int32_t* in_out_len,
                           int32_t add_bos) {
    NF_GUARD (h);
    NF_GUARD (text);
    NF_GUARD (out_ids);
    NF_GUARD (in_out_len);
    NF_READY (h);
    if (!h->tokenizer) return NF_ERR_NOT_INIT;
    NF_TRY
    auto ids = h->tokenizer->encode (std::string (text), add_bos != 0);
    int32_t cap = *in_out_len;
    int32_t n = std::min ((int32_t) ids.size (), cap);
    for (int32_t i = 0; i < n; ++i) out_ids[i] = (int32_t) ids[i];
    *in_out_len = n;
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_decode (NfModel h,
                           const int32_t* ids,
                           int32_t n_ids,
                           char* out_text,
                           int32_t buf_len) {
    NF_GUARD (h);
    NF_GUARD (ids);
    NF_GUARD (out_text);
    NF_READY (h);
    if (!h->tokenizer) return NF_ERR_NOT_INIT;
    NF_TRY
    std::vector<int> iv (ids, ids + n_ids);
    std::string text = h->tokenizer->decode (iv);
    std::strncpy (out_text, text.c_str (), (size_t) buf_len - 1);
    out_text[buf_len - 1] = '\0';
    return NF_OK;
    NF_CATCH
}

// ---- Inference ------------------------------------------------------------

NF_API NfStatus nf_generate_text (NfModel h,
                                  const char* prompt,
                                  char* out_text,
                                  int32_t buf_len,
                                  int32_t max_tokens,
                                  NfTokenCallback callback,
                                  void* user_data) {
    NF_GUARD (h);
    NF_GUARD (prompt);
    NF_GUARD (out_text);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);

    // Encode prompt
    std::vector<int> prompt_ids;
    if (h->tokenizer) {
        prompt_ids = h->tokenizer->encode (std::string (prompt), true);
    }
    else {
        // Fallback: raw bytes, offset by special-token count (4)
        for (unsigned char c : std::string (prompt))
            prompt_ids.push_back (
                std::min ((int) c + 4, h->model->cfg.vocab_size - 1));
    }

    // Build GenerationConfig
    nf::GenerationConfig gc;
    gc.max_new_tokens = max_tokens > 0 ? max_tokens : h->model->cfg.max_new_tokens;
    gc.temperature = h->model->cfg.temperature;
    gc.top_p = h->model->cfg.top_p;
    gc.top_k = h->model->cfg.top_k;
    gc.do_sample = h->model->cfg.do_sample;
    gc.repetition_penalty = h->model->cfg.repetition_penalty;
    gc.frequency_penalty = h->model->cfg.frequency_penalty;
    gc.presence_penalty = h->model->cfg.presence_penalty;
    gc.no_repeat_ngram_size = h->model->cfg.no_repeat_ngram_size;
    gc.spec_draft_tokens = effective_spec_tokens (h);
    gc.spec_ngram_max = h->model->cfg.spec_ngram_max;
    gc.spec_ngram_min = h->model->cfg.spec_ngram_min;
    gc.stop_strings = h->stop_strings;

    if (callback) {
        gc.on_token = [&] (int token_id) -> bool {
            std::string tok_str = h->tokenizer
                                      ? h->tokenizer->decode_token (token_id)
                                      : "";
            return callback (user_data, (int32_t) token_id, tok_str.c_str ()) != 0;
        };
    }

    auto result = h->model->generate (prompt_ids, gc, h->tokenizer.get ());
    h->last_spec = NfSpecStats{(int32_t) result.spec_passes, (int32_t) result.spec_proposed,
                               (int32_t) result.spec_accepted, (int32_t) result.tokens_generated};

    // Write output (full text or decoded ids)
    std::string out_str = result.text.empty () && h->tokenizer
                              ? h->tokenizer->decode (result.token_ids)
                              : result.text;

    std::strncpy (out_text, out_str.c_str (), (size_t) buf_len - 1);
    out_text[buf_len - 1] = '\0';
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_generate_ids (NfModel h,
                                 const int32_t* prompt_ids,
                                 int32_t n_prompt,
                                 int32_t* out_ids,
                                 int32_t* in_out_len,
                                 int32_t max_tokens,
                                 NfTokenCallback callback,
                                 void* user_data) {
    NF_GUARD (h);
    NF_GUARD (out_ids);
    NF_GUARD (in_out_len);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);

    std::vector<int> pids;
    if (prompt_ids && n_prompt > 0)
        pids.assign (prompt_ids, prompt_ids + n_prompt);

    nf::GenerationConfig gc;
    gc.max_new_tokens = max_tokens > 0 ? max_tokens : h->model->cfg.max_new_tokens;
    gc.temperature = h->model->cfg.temperature;
    gc.top_p = h->model->cfg.top_p;
    gc.top_k = h->model->cfg.top_k;
    gc.do_sample = h->model->cfg.do_sample;
    gc.repetition_penalty = h->model->cfg.repetition_penalty;
    gc.frequency_penalty = h->model->cfg.frequency_penalty;
    gc.presence_penalty = h->model->cfg.presence_penalty;
    gc.no_repeat_ngram_size = h->model->cfg.no_repeat_ngram_size;
    gc.spec_draft_tokens = effective_spec_tokens (h);
    gc.spec_ngram_max = h->model->cfg.spec_ngram_max;
    gc.spec_ngram_min = h->model->cfg.spec_ngram_min;
    gc.stop_strings = h->stop_strings;

    if (callback) {
        gc.on_token = [&] (int id) -> bool {
            std::string tok = h->tokenizer
                                  ? h->tokenizer->decode_token (id)
                                  : "";
            return callback (user_data, (int32_t) id, tok.c_str ()) != 0;
        };
    }

    auto result = h->model->generate (pids, gc, h->tokenizer.get ());
    h->last_spec = NfSpecStats{(int32_t) result.spec_passes, (int32_t) result.spec_proposed,
                               (int32_t) result.spec_accepted, (int32_t) result.tokens_generated};

    int32_t cap = *in_out_len;
    int32_t n = std::min ((int32_t) result.token_ids.size (), cap);
    for (int32_t i = 0; i < n; ++i) out_ids[i] = (int32_t) result.token_ids[i];
    *in_out_len = n;
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_generate_batch (NfModel h,
                                   NfBatchItem* items,
                                   int32_t n_items,
                                   int32_t max_batch_size,
                                   int32_t prefill_chunk,
                                   NfBatchTokenCallback callback,
                                   void* user_data) {
    NF_GUARD (h);
    NF_READY (h);
    if (n_items < 0 || (n_items > 0 && !items)) return NF_ERR_INVALID_ARG;
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    auto& model = *h->model;

    // ---- Build requests -----------------------------------------------
    // Items that fail validation get a per-item status and are simply not
    // submitted; `idx_of[k]` maps submitted request k -> items[] index.
    std::vector<nf::BatchRequest> reqs;
    std::vector<int32_t> idx_of;
    reqs.reserve ((size_t) n_items);
    idx_of.reserve ((size_t) n_items);

    for (int32_t i = 0; i < n_items; ++i) {
        NfBatchItem& it = items[i];
        it.out_len = 0;
        it.n_total = 0;
        it.n_generated = 0;
        it.hit_eos = 0;
        it.status = NF_OK;
        if (it.out_text && it.out_text_cap > 0) it.out_text[0] = '\0';

        std::vector<int> ids;
        if (it.prompt_ids) {
            if (it.n_prompt < 0) {
                it.status = NF_ERR_INVALID_ARG;
                continue;
            }
            ids.assign (it.prompt_ids, it.prompt_ids + it.n_prompt);
        }
        else if (it.prompt) {
            if (h->tokenizer) {
                ids = h->tokenizer->encode (std::string (it.prompt), true);
            }
            else {
                // Same no-tokenizer fallback as nf_generate_text:
                // raw bytes, offset by the special-token count (4).
                for (unsigned char c : std::string (it.prompt))
                    ids.push_back (std::min ((int) c + 4, model.cfg.vocab_size - 1));
            }
        }
        else {
            it.status = NF_ERR_INVALID_ARG; // neither prompt nor prompt_ids
            continue;
        }
        if ((int) ids.size () > model.cfg.max_seq_len) {
            it.status = NF_ERR_CTX_FULL;
            continue;
        }

        nf::BatchRequest rq;
        rq.prompt_ids = std::move (ids);
        nf::GenerationConfig& gc = rq.gc;
        gc.max_new_tokens = it.max_tokens > 0 ? it.max_tokens : model.cfg.max_new_tokens;
        gc.temperature = model.cfg.temperature;
        gc.top_p = model.cfg.top_p;
        gc.top_k = model.cfg.top_k;
        gc.do_sample = model.cfg.do_sample;
        gc.repetition_penalty = model.cfg.repetition_penalty;
        gc.frequency_penalty = model.cfg.frequency_penalty;
        gc.presence_penalty = model.cfg.presence_penalty;
        gc.no_repeat_ngram_size = model.cfg.no_repeat_ngram_size;
        gc.stop_strings = h->stop_strings;
        if (callback) {
            gc.on_token = [h, callback, user_data, i] (int token_id) -> bool {
                std::string s = h->tokenizer ? h->tokenizer->decode_token (token_id) : "";
                return callback (user_data, i, (int32_t) token_id, s.c_str ()) != 0;
            };
        }
        reqs.push_back (std::move (rq));
        idx_of.push_back (i);
    }

    // ---- Run -------------------------------------------------------------
    nf::BatchOptions opt;
    opt.max_batch_size = max_batch_size > 0 ? max_batch_size : opt.max_batch_size;
    if (prefill_chunk > 0)
        opt.prefill_chunk = prefill_chunk;
    else if (prefill_chunk < 0)
        opt.prefill_chunk = 0; // unlimited

    auto results = model.generate_batch (reqs, h->tokenizer.get (), opt);

    // ---- Copy results out -------------------------------------------------
    for (size_t k = 0; k < results.size (); ++k) {
        NfBatchItem& it = items[idx_of[k]];
        auto const& r = results[k];
        if (!r.ok ()) {
            it.status = NF_ERR_INVALID_ARG;
            continue;
        }

        it.n_total = (int32_t) r.token_ids.size ();
        it.n_generated = (int32_t) r.tokens_generated;
        it.hit_eos = r.hit_eos ? 1 : 0;

        if (it.out_ids && it.out_ids_cap > 0) {
            int32_t n = std::min (it.n_total, it.out_ids_cap);
            for (int32_t t = 0; t < n; ++t) it.out_ids[t] = (int32_t) r.token_ids[t];
            it.out_len = n;
        }
        if (it.out_text && it.out_text_cap > 0) {
            std::string out_str = r.text.empty () && h->tokenizer
                                      ? h->tokenizer->decode (r.token_ids)
                                      : r.text;
            std::strncpy (it.out_text, out_str.c_str (), (size_t) it.out_text_cap - 1);
            it.out_text[it.out_text_cap - 1] = '\0';
        }
    }
    return NF_OK;
    NF_CATCH
}

NF_API NfStatus nf_get_logits (NfModel h,
                               const int32_t* context_ids,
                               int32_t n_context,
                               float* out_logits) {
    NF_GUARD (h);
    NF_GUARD (context_ids);
    NF_GUARD (out_logits);
    NF_READY (h);
    if (n_context <= 0) return NF_ERR_INVALID_ARG;
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    std::vector<int> ids (context_ids, context_ids + n_context);
    h->model->reset_kv_cache ();
    nf::Tensor logits = h->model->forward (ids, false);
    std::copy (logits.data_ptr (), logits.data_ptr () + logits.numel (), out_logits);
    return NF_OK;
    NF_CATCH
}

// ---- Context --------------------------------------------------------------

NF_API NfStatus nf_reset_context (NfModel h) {
    NF_GUARD (h);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    h->model->reset_kv_cache ();
    return NF_OK;
    NF_CATCH
}

NF_API int32_t nf_context_length (NfModel h) {
    if (!h || !h->ready ()) return 0;
    return (int32_t) h->model->context_used ();
}

// ---- Backend --------------------------------------------------------------

NF_API NfStatus nf_set_backend (NfBackend backend) {
    NF_TRY
    auto& reg = nf::backend::BackendRegistry::instance ();
    switch (backend) {
        case NF_BACKEND_AUTO: reg.auto_select (); break;
        case NF_BACKEND_CPU: reg.set_cpu (); break;
        case NF_BACKEND_OPENCL: reg.try_opencl (); break;
        case NF_BACKEND_SYCL: reg.try_sycl (); break;
        default: return NF_ERR_INVALID_ARG;
    }
    return NF_OK;
    NF_CATCH
}

NF_API const char* nf_backend_info (void) {
    static std::string s;
    s = nf::backend::active_backend ().device_info ();
    return s.c_str ();
}

NF_API const char* nf_backend_capabilities (void) {
    static std::string s;
    s = nf::backend::active_backend ().capabilities ();
    return s.c_str ();
}

NF_API const char* nf_simd_kernel_info (void) {
    return nf::simd::active_kernel_name ();
}

// ---- Utility --------------------------------------------------------------

NF_API const char* nf_status_str (NfStatus s) {
    switch (s) {
        case NF_OK: return "OK";
        case NF_ERR_INVALID_ARG: return "Invalid argument";
        case NF_ERR_OUT_OF_MEMORY: return "Out of memory";
        case NF_ERR_IO: return "I/O error";
        case NF_ERR_BAD_MAGIC: return "Bad file magic";
        case NF_ERR_NOT_INIT: return "Model not initialised";
        case NF_ERR_CTX_FULL: return "Context window full";
        default: return "Unknown error";
    }
}

NF_API const char* nf_version (void) { return "NanoForge 1.2.2"; }

NF_API const char* nf_model_summary (NfModel h) {
    if (!h || !h->ready ()) return "(no model loaded)";
    return h->summary_cache.c_str ();
}

NF_API NfStatus nf_set_seed (NfModel h, uint32_t seed) {
    NF_GUARD (h);
    NF_READY (h);
    h->model->rng.seed (seed);
    return NF_OK;
}

NF_API NfStatus nf_get_spec_stats (NfModel h, NfSpecStats* out) {
    NF_GUARD (h);
    NF_GUARD (out);
    std::lock_guard<std::mutex> lk (h->mtx);
    *out = h->last_spec;
    return NF_OK;
}

NF_API NfStatus nf_set_stop_strings (NfModel h,
                                     const char* const* stops,
                                     int32_t n_stops) {
    NF_GUARD (h);
    NF_READY (h);
    NF_TRY
    std::lock_guard<std::mutex> lk (h->mtx);
    h->stop_strings.clear ();
    if (stops && n_stops > 0) {
        h->stop_strings.reserve ((size_t) n_stops);
        for (int32_t i = 0; i < n_stops; ++i) {
            if (stops[i]) h->stop_strings.emplace_back (stops[i]);
        }
    }
    return NF_OK;
    NF_CATCH
}

} // extern "C"

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// load_config_json — read the config.json written by the Python converter
// Parses a minimal subset: the fields we care about for inference.
// ---------------------------------------------------------------------------
static nf::ModelConfig load_config_json (std::string const& path,
                                         nf::WeightMap const& wm) {
    std::ifstream f (path);
    std::string json ((std::istreambuf_iterator<char> (f)),
                      std::istreambuf_iterator<char> ());
    return config_from_json_text (json, wm);
}

static nf::ModelConfig config_from_json_text (std::string const& json,
                                              nf::WeightMap const& wm) {

    auto get_int = [&] (std::string const& key, int def) -> int {
        std::string pat = "\"" + key + "\"";
        size_t p = json.find (pat);
        if (p == std::string::npos) return def;
        size_t colon = json.find (':', p + pat.size ());
        if (colon == std::string::npos) return def;
        size_t vs = colon + 1;
        while (vs < json.size () && (json[vs] == ' ' || json[vs] == '\t')) ++vs;
        return std::stoi (json.substr (vs));
    };
    auto get_float = [&] (std::string const& key, float def) -> float {
        std::string pat = "\"" + key + "\"";
        size_t p = json.find (pat);
        if (p == std::string::npos) return def;
        size_t colon = json.find (':', p + pat.size ());
        if (colon == std::string::npos) return def;
        size_t vs = colon + 1;
        while (vs < json.size () && (json[vs] == ' ' || json[vs] == '\t')) ++vs;
        return std::stof (json.substr (vs));
    };
    auto get_bool = [&] (std::string const& key, bool def) -> bool {
        std::string pat = "\"" + key + "\"";
        size_t p = json.find (pat);
        if (p == std::string::npos) return def;
        size_t colon = json.find (':', p + pat.size ());
        if (colon == std::string::npos) return def;
        size_t vs = colon + 1;
        while (vs < json.size () && (json[vs] == ' ' || json[vs] == '\t')) ++vs;
        return json.substr (vs, 4) == "true";
    };
    auto get_str = [&] (std::string const& key, std::string def) -> std::string {
        std::string pat = "\"" + key + "\"";
        size_t p = json.find (pat);
        if (p == std::string::npos) return def;
        size_t colon = json.find (':', p + pat.size ());
        if (colon == std::string::npos) return def;
        size_t q1 = json.find ('"', colon + 1);
        if (q1 == std::string::npos) return def;
        size_t q2 = json.find ('"', q1 + 1);
        if (q2 == std::string::npos) return def;
        return json.substr (q1 + 1, q2 - q1 - 1);
    };

    nf::ModelConfig cfg;
    cfg.vocab_size = get_int ("vocab_size", 32000);
    cfg.d_model = get_int ("d_model", 512);
    cfg.d_ff = get_int ("d_ff", 2048);
    cfg.n_heads = get_int ("n_heads", 8);
    cfg.n_kv_heads = get_int ("n_kv_heads", cfg.n_heads);
    cfg.n_layers = get_int ("n_layers", 6);
    cfg.max_seq_len = get_int ("max_seq_len", 2048);
    cfg.bos_token_id = get_int ("bos_token_id", 1);
    cfg.eos_token_id = get_int ("eos_token_id", 2);
    cfg.pad_token_id = get_int ("pad_token_id", 0);
    cfg.max_new_tokens = get_int ("max_new_tokens", 256);
    cfg.top_k = get_int ("top_k", 50);
    cfg.layer_norm_eps = get_float ("layer_norm_eps", 1e-5f);
    cfg.temperature = get_float ("temperature", 0.8f);
    cfg.top_p = get_float ("top_p", 0.9f);
    cfg.repetition_penalty = get_float ("repetition_penalty", 1.0f);
    cfg.frequency_penalty = get_float ("frequency_penalty", 0.0f);
    cfg.presence_penalty = get_float ("presence_penalty", 0.0f);
    cfg.no_repeat_ngram_size = get_int ("no_repeat_ngram_size", 0);
    cfg.pre_norm = get_bool ("pre_norm", true);
    cfg.use_rms_norm = get_bool ("use_rms_norm", false);
    cfg.tie_embeddings = get_bool ("tie_embeddings", true);
    cfg.do_sample = true;

    std::string act = get_str ("activation", "gelu");
    if (act == "silu")
        cfg.activation = nf::Activation::SILU;
    else if (act == "relu")
        cfg.activation = nf::Activation::RELU;
    else
        cfg.activation = nf::Activation::GELU;

    std::string pos = get_str ("pos_embedding", "sinusoidal");
    if (pos == "learned")
        cfg.pos_embedding = nf::PosEmbedding::LEARNED;
    else if (pos == "rotary")
        cfg.pos_embedding = nf::PosEmbedding::ROTARY;
    else
        cfg.pos_embedding = nf::PosEmbedding::SINUSOIDAL;

    cfg.rope_theta = get_float ("rope_theta", 10000.f);

    // MuP scaling (IBM Granite 4.0+ "granitemoehybrid"/"granitemoe" family).
    // Defaults are true no-ops, so reading these for every other
    // architecture's config.json (which won't have these keys) safely
    // falls back to "behave exactly as before this feature was added".
    cfg.embedding_multiplier = get_float ("embedding_multiplier", 1.0f);
    cfg.attention_multiplier = get_float ("attention_multiplier", 0.0f);
    cfg.residual_multiplier = get_float ("residual_multiplier", 1.0f);
    cfg.logits_scaling = get_float ("logits_scaling", 1.0f);

    // Mixture-of-Experts (absent keys -> dense model, exactly as before).
    cfg.n_experts = get_int ("n_experts", 0);
    cfg.n_experts_per_tok = get_int ("n_experts_per_tok", cfg.n_experts > 0 ? 2 : 0);
    cfg.moe_norm_topk = get_bool ("moe_norm_topk", true);

    // Override tie_embeddings based on actual weights
    cfg.tie_embeddings = !wm.has ("lm_head.weight");

    return cfg;
}

// ---------------------------------------------------------------------------
// infer_config_from_weights — fallback when config.json is not present.
// Reconstructs ModelConfig by examining weight tensor shapes.
// ---------------------------------------------------------------------------
static nf::ModelConfig infer_config_from_weights (nf::WeightMap const& wm) {
    nf::ModelConfig cfg;

    // Vocabulary size and model dimension from embedding table
    {
        auto const& e = wm.get ("embed.weight");
        cfg.vocab_size = e.dim (0);
        cfg.d_model = e.dim (1);
    }

    // Count layers by probing for layer norm weights
    cfg.n_layers = 0;
    while (wm.has ("layers." + std::to_string (cfg.n_layers) + ".ln1.weight"))
        ++cfg.n_layers;
    if (cfg.n_layers == 0)
        throw std::runtime_error (
            "infer_config: could not detect n_layers from weight keys");

    // FFN dimension from first layer's fc1 weight  [d_ff, d_model]
    {
        auto const& f = wm.get ("layers.0.ffn.fc1.weight");
        cfg.d_ff = f.dim (0);
    }

    // Head count: CANNOT be reliably inferred from d_model alone.
    //
    // d_head is not recoverable from d_model + k_proj shape — many valid
    // (n_heads, d_head) pairs divide the same d_model. Concretely:
    //   d_model=2560 (Granite-3B, real d_head=80, n_heads=32)
    //     is ALSO divisible by 64 -> would wrongly infer n_heads=40
    //   d_model=1280 (GPT-2-large, real d_head=64, n_heads=20)
    //     is ALSO divisible by 128 -> would wrongly infer n_heads=10
    // No fixed priority order gets every known architecture right; any
    // such heuristic silently produces a WRONG model that still "loads"
    // and "runs" but generates garbage, with no error to indicate why.
    //
    // All NanoForge Python converters (convert_gpt2.py, convert_llama.py,
    // convert_safetensors.py, convert_gguf.py) write a config.json with
    // the real n_heads value next to every .nfw — nf_load_weights() reads
    // that file FIRST and only reaches this code path if it's missing.
    // Given the silent-wrong-answer risk, we refuse to guess: fail loudly
    // and tell the user exactly what's missing and how to fix it.
    throw std::runtime_error (
        "infer_config_from_weights: cannot reliably determine n_heads "
        "from weight shapes alone (d_model=" +
        std::to_string (cfg.d_model) +
        " is divisible by multiple plausible head dimensions). "
        "config.json is missing or could not be read from the model "
        "directory. Re-run the Python converter (tools/converter/convert*.py) "
        "to regenerate it, or place a config.json with the correct "
        "\"n_heads\" and \"n_kv_heads\" fields next to the .nfw file.");

    cfg.tie_embeddings = !wm.has ("lm_head.weight");

    cfg.pos_embedding = wm.has ("pos_embed.weight")
                            ? nf::PosEmbedding::LEARNED
                            : nf::PosEmbedding::SINUSOIDAL;

    if (cfg.pos_embedding == nf::PosEmbedding::LEARNED)
        cfg.max_seq_len = wm.get ("pos_embed.weight").dim (0);

    return cfg;
}
