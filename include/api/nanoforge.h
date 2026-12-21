#pragma once
// =============================================================================
// NanoForge — Public DLL API  (nanoforge.h)
// Pure C interface for maximum ABI stability and cross-language use.
// Include this header in any application that loads nanoforge.dll.
// =============================================================================

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// DLL export / import macros
// ---------------------------------------------------------------------------
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(NF_BUILD_DLL)
#    define NF_API __declspec(dllexport)
#  else
#    define NF_API __declspec(dllimport)
#  endif
#else
#  define NF_API __attribute__((visibility("default")))
#endif

// ---------------------------------------------------------------------------
// Status codes
// ---------------------------------------------------------------------------
typedef enum NfStatus {
    NF_OK                = 0,
    NF_ERR_INVALID_ARG   = 1,
    NF_ERR_OUT_OF_MEMORY = 2,
    NF_ERR_IO            = 3,
    NF_ERR_BAD_MAGIC     = 4,
    NF_ERR_NOT_INIT      = 5,
    NF_ERR_CTX_FULL      = 6,
    NF_ERR_UNKNOWN       = 99,
} NfStatus;

// ---------------------------------------------------------------------------
// Opaque model handle
// ---------------------------------------------------------------------------
typedef struct NfModel_t* NfModel;

// ---------------------------------------------------------------------------
// Configuration structure (subset exposed to C callers)
// Mirrors ModelConfig but stable across builds.
// ---------------------------------------------------------------------------
typedef struct NfModelParams {
    int32_t vocab_size;
    int32_t d_model;
    int32_t d_ff;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t n_layers;
    int32_t max_seq_len;
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    float   temperature;
    float   top_p;
    int32_t top_k;
    int32_t max_new_tokens;
    int32_t use_sampling;    // 0 = greedy, 1 = sample
    int32_t kv_cache_dtype;  // NfKVCacheType: 0=F32, 1=F16, 2=Q8_0 (see below)
    // ---- Repetition control (added — see GenerationConfig in
    // generation_config.hpp for full semantics of each field) ----
    // These occupy 4 of the previously-reserved slots below. Struct size
    // and the layout of every field above is unchanged, so any existing
    // caller that does `NfModelParams p{};` (zero-init) continues to work
    // unmodified and gets these at their "off" defaults (0.0 / 0), and any
    // caller that was previously writing zeros into _reserved is
    // unaffected either way.
    float   repetition_penalty;   // 1.0 = off (default). See ModelConfig.
    float   frequency_penalty;    // 0.0 = off (default).
    float   presence_penalty;     // 0.0 = off (default).
    int32_t no_repeat_ngram_size; // 0 = off (default).
    // ---- Speculative decoding (carved out of _reserved; struct size and all
    // earlier offsets unchanged, zero-init = off). Lossless decode speedup:
    // up to spec_draft_tokens tokens guessed from the context itself (the
    // longest suffix n-gram that occurred earlier is assumed to repeat) are
    // verified in ONE forward pass. See GenerationConfig for full semantics.
    // Applies to nf_generate_text / nf_generate_ids; nf_generate_batch ignores
    // it. Ignored when a GPU backend is active. Read results with
    // nf_get_spec_stats().
    int32_t spec_draft_tokens;    // 0 = off (default). Typical 4-8.
    int32_t spec_ngram_max;       // longest suffix n-gram to match; <= 0 -> 3
    int32_t spec_ngram_min;       // shortest suffix n-gram to match; <= 0 -> 2
    int32_t _reserved[8];
} NfModelParams;

// ---------------------------------------------------------------------------
// KV cache storage type
// Lower precision shrinks the KV cache's resident memory footprint
// (F16 = 2x smaller, Q8_0 = 4x smaller than F32), letting a longer context
// window fit in the same RAM budget. Trades a small amount of numerical
// precision in attention for that memory headroom. Set via
// NfModelParams::kv_cache_dtype or nf_set_kv_cache_type().
// ---------------------------------------------------------------------------
typedef enum NfKVCacheType {
    NF_KV_F32  = 0,   // full precision, baseline
    NF_KV_F16  = 1,   // half float, ~2x smaller, effectively lossless in practice
    NF_KV_Q8_0 = 2,   // int8 + per-token scale, ~4x smaller, small quantization noise
} NfKVCacheType;

// ---------------------------------------------------------------------------
// Token streaming callback
//   user_data : opaque pointer passed through to callback
//   token_id  : the token that was just generated
//   token_str : UTF-8 string representation (may be multi-byte, null-terminated)
//   return 1  : continue generation
//   return 0  : stop generation
// ---------------------------------------------------------------------------
typedef int (*NfTokenCallback)(void* user_data,
                                int32_t token_id,
                                const char* token_str);

// ---------------------------------------------------------------------------
// Core API
// ---------------------------------------------------------------------------

// Create an uninitialised model handle.
// Call nf_load_weights() or nf_init_random() before using.
NF_API NfModel nf_create_model(void);

// Initialise with explicit params (random weights — for testing).
// After this call, weights are random and the model is usable.
NF_API NfStatus nf_init_random(NfModel model, NfModelParams const* params);

// Load model weights and config from a .nfw file.
// tokenizer_path may be NULL (disables string decode).
NF_API NfStatus nf_load_weights(NfModel model,
                                  const char* weights_path,
                                  const char* tokenizer_path);

// Save current weights to file.
NF_API NfStatus nf_save_weights(NfModel model,
                                  const char* weights_path);

// Get a copy of the model's current params.
NF_API NfStatus nf_get_params(NfModel model, NfModelParams* out_params);

// Update generation/sampling settings on an already-loaded model:
// temperature, top_p, top_k, max_new_tokens, use_sampling,
// repetition_penalty, frequency_penalty, presence_penalty,
// no_repeat_ngram_size. Deliberately narrower than a full "set params" —
// architecture fields (vocab_size, d_model, n_heads, ...) and
// kv_cache_dtype are IGNORED even if changed in *params, since altering
// those after weights are loaded and bound would require re-initializing
// the model's tensors and KV cache, not just flipping a config value. Use
// nf_set_kv_cache_type() for that field instead. Safe to call at any time,
// including mid-conversation (does not reset the KV cache).
NF_API NfStatus nf_set_generation_params(NfModel model, NfModelParams const* params);

// ---------------------------------------------------------------------------
// Tokenizer API  (optional; only valid if tokenizer was loaded)
// ---------------------------------------------------------------------------

// Encode text to token ids.
//   out_ids   : caller-allocated buffer
//   in_out_len: on input = capacity; on output = number of tokens written
NF_API NfStatus nf_encode(NfModel model,
                            const char* text,
                            int32_t* out_ids,
                            int32_t* in_out_len,
                            int32_t add_bos);

// Decode token ids to text.
//   out_text  : caller-allocated buffer (recommend >= 4096 bytes)
//   buf_len   : capacity of out_text
NF_API NfStatus nf_decode(NfModel model,
                            const int32_t* ids,
                            int32_t n_ids,
                            char*    out_text,
                            int32_t  buf_len);

// ---------------------------------------------------------------------------
// Inference API
// ---------------------------------------------------------------------------

// Generate text from a prompt (string → string).
//   prompt      : null-terminated UTF-8 input
//   out_text    : caller-allocated output buffer
//   buf_len     : capacity
//   max_tokens  : max new tokens (0 = use model default)
//   callback    : optional streaming callback (may be NULL)
//   user_data   : passed to callback
NF_API NfStatus nf_generate_text(NfModel          model,
                                   const char*      prompt,
                                   char*            out_text,
                                   int32_t          buf_len,
                                   int32_t          max_tokens,
                                   NfTokenCallback  callback,
                                   void*            user_data);

// Generate from pre-tokenized ids.
NF_API NfStatus nf_generate_ids(NfModel          model,
                                  const int32_t*   prompt_ids,
                                  int32_t          n_prompt,
                                  int32_t*         out_ids,
                                  int32_t*         in_out_len,
                                  int32_t          max_tokens,
                                  NfTokenCallback  callback,
                                  void*            user_data);

// Get raw logits for the next token given a context.
// out_logits must be pre-allocated with vocab_size floats.
NF_API NfStatus nf_get_logits(NfModel        model,
                                const int32_t* context_ids,
                                int32_t        n_context,
                                float*         out_logits);

// ---------------------------------------------------------------------------
// Batched inference
//
// Generate for MANY prompts in one call. The prompts are decoded TOGETHER:
// each step feeds one token per running sequence through the model as a
// single batch, so the model weights (the dominant memory traffic of
// autoregressive decoding) are read once per step for ALL sequences instead of
// once per sequence. Throughput therefore scales with batch size until
// compute, rather than memory bandwidth, becomes the limit.
//
// Continuous batching: at most `max_batch_size` items run at once; the rest
// wait and are started as soon as a running item finishes. Items may have
// different prompt lengths and different max_tokens.
//
// Each item has its own private KV cache sized to its own prompt+max_tokens,
// so this call does NOT read, modify or reset the model's built-in
// conversation (nf_context_length / nf_reset_context are unaffected), and
// memory use is proportional to the lengths actually requested.
//
// Sampling parameters (temperature, top_p, top_k, repetition controls,
// use_sampling) and stop strings are taken from the model, exactly as for
// nf_generate_text. Each item draws from its OWN random stream, seeded from
// nf_set_seed(), so results are reproducible and do not depend on
// max_batch_size or on which other items are in the batch.
// ---------------------------------------------------------------------------
typedef struct NfBatchItem {
    // ---- Inputs ----------------------------------------------------------
    // Provide EITHER prompt_ids/n_prompt OR prompt (text). If prompt_ids is
    // non-NULL it wins. Text prompts need a tokenizer and are encoded with a
    // BOS token, exactly like nf_generate_text.
    const char*    prompt;
    const int32_t* prompt_ids;
    int32_t        n_prompt;        // length of prompt_ids
    int32_t        max_tokens;      // max new tokens for this item (0 = model default)

    // ---- Output buffers (caller-allocated; either may be NULL) ----------
    int32_t*       out_ids;         // receives prompt ids followed by generated ids
    int32_t        out_ids_cap;     // capacity of out_ids, in elements
    char*          out_text;        // receives the decoded text (NUL-terminated, truncated to fit)
    int32_t        out_text_cap;    // capacity of out_text, in bytes

    // ---- Results (written by nf_generate_batch) -------------------------
    int32_t        out_len;         // ids actually written to out_ids (<= out_ids_cap)
    int32_t        n_total;         // prompt + generated tokens (may exceed out_ids_cap)
    int32_t        n_generated;     // tokens generated
    int32_t        hit_eos;         // 1 if generation ended on the EOS token
    NfStatus       status;          // per-item status; NF_OK if this item ran
    int32_t        _reserved[7];
} NfBatchItem;

// Per-token streaming callback for batches. `item_index` is the index into the
// items array. Return 1 to continue, 0 to stop THAT item only (others keep
// running). Invoked from the calling thread, serialised.
typedef int (*NfBatchTokenCallback)(void* user_data,
                                     int32_t item_index,
                                     int32_t token_id,
                                     const char* token_str);

// Run all items. Returns NF_OK if the batch was executed — individual items can
// still have a non-OK `status` (e.g. NF_ERR_CTX_FULL when a prompt is longer
// than the context window; such items are skipped, the rest are unaffected).
// Returns an error code (and runs nothing) only for invalid top-level
// arguments or an uninitialised model.
//   max_batch_size : items run concurrently. <= 0 selects the default (8).
//   prefill_chunk  : max prompt tokens of one item processed per step, so a
//                    long prompt cannot stall the decoding of the others.
//                    0 selects the default (512); < 0 disables chunking.
//   callback       : optional, may be NULL.
NF_API NfStatus nf_generate_batch(NfModel              model,
                                    NfBatchItem*         items,
                                    int32_t              n_items,
                                    int32_t              max_batch_size,
                                    int32_t              prefill_chunk,
                                    NfBatchTokenCallback callback,
                                    void*                user_data);

// ---------------------------------------------------------------------------
// Context management
// ---------------------------------------------------------------------------

// Reset the KV cache (start a new conversation).
NF_API NfStatus nf_reset_context(NfModel model);

// Get number of tokens currently in the KV cache.
NF_API int32_t  nf_context_length(NfModel model);

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------
typedef enum NfBackend {
    NF_BACKEND_AUTO   = 0,
    NF_BACKEND_CPU    = 1,
    NF_BACKEND_OPENCL = 2,
    NF_BACKEND_SYCL   = 3,
} NfBackend;

NF_API NfStatus nf_set_backend(NfBackend backend);
NF_API const char* nf_backend_info(void);

// Returns a per-op breakdown of what actually runs on the active backend's
// device vs. falling back to CPU — e.g. for OpenCL, gemm/softmax may run on
// GPU while layer_norm/gelu still run on CPU (no kernel implemented yet for
// those). This is a multi-line string; each line after the first describes
// one op. For the CPU backend this just reports the active SIMD GEMM
// kernel (same info as nf_simd_kernel_info(), included here for symmetry
// with the GPU backends). Complements nf_backend_info(), which only
// reports the device name/init status, not per-op dispatch.
NF_API const char* nf_backend_capabilities(void);

// Returns which SIMD GEMM kernel is active for matrix multiplication:
// e.g. "AVX2+FMA (hand-written 8-wide micro-kernel)",
//      "AVX1 (hand-written 8-wide micro-kernel, no FMA — e.g. Ivy Bridge/Sandy Bridge)",
//      "Scalar fallback (no AVX detected)", or "oneMKL sgemm" if built with NF_USE_ONEMKL.
// Useful for confirming the correct kernel was selected at runtime,
// especially when deploying the same binary across machines with
// different CPU generations.
NF_API const char* nf_simd_kernel_info(void);

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

// Override context window length (call before first inference).
// The model auto-caps based on available RAM at load time,
// but you can reduce further with this call.
// Cannot increase beyond the value set at load time.
NF_API NfStatus nf_set_ctx(NfModel model, int32_t ctx_len);

// Set the KV cache storage dtype and reallocate the cache accordingly.
// Call before generation starts (or after nf_reset_context — this call
// itself resets the cache, discarding any in-progress conversation).
// Lowering precision (F16/Q8_0) shrinks resident memory, which — combined
// with nf_set_ctx — lets a longer context fit in a fixed RAM budget than
// F32 would allow. See NfKVCacheType above for the tradeoffs.
NF_API NfStatus nf_set_kv_cache_type(NfModel model, NfKVCacheType dtype);

// Return the KV cache's current total resident bytes across all layers
// (reflects whatever dtype/ctx length is currently configured).
NF_API int64_t  nf_kv_cache_bytes(NfModel model);

// Free all model resources.
NF_API void     nf_free_model(NfModel model);

// Return a human-readable error string.
NF_API const char* nf_status_str(NfStatus status);

// Return the library version string.
NF_API const char* nf_version(void);

// Return model summary string (architecture, param count, etc.)
NF_API const char* nf_model_summary(NfModel model);

// Set stop sequences: generation halts as soon as decoded output ends with
// any of these strings (the matched string is trimmed from the returned
// text). Pass n_stops=0 (or stops=NULL) to clear. Copies the strings
// internally, so the caller's buffers need not outlive this call. Requires
// a tokenizer to have been loaded via nf_load_weights (stop strings need
// decoded text to match against) — silently has no effect otherwise, same
// as GenerationConfig::stop_strings without a tokenizer.
// Persists across calls to nf_generate_text/nf_generate_ids until changed
// or cleared; unaffected by nf_reset_context().
NF_API NfStatus nf_set_stop_strings(NfModel            model,
                                      const char* const* stops,
                                      int32_t             n_stops);

// Set RNG seed for sampling reproducibility.
NF_API NfStatus nf_set_seed(NfModel model, uint32_t seed);

// ---------------------------------------------------------------------------
// Speculative-decoding statistics for the MOST RECENT nf_generate_text /
// nf_generate_ids call.
//   passes    : decode forward passes executed   (0 if speculation was off)
//   proposed  : draft tokens sent for verification (0 if off)
//   accepted  : draft tokens the model agreed with (0 if off)
//   generated : tokens generated (always set)
// generated / passes = average tokens per pass (1.0 = no speedup);
// accepted / proposed = draft acceptance rate.
// ---------------------------------------------------------------------------
typedef struct NfSpecStats {
    int32_t passes;
    int32_t proposed;
    int32_t accepted;
    int32_t generated;
} NfSpecStats;

NF_API NfStatus nf_get_spec_stats(NfModel model, NfSpecStats* out);

// ---------------------------------------------------------------------------
// Draft-model speculative decoding (v1.2.2)
//
// nf_set_draft_model(model, draft) makes `draft` -- a SECOND loaded model --
// guess the next tokens for `model`, which verifies a whole guess in one
// forward pass. Output is exactly what `model` alone would produce (greedy:
// identical tokens; sampling: identical distribution), only faster when the
// draft is much cheaper than the main model and agrees with it often. The
// draft may also be the same model loaded a second time (mmap shares the
// weights): ~100% acceptance, no speedup -- mainly for testing.
//
//   * Both models must share one tokenizer/vocabulary: vocab sizes must match,
//     and if both handles have a tokenizer a sample of token strings is
//     compared. Mismatch -> NF_ERR_INVALID_ARG. Context lengths may differ.
//   * Turns speculation on: if nf_set_generation_params left spec_draft_tokens
//     at 0, up to 5 tokens are drafted per pass; set it to choose the length.
//   * `draft` keeps its own KV cache and must not be used for anything else
//     (generation, batch, chat) while attached; it stays owned by the caller
//     and may only be attached to ONE model. nf_free_model() on either handle
//     detaches the pair automatically. Not safe to call while `model` is
//     generating on another thread.
//   * Applies to nf_generate_text / nf_generate_ids (single sequence). Batched
//     generation is already weight-bandwidth efficient and is not speculative.
//   * Not used on GPU backends (they keep the plain decode loop).
//   * draft == NULL detaches.
// ---------------------------------------------------------------------------
NF_API NfStatus nf_set_draft_model(NfModel model, NfModel draft);
NF_API int32_t  nf_has_draft_model(NfModel model);   // 1 if a draft model is attached

#ifdef __cplusplus
} // extern "C"
#endif
