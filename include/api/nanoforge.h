#pragma once
// =============================================================================
// NanoForge — Public DLL API  (nanoforge.h)
// Pure C interface for maximum ABI stability and cross-language use.
// Include this header in any application that loads nanoforge.dll.
// =============================================================================

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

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
    int32_t _reserved[16];
} NfModelParams;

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

// Free all model resources.
NF_API void     nf_free_model(NfModel model);

// Return a human-readable error string.
NF_API const char* nf_status_str(NfStatus status);

// Return the library version string.
NF_API const char* nf_version(void);

// Return model summary string (architecture, param count, etc.)
NF_API const char* nf_model_summary(NfModel model);

// Set RNG seed for sampling reproducibility.
NF_API NfStatus nf_set_seed(NfModel model, uint32_t seed);

#ifdef __cplusplus
} // extern "C"
#endif
