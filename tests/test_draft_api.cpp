// =============================================================================
// NanoForge Tests — draft-model C API (nf_set_draft_model)
// =============================================================================
#ifndef NF_BUILD_DLL
#  define NF_BUILD_DLL
#endif
#include "nanoforge.h"
#include <iostream>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                  \
      do {                                                           \
          if (!(cond)) {                                             \
              std::cerr << "FAIL [" << __LINE__ << "]: " #cond "\n"; \
              ++g_fail;                                              \
          }                                                          \
          else                                                       \
              ++g_pass;                                              \
      } while (0)

static NfModelParams params (int vocab = 64, int d = 32, int layers = 2, int ctx = 64) {
    NfModelParams p{};
    p.vocab_size = vocab;
    p.d_model = d;
    p.d_ff = d * 2;
    p.n_heads = 2;
    p.n_kv_heads = 2;
    p.n_layers = layers;
    p.max_seq_len = ctx;
    p.bos_token_id = 1;
    p.eos_token_id = -1;
    p.pad_token_id = 0;
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.top_k = 0;
    p.max_new_tokens = 24;
    p.use_sampling = 0;
    return p;
}
static NfModel make (NfModelParams p) {
    NfModel h = nf_create_model ();
    if (nf_init_random (h, &p) != NF_OK) {
        nf_free_model (h);
        return nullptr;
    }
    return h;
}
static std::vector<int32_t> gen (NfModel h, std::vector<int32_t> const& prompt, int n) {
    std::vector<int32_t> out (n + prompt.size () + 8);
    int32_t len = (int32_t) out.size ();
    if (nf_generate_ids (h, prompt.data (), (int32_t) prompt.size (), out.data (), &len, n, nullptr, nullptr) != NF_OK) return {};
    out.resize ((size_t) len);
    return out;
}

int main () {
    std::cout << "=== NanoForge draft-model API tests ===\n";
    const std::vector<int32_t> prompt = {3, 9, 27, 5};

    NfModel main_m = make (params ()), draft = make (params (64, 16, 1, 32));
    CHECK (main_m && draft && !nf_has_draft_model (main_m));
    auto plain = gen (main_m, prompt, 24);
    CHECK (!plain.empty ());

    // ---- attach: output unchanged, speculation active, stats reported -------
    CHECK (nf_set_draft_model (main_m, draft) == NF_OK);
    CHECK (nf_has_draft_model (main_m) == 1);
    auto spec = gen (main_m, prompt, 24);
    CHECK (spec == plain);
    NfSpecStats ss{};
    CHECK (nf_get_spec_stats (main_m, &ss) == NF_OK);
    CHECK (ss.passes > 0 && ss.proposed > 0 && ss.generated == 24);
    std::cout << "  attached: " << ss.accepted << "/" << ss.proposed << " accepted, " << ss.generated
              << " tokens in " << ss.passes << " passes\n";

    // ---- validation ----------------------------------------------------------
    CHECK (nf_set_draft_model (main_m, main_m) == NF_ERR_INVALID_ARG); // self
    NfModel other_vocab = make (params (80));
    CHECK (nf_set_draft_model (other_vocab, draft) == NF_ERR_INVALID_ARG); // draft already serves main_m
    NfModel d2 = make (params (80, 16, 1, 32));
    CHECK (nf_set_draft_model (main_m, d2) == NF_ERR_INVALID_ARG);    // vocab 80 != 64
    CHECK (nf_has_draft_model (main_m) == 1);                         // failed attach leaves the old one
    CHECK (nf_set_draft_model (draft, main_m) == NF_ERR_INVALID_ARG); // no chains / cycles
    CHECK (nf_set_draft_model (nullptr, draft) != NF_OK);
    CHECK (gen (main_m, prompt, 24) == plain);

    // ---- detach / re-attach -------------------------------------------------
    CHECK (nf_set_draft_model (main_m, nullptr) == NF_OK && !nf_has_draft_model (main_m));
    CHECK (gen (main_m, prompt, 24) == plain);
    nf_get_spec_stats (main_m, &ss);
    CHECK (ss.proposed == 0 || ss.passes == 0);                            // speculation really off again
    CHECK (nf_set_draft_model (other_vocab, draft) == NF_ERR_INVALID_ARG); // different vocab than draft
    CHECK (nf_set_draft_model (main_m, draft) == NF_OK);

    // ---- configured length wins over the default of 5 ------------------------
    NfModelParams p{};
    nf_get_params (main_m, &p);
    p.spec_draft_tokens = 2;
    CHECK (nf_set_generation_params (main_m, &p) == NF_OK);
    CHECK (gen (main_m, prompt, 24) == plain);
    nf_get_spec_stats (main_m, &ss);
    CHECK (ss.passes > 0 && ss.proposed <= 2 * ss.passes);

    // ---- lifetime: freeing the DRAFT detaches it; main keeps working --------
    nf_free_model (draft);
    CHECK (nf_has_draft_model (main_m) == 0);
    CHECK (gen (main_m, prompt, 24) == plain);

    // ---- lifetime: freeing the MAIN model releases the draft ----------------
    NfModel d3 = make (params (64, 16, 1, 32));
    NfModel m3 = make (params ());
    CHECK (nf_set_draft_model (m3, d3) == NF_OK);
    nf_free_model (m3);
    NfModel m4 = make (params ());
    CHECK (nf_set_draft_model (m4, d3) == NF_OK); // d3 is free to serve a new target
    CHECK (gen (m4, prompt, 24) == plain);

    // ---- reload of the main model keeps the draft attached ------------------
    {
        NfModelParams pp = params ();
        CHECK (nf_init_random (m4, &pp) == NF_OK);
        CHECK (nf_has_draft_model (m4) == 1);
        CHECK (gen (m4, prompt, 24) == plain);
        nf_get_spec_stats (m4, &ss);
        CHECK (ss.passes > 0 && ss.proposed > 0); // the drafter really is installed on the NEW model object
        // reload with a different vocabulary: the pair is no longer valid -> detached, model still works
        pp = params (80);
        CHECK (nf_init_random (m4, &pp) == NF_OK);
        CHECK (nf_has_draft_model (m4) == 0);
        CHECK (!gen (m4, prompt, 8).empty ());
    }

    nf_free_model (m4);
    nf_free_model (d3);
    nf_free_model (d2);
    nf_free_model (other_vocab);
    nf_free_model (main_m);
    std::cout << "\n"
              << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}
