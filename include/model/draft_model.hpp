#pragma once
// =============================================================================
// NanoForge — draft-model drafter for speculative decoding
//
// Plugs into TransformerModel::Drafter (see generate_speculative): a SECOND,
// usually smaller or lower-bit, model guesses the next k tokens greedily; the
// main model then verifies the whole guess in ONE forward pass with the
// existing lossless accept/reject test (sampler::speculative_verify).
//
//   * Output is exactly what the main model alone would produce (same
//     distribution when sampling; identical tokens when greedy). A bad drafter
//     costs speed only, never correctness.
//   * The draft model keeps its own KV cache. Each call re-syncs it with the
//     committed tokens by longest-common-prefix: tokens the main model rejected
//     are rolled back (KVCache::truncate), new committed tokens are prefilled.
//   * The draft model may be the SAME model (e.g. the same .nfw loaded a second
//     time: mmap shares the weight pages). Acceptance is then ~100% but there is
//     no speedup — useful for testing, and it is what `--draft-model self` does.
//   * Requirement: the draft model must use the SAME tokenizer / vocabulary
//     (checked by the API). Context length may differ: drafting simply stops
//     when the draft model's window is full.
//
// The drafter is stateless: all state lives in the draft TransformerModel
// (cached_tokens_ + KV cache), so it is cheap to construct per call and safe
// to keep across a draft-model reload.
// =============================================================================
#include "transformer.hpp"
#include <algorithm>
#include <vector>

namespace nf {

class DraftModelDrafter {
public:
    explicit DraftModelDrafter (TransformerModel* draft, int prefill_chunk = 512)
        : m_ (draft), chunk_ (std::max (1, prefill_chunk)) {}

    // tokens: the committed context so far (prompt + generated; the last token is
    // the main model's pending token). Fills `out` with <= max_draft guesses for
    // what follows it.
    void operator() (std::vector<int> const& tokens, int max_draft, std::vector<int>& out) const {
        out.clear ();
        if (!m_ || max_draft <= 0 || tokens.empty ()) return;
        TransformerModel& m = *m_;
        const int n = (int) tokens.size ();
        const int ctx = m.cfg.max_seq_len;
        if (n > ctx) return; // draft window already too small for the context
        // After feeding `n` context tokens we may feed k-1 of our own guesses.
        const int k = std::min (max_draft, ctx - n + 1);
        if (k <= 0) return;

        // ---- sync the draft cache with the committed tokens ------------------
        if ((int) m.cached_tokens_.size () != m.context_used ()) m.reset_kv_cache (); // foreign use
        const int lim = std::min<int> ((int) m.cached_tokens_.size (), n - 1);        // always feed >= 1 token
        int common = 0;
        while (common < lim && m.cached_tokens_[common] == tokens[common]) ++common;
        if (common == 0)
            m.reset_kv_cache ();
        else if (common < (int) m.cached_tokens_.size ())
            m.truncate_cache (common);

        // ---- feed the part of the context the draft cache has not seen -------
        Tensor logits;
        std::vector<int> piece;
        for (int pos = common; pos < n; pos += chunk_) {
            const int end = std::min (n, pos + chunk_);
            piece.assign (tokens.begin () + pos, tokens.begin () + end);
            logits = m.forward (piece, true); // [vocab] of the last fed token
        }

        // ---- greedy draft ----------------------------------------------------
        for (int i = 0; i < k; ++i) {
            const int d = sampler::argmax (logits);
            out.push_back (d);
            if (d == m.cfg.eos_token_id || i + 1 == k) break;
            logits = m.forward ({d}, true);
        }
    }

private:
    TransformerModel* m_;
    int chunk_;
};

} // namespace nf
