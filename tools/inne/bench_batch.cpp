// =============================================================================
// bench_batch — decode throughput vs. batch size
//
// Builds a random-weight model of a configurable size and measures how many
// tokens/second generate_batch() produces at different batch sizes, against
// the same requests run one-by-one through generate().
//
//   bench_batch [d_model] [n_layers] [vocab] [new_tokens] [prompt_len]
//
// Random weights are fine here: the cost of a forward pass does not depend on
// the weight values. (Sequences may hit EOS early with a random model; the
// benchmark counts tokens actually generated, so tokens/s stays honest.)
// =============================================================================
#include "../../include/model/transformer.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nf;
using clk = std::chrono::steady_clock;

int main (int argc, char** argv) {
    int d = argc > 1 ? std::atoi (argv[1]) : 1024;
    int layers = argc > 2 ? std::atoi (argv[2]) : 6;
    int vocab = argc > 3 ? std::atoi (argv[3]) : 32000;
    int newtok = argc > 4 ? std::atoi (argv[4]) : 24;
    int plen = argc > 5 ? std::atoi (argv[5]) : 16;

    ModelConfig c;
    c.vocab_size = vocab;
    c.d_model = d;
    c.d_ff = 4 * d;
    c.n_heads = d / 64;
    c.n_kv_heads = c.n_heads;
    c.n_layers = layers;
    c.max_seq_len = 512;
    c.eos_token_id = -1; // never stop early: fixed work per sequence
    c.pos_embedding = PosEmbedding::ROTARY;
    c.use_rms_norm = true;
    c.activation = Activation::SILU;

    std::printf ("model: d=%d layers=%d vocab=%d (~%.0fM params, %.0f MB f32)\n",
                 d, layers, vocab, c.param_count () / 1e6, c.param_count () * 4 / 1e6);
    TransformerModel m;
    m.init (c);
    m.wm = WeightMap::random_init (c);
    m.bind_weights ();

    GenerationConfig gc;
    gc.max_new_tokens = newtok;
    gc.do_sample = false;

    auto make_prompt = [&] (int i) {
        std::vector<int> p (plen);
        for (int k = 0; k < plen; ++k) p[k] = 3 + (i * 7 + k * 13) % (vocab - 3);
        return p;
    };

    // Baseline: one request at a time.
    double base_tps = 0;
    {
        auto t0 = clk::now ();
        int gen = 0;
        const int reps = 2;
        for (int i = 0; i < reps; ++i) gen += m.generate (make_prompt (i), gc).tokens_generated;
        double s = std::chrono::duration<double> (clk::now () - t0).count ();
        base_tps = gen / s;
        std::printf ("\nsequential generate():  %6.2f tok/s   (%d tokens in %.2fs)\n", base_tps, gen, s);
    }

    std::printf ("\n%-12s %10s %12s %10s\n", "batch size", "tok/s", "vs. seq", "steps");
    for (int B : {1, 2, 4, 8, 16}) {
        std::vector<BatchRequest> reqs;
        for (int i = 0; i < B; ++i) reqs.push_back ({make_prompt (i), gc});
        BatchOptions opt;
        opt.max_batch_size = B;
        BatchStats st;
        auto t0 = clk::now ();
        auto res = m.generate_batch (reqs, nullptr, opt, &st);
        double s = std::chrono::duration<double> (clk::now () - t0).count ();
        int gen = 0;
        for (auto& r : res) gen += r.tokens_generated;
        double tps = gen / s;
        std::printf ("%-12d %10.2f %11.2fx %10lld\n", B, tps, tps / base_tps, (long long) st.steps);
    }
    return 0;
}
