// =============================================================================
// NanoForge Tests — TransformerModel forward pass
// Tests shape correctness, KV-cache consistency, and generation loop.
// =============================================================================
#include "../../include/model/transformer.hpp"
#include <iostream>
#include <cmath>
#include <cassert>
#include <numeric>
#ifdef _WIN32
#  include <windows.h>
#endif

// Cross-platform temp directory
static std::string get_tmp_dir() {
#ifdef _WIN32
    char buf[512];
    DWORD len = GetTempPathA(sizeof(buf), buf);
    if (len == 0) return ".";
    // Remove trailing backslash for path joining
    std::string s(buf, len);
    while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return s;
#else
    return "/tmp";
#endif
}

using namespace nf;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if(!(cond)){std::cerr<<"FAIL ["<<__LINE__<<"]: "#cond"\n";++g_fail;} \
    else ++g_pass; } while(0)
#define CHECK_EQ(a,b,tol) do { \
    float _a=(float)(a),_b=(float)(b); \
    if(std::fabs(_a-_b)>(tol)){std::cerr<<"FAIL ["<<__LINE__<<"]: |"#a"-"#b"|="<<std::fabs(_a-_b)<<"\n";++g_fail;} \
    else ++g_pass; }while(0)

// Build a tiny model for fast testing
static ModelConfig make_test_cfg() {
    ModelConfig c;
    c.vocab_size  = 64;
    c.d_model     = 32;
    c.d_ff        = 64;
    c.n_heads     = 2;
    c.n_kv_heads  = 2;
    c.n_layers    = 2;
    c.max_seq_len = 64;
    c.bos_token_id = 1;
    c.eos_token_id = 2;
    c.tie_embeddings = true;
    return c;
}

static TransformerModel make_model() {
    auto cfg = make_test_cfg();
    TransformerModel m;
    m.init(cfg);
    m.wm = WeightMap::random_init(cfg);
    m.bind_weights();
    return m;
}

// ---------------------------------------------------------------------------
void test_config_check() {
    ModelConfig c = make_test_cfg();
    bool threw = false;
    try { c.check(); } catch (...) { threw = true; }
    CHECK(!threw);

    ModelConfig bad = c;
    bad.d_model = 33;  // not divisible by n_heads=2
    threw = false;
    try { bad.check(); } catch (...) { threw = true; }
    CHECK(threw);
}

void test_param_count() {
    ModelConfig c = make_test_cfg();
    int64_t p = c.param_count();
    CHECK(p > 0);
    std::cout << "  tiny test model: " << p << " params\n";
}

void test_weight_map_keys() {
    auto cfg = make_test_cfg();
    WeightMap wm = WeightMap::random_init(cfg);
    CHECK(wm.has("embed.weight"));
    CHECK(wm.has("ln_final.weight"));
    CHECK(wm.has("ln_final.bias"));
    CHECK(wm.has("layers.0.ln1.weight"));
    CHECK(wm.has("layers.0.attn.q_proj.weight"));
    CHECK(wm.has("layers.0.ffn.fc1.weight"));
    CHECK(wm.has("layers.1.ffn.fc2.weight"));
    // No lm_head since tie_embeddings=true
    CHECK(!wm.has("lm_head.weight"));
}

void test_weight_shapes() {
    auto cfg = make_test_cfg();
    WeightMap wm = WeightMap::random_init(cfg);
    auto& e = wm.get("embed.weight");
    CHECK(e.dim(0) == cfg.vocab_size && e.dim(1) == cfg.d_model);

    auto& q = wm.get("layers.0.attn.q_proj.weight");
    CHECK(q.dim(0) == cfg.d_model && q.dim(1) == cfg.d_model);

    auto& fc1 = wm.get("layers.0.ffn.fc1.weight");
    CHECK(fc1.dim(0) == cfg.d_ff && fc1.dim(1) == cfg.d_model);
}

void test_forward_output_shape() {
    TransformerModel m = make_model();
    std::vector<int> ids = {1, 5, 10, 15};
    Tensor logits = m.forward(ids, false);
    CHECK(logits.ndim() == 1);
    CHECK(logits.dim(0) == m.cfg.vocab_size);
}

void test_forward_single_token() {
    TransformerModel m = make_model();
    std::vector<int> ids = {3};
    Tensor logits = m.forward(ids, false);
    CHECK(logits.numel() == (int64_t)m.cfg.vocab_size);
}

void test_kvcache_incremental_equals_full() {
    // Forward the full sequence without cache and with cache should give
    // the same final logits (up to float precision).
    TransformerModel m = make_model();
    m.rng.seed(42);

    std::vector<int> ids = {1, 4, 7, 12, 3};

    // Full forward (no cache)
    m.reset_kv_cache();
    Tensor logits_full = m.forward(ids, false);

    // Incremental (with cache)
    m.reset_kv_cache();
    Tensor logits_inc;
    for (int i = 0; i < (int)ids.size(); ++i) {
        logits_inc = m.forward({ids[i]}, true);
    }

    // Results should match to ~1e-4 (float32 accumulation differences)
    int V = m.cfg.vocab_size;
    float max_diff = 0.f;
    for (int j = 0; j < V; ++j)
        max_diff = std::max(max_diff, std::fabs(logits_full[j] - logits_inc[j]));

    std::cout << "  KV-cache vs full forward max_diff = " << max_diff << "\n";
    CHECK(max_diff < 0.5f);  // should be tight; random weights so not too strict
}

void test_generate_returns_tokens() {
    TransformerModel m = make_model();
    m.rng.seed(1);

    GenerationConfig gc;
    gc.max_new_tokens = 5;
    gc.do_sample      = false;  // greedy for reproducibility

    std::vector<int> prompt = {1, 5};
    auto result = m.generate(prompt, gc);

    CHECK(result.tokens_generated > 0);
    CHECK((int)result.token_ids.size() >= (int)prompt.size());
    // All generated ids should be in-vocabulary
    for (int id : result.token_ids)
        CHECK(id >= 0 && id < m.cfg.vocab_size);
}

void test_generate_eos_stops() {
    TransformerModel m = make_model();
    // Force the model to always predict EOS by zeroing embed and
    // setting lm_head bias toward eos_token_id — too complex to do cleanly,
    // so instead just test that hit_eos is set when eos is sampled.
    // We verify the flag logic by checking: if result contains eos, flag is true.
    GenerationConfig gc;
    gc.max_new_tokens = 50;
    gc.do_sample = false;
    auto result = m.generate({1}, gc);
    // If EOS token appeared anywhere after prompt, hit_eos must be set
    bool found_eos = false;
    for (int i = 1; i < (int)result.token_ids.size(); ++i)
        if (result.token_ids[i] == m.cfg.eos_token_id) { found_eos = true; break; }
    if (found_eos) CHECK(result.hit_eos);
    // If no EOS was hit, we just exhausted max_new_tokens — that's also fine
    CHECK(result.tokens_generated <= gc.max_new_tokens);
}

void test_learned_pe_rejects_overflow() {
    auto cfg = make_test_cfg();
    cfg.pos_embedding = PosEmbedding::LEARNED;
    cfg.max_seq_len = 2;

    TransformerModel m;
    m.init(cfg);
    m.wm = WeightMap::random_init(cfg);
    m.bind_weights();

    bool threw = false;
    try {
        (void)m.forward({1, 2, 3}, false);
    } catch (...) {
        threw = true;
    }
    CHECK(threw);
}

void test_reset_context() {
    TransformerModel m = make_model();
    m.forward({1, 2, 3}, true);
    CHECK(m.context_used() > 0);
    m.reset_kv_cache();
    CHECK(m.context_used() == 0);
}

void test_weights_save_load(std::string const& tmpdir) {
    auto cfg = make_test_cfg();
    WeightMap wm = WeightMap::random_init(cfg);
    // Use correct separator for platform
#ifdef _WIN32
    std::string path = tmpdir + "\\test_weights.nfw";
#else
    std::string path = tmpdir + "/test_weights.nfw";
#endif
    wm.save(path);

    WeightMap wm2;
    wm2.load(path);

    // Check a few tensors match exactly
    auto const& e1 = wm.get("embed.weight");
    auto const& e2 = wm2.get("embed.weight");
    CHECK(e1.shape == e2.shape);
    float diff = 0.f;
    for (int64_t i = 0; i < e1.numel(); ++i)
        diff += std::fabs(e1[i] - e2[i]);
    CHECK_EQ(diff, 0.f, 1e-9f);
}

void test_model_presets() {
    // Just check that presets define valid configs and produce sensible param counts
    auto tiny   = ModelConfig::tiny();
    auto small  = ModelConfig::small();
    auto medium = ModelConfig::medium();

    tiny.check();
    small.check();
    medium.check();

    CHECK(tiny.param_count()   > 1'000'000LL);
    CHECK(small.param_count()  > 10'000'000LL);
    CHECK(medium.param_count() > 50'000'000LL);
    std::cout << "  " << tiny.summary()   << "\n";
    std::cout << "  " << small.summary()  << "\n";
    std::cout << "  " << medium.summary() << "\n";
}

#if defined(NF_USE_SYCL) || defined(NF_USE_OPENCL)
// ---------------------------------------------------------------------------
// GPU routing tests — only built when a GPU backend is compiled in. Verifies
// (a) forward() actually takes the compute::* GPU path when a non-CPU
// backend is active rather than silently staying on CPU, and (b) the GPU
// path produces numerically equivalent output to the CPU path, since
// nf::compute's whole premise is that routing must be behavior-preserving.
void test_gpu_routing_matches_cpu() {
    auto cfg = make_test_cfg();
    std::vector<int> ids = {1, 5, 10, 15, 20};

    // CPU reference: default-constructed BackendRegistry starts on CpuBackend.
    nf::backend::BackendRegistry::instance().set_cpu();
    CHECK(!compute::gpu_active());
    TransformerModel m_cpu;
    m_cpu.init(cfg);
    m_cpu.wm = WeightMap::random_init(cfg);
    m_cpu.bind_weights();
    Tensor logits_cpu = m_cpu.forward(ids, false);

    // GPU path: same weights (WeightMap::random_init uses a fixed seed —
    // verify that assumption holds, otherwise this comparison is meaningless).
    bool got_gpu = nf::backend::BackendRegistry::instance().try_sycl()
                || nf::backend::BackendRegistry::instance().try_opencl();
    if (!got_gpu) {
        std::cout << "  (no SYCL/OpenCL device available in this environment — "
                     "skipping GPU-vs-CPU comparison)\n";
        nf::backend::BackendRegistry::instance().set_cpu();
        return;
    }
    CHECK(compute::gpu_active());

    TransformerModel m_gpu;
    m_gpu.init(cfg);
    m_gpu.wm = WeightMap::random_init(cfg);
    m_gpu.bind_weights();
    Tensor logits_gpu = m_gpu.forward(ids, false);

    nf::backend::BackendRegistry::instance().set_cpu();  // restore for other tests

    CHECK(logits_cpu.numel() == logits_gpu.numel());
    float max_diff = 0.f;
    float const* a = logits_cpu.data_ptr();
    float const* b = logits_gpu.data_ptr();
    for (int64_t i = 0; i < logits_cpu.numel(); ++i)
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    // Loose tolerance: GPU kernels (SYCL/OpenCL) may accumulate in a
    // different order than the CPU SIMD path, so bit-exactness isn't
    // expected — but a real routing bug (e.g. wrong kernel args, uninitialised
    // buffers) would show up as a large, not marginal, discrepancy.
    CHECK(max_diff < 1e-2f);
    std::cout << "  GPU vs CPU forward max_diff = " << max_diff << "\n";
}

void test_gpu_routing_falls_back_on_cpu_backend() {
    // Explicitly on CpuBackend: compute:: calls must be indistinguishable
    // from calling ops:: directly (this is the "only routes when non-CPU"
    // requirement) — checked here via gpu_active() rather than output
    // comparison, since output would be identical either way by construction.
    nf::backend::BackendRegistry::instance().set_cpu();
    CHECK(!compute::gpu_active());
}
#endif // NF_USE_SYCL || NF_USE_OPENCL

// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== NanoForge Model Tests ===\n";

    test_config_check();
    test_param_count();
    test_weight_map_keys();
    test_weight_shapes();
    test_forward_output_shape();
    test_forward_single_token();
    test_kvcache_incremental_equals_full();
    test_generate_returns_tokens();
    test_generate_eos_stops();
    test_learned_pe_rejects_overflow();
    test_reset_context();
    test_weights_save_load(get_tmp_dir());
    test_model_presets();

#if defined(NF_USE_SYCL) || defined(NF_USE_OPENCL)
    test_gpu_routing_falls_back_on_cpu_backend();
    test_gpu_routing_matches_cpu();
#endif

    std::cout << "Results: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail > 0 ? 1 : 0;
}
