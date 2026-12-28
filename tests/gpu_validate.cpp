// Differential validation of the quantised-weight GEMM on a chosen backend (the D4/D2 acceptance check for GPUs).
//   gpu_validate [cpu|opencl|sycl|auto]      prints device info, then PASS/FAIL per backend
// GPU backends only see quantised weights through Tensor::to_f32() (host scalar decode, honours the scale format and
// the special-code table), so decode semantics are shared by construction; this checks the whole path end to end:
// pow2 + f16 scales, odd groups, tails, NaN/-0 codes, and M from 1 to 64, against a double-precision reference.
// Exit code 0 = all pass, 1 = failures, 2 = requested backend unavailable.
#include "transformer.hpp"
#include "backend.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <string>
#include <vector>
using namespace nf;

static const uint8_t kQ[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};

int main (int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "auto";
    auto& reg = backend::BackendRegistry::instance ();
    bool ok = true;
    if (which == "cpu")
        reg.set_cpu ();
    else if (which == "opencl")
        ok = reg.try_opencl ();
    else if (which == "sycl")
        ok = reg.try_sycl ();
    else if (which == "auto")
        reg.auto_select ();
    else {
        std::fprintf (stderr, "usage: gpu_validate [cpu|opencl|sycl|auto]\n");
        return 2;
    }
    if (!ok) {
        std::printf ("backend '%s' unavailable -> UNVALIDATED\n", which.c_str ());
        return 2;
    }
    auto& be = backend::active_backend ();
    std::printf ("backend: %s\n%s\n", be.device_info ().c_str (), be.capabilities ().c_str ());
    for (auto& d : be.available_devices ()) std::printf ("  device: %s\n", d.c_str ());

    int checked = 0, bad = 0;
    double worst = 0;
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {32, 48})
                for (int K : {31, 100, 1000})
                    for (int M : {1, 2, 9, 64, 65, 333}) { // 65 / 333: the packed path launches 64 rows at a time
                        const int N = 70;
                        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
                        std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (dt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
                        uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
                        uint16_t* scales = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (dt, N, K));
                        std::mt19937 r (7 + K);
                        std::normal_distribution<float> nd (0, 1);
                        std::vector<float> w (K);
                        for (int n = 0; n < N; ++n) {
                            for (auto& v : w) v = nd (r);
                            quant::quantize_row (dt, w.data (), K, G, codes + n * rb, scales + n * nb, sf);
                        }
                        Tensor W = Tensor::from_quant_ptr (dt, G, codes, scales, Shape{N, K}, buf, sf);
                        Tensor A = Tensor::uninit (Shape{M, K});
                        for (int64_t i = 0; i < A.numel (); ++i) A.data_ptr ()[i] = nd (r);
                        Tensor C = compute::linear (A, W);
                        std::vector<float> wd (K);
                        for (int n = 0; n < N; ++n) {
                            quant::dequant_row (dt, codes + n * rb, scales + n * nb, K, G, wd.data (), sf);
                            for (int m = 0; m < M; ++m) {
                                double s = 0, a = 0;
                                for (int k = 0; k < K; ++k) {
                                    const double t = (double) A.data_ptr ()[(size_t) m * K + k] * wd[k];
                                    s += t;
                                    a += std::fabs (t);
                                }
                                const double e = std::fabs (C.data_ptr ()[(size_t) m * N + n] - s) / std::max (a, 1e-30);
                                worst = std::max (worst, e);
                                ++checked;
                                if (!(e <= 1e-5)) {
                                    if (bad++ < 5) std::printf ("  FAIL %s sf=%d G=%d K=%d M=%d n=%d err=%.3g\n", dtype_name (dt), sf, G, K, M, n, e);
                                }
                            }
                        }
                    }
    // special codes: E4M3 NaN must propagate to the output on every backend
    {
        const int K = 32, N = 4;
        std::vector<uint8_t> c ((size_t) N * K, 0);
        std::vector<uint16_t> s (N, 0x3C00);
        c[1 * K + 5] = 0x7F; // row 1 holds the E4M3 NaN code
        std::shared_ptr<uint16_t> buf (new uint16_t[(c.size () + s.size () * 2) / 2 + 1](), std::default_delete<uint16_t[]> ());
        uint8_t* cp = reinterpret_cast<uint8_t*> (buf.get ());
        std::memcpy (cp, c.data (), c.size ());
        uint16_t* sp = reinterpret_cast<uint16_t*> (cp + c.size ());
        std::memcpy (sp, s.data (), s.size () * 2);
        Tensor W = Tensor::from_quant_ptr (NFW_DTYPE_FP8_E4M3, 32, cp, sp, Shape{N, K}, buf, SFMT_F16);
        Tensor A = Tensor::uninit (Shape{2, K});
        for (int64_t i = 0; i < A.numel (); ++i) A.data_ptr ()[i] = 0.f; // x = 0: 0 * NaN must still be NaN
        Tensor C = compute::linear (A, W);
        for (int m = 0; m < 2; ++m)
            for (int n = 0; n < N; ++n) {
                ++checked;
                const bool isn = std::isnan (C.data_ptr ()[m * N + n]);
                if (isn != (n == 1)) {
                    ++bad;
                    std::printf ("  FAIL NaN propagation m=%d n=%d got=%g\n", m, n, C.data_ptr ()[m * N + n]);
                }
            }
    }
    {
        const std::string c = be.capabilities ();
        const size_t p = c.find ("packed quant gemm");
        if (p != std::string::npos) std::printf ("  %s\n", c.substr (p, c.find ('\n', p) - p).c_str ());
    }
    // Grouped projections (compute::linear_group): 3 quantised weights of different heights sharing one input, every format, M around the
    // 64-row launch size. A backend that does not group runs them one by one, so the same reference applies.
    for (uint8_t dt : kQ)
        for (int M : {1, 9, 64, 70}) {
            const int K = 100, G = 32, Ns[3] = {70, 17, 33};
            std::mt19937 r (100 + M);
            std::normal_distribution<float> nd (0, 1);
            Tensor W[3];
            std::vector<float> wd[3];
            for (int i = 0; i < 3; ++i) {
                const int N = Ns[i];
                const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
                std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (dt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
                uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
                uint16_t* scales = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (dt, N, K));
                std::vector<float> row (K);
                wd[i].resize ((size_t) N * K);
                for (int n = 0; n < N; ++n) {
                    for (auto& v : row) v = nd (r);
                    quant::quantize_row (dt, row.data (), K, G, codes + n * rb, scales + n * nb, SFMT_F16);
                    quant::dequant_row (dt, codes + n * rb, scales + n * nb, K, G, wd[i].data () + (size_t) n * K, SFMT_F16);
                }
                W[i] = Tensor::from_quant_ptr (dt, G, codes, scales, Shape{N, K}, buf, SFMT_F16);
            }
            Tensor A = Tensor::uninit (Shape{M, K});
            for (int64_t i = 0; i < A.numel (); ++i) A.data_ptr ()[i] = nd (r);
            Tensor const* wp[3] = {&W[0], &W[1], &W[2]};
            Tensor out[3];
            for (int pass = 0; pass < 2; ++pass) { // the second pass runs after the backend's packed state certainly exists
                compute::linear_group (A, wp, out, 3);
                for (int i = 0; i < 3; ++i)
                    for (int m = 0; m < M; ++m)
                        for (int n = 0; n < Ns[i]; ++n) {
                            double sum = 0, a = 0;
                            for (int k2 = 0; k2 < K; ++k2) {
                                const double t = (double) A.data_ptr ()[(size_t) m * K + k2] * wd[i][(size_t) n * K + k2];
                                sum += t;
                                a += std::fabs (t);
                            }
                            const double e = std::fabs (out[i].data_ptr ()[(size_t) m * Ns[i] + n] - sum) / std::max (a, 1e-30);
                            worst = std::max (worst, e);
                            ++checked;
                            if (!(e <= 1e-5) && bad++ < 5) std::printf ("  FAIL group %s M=%d weight %d err=%.3g\n", dtype_name (dt), M, i, e);
                        }
            }
        }

    std::printf ("%s: %d outputs checked, worst normalised error %.3e, %d failures -> %s\n", which.c_str (), checked, worst, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
