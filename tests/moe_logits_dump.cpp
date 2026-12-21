// Tiny harness for tools/converter/test_moe_convert.py:
//   moe_logits_dump <model.nfw> <out.f32> tok0 tok1 ...   -> next-token logits after the context
#ifndef NF_BUILD_DLL
#  define NF_BUILD_DLL
#endif
#include "nanoforge.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main (int argc, char** argv) {
    if (argc < 4) {
        std::fprintf (stderr, "usage: %s model.nfw out.f32 tokens...\n", argv[0]);
        return 2;
    }
    NfModel m = nf_create_model ();
    if (nf_load_weights (m, argv[1], nullptr) != NF_OK) {
        std::fprintf (stderr, "load failed\n");
        nf_free_model (m);
        return 3;
    }
    NfModelParams p{};
    nf_get_params (m, &p);
    std::vector<int32_t> ctx;
    for (int i = 3; i < argc; ++i) ctx.push_back (std::atoi (argv[i]));
    std::vector<float> lg (p.vocab_size);
    if (nf_get_logits (m, ctx.data (), (int32_t) ctx.size (), lg.data ()) != NF_OK) {
        std::fprintf (stderr, "logits failed\n");
        nf_free_model (m);
        return 4;
    }
    FILE* f = std::fopen (argv[2], "wb");
    std::fwrite (lg.data (), 4, lg.size (), f);
    std::fclose (f);
    nf_free_model (m);
    return 0;
}
