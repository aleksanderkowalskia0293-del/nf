// diagnose_merge_map.cpp — Check how many merges in a .nft file are
// actually usable at encode time, and report the tokenizer's detected
// byte-escaping mode.
//
// Build:
//   g++ -std=c++17 -O2 -mavx -pthread -I include -I include\model
//       diagnose_merge_map.cpp -o diagnose_merge_map.exe
//
// Usage:
//   diagnose_merge_map.exe <tokenizer.nft>
#include "tokenizer.hpp"
#include <cstdio>

int main (int argc, char** argv) {
    if (argc < 2) {
        printf ("Usage: %s <tokenizer.nft>\n", argv[0]);
        return 1;
    }

    nf::Tokenizer tok;
    tok.load (argv[1]);

    printf ("vocab_size = %d\n", tok.vocab_size ());
    printf ("merges.size() (loaded pairs) = %zu\n", tok.merges.size ());
    printf ("merge_map.size() (usable at encode time) = %zu\n", tok.merge_map.size ());
    printf ("uses_byte_escaping = %s\n\n", tok.uses_byte_escaping ? "true" : "false");

    if (tok.merges.size () > 0) {
        float pct = 100.0f * tok.merge_map.size () / tok.merges.size ();
        printf ("Percentage of merges actually usable: %.2f%%\n", pct);
    }

    printf ("\nFirst 10 merges (pair -> found in merge_map?):\n");
    int shown = 0;
    for (size_t i = 0; i < tok.merges.size () && shown < 10; ++i, ++shown) {
        auto [a, b] = tok.merges[i];
        auto it = tok.merge_map.find ({a, b});
        bool found = (it != tok.merge_map.end ());
        printf ("  [%zu] (%d,%d) = (%s, %s)  ->  %s\n",
                i, a, b,
                tok.decode_token (a).c_str (), tok.decode_token (b).c_str (),
                found ? "FOUND" : "MISSING");
    }

    return 0;
}