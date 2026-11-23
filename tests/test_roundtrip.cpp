// test_roundtrip.cpp — Verify encode() followed by decode() reproduces
// the original text exactly, for a given .nft file.
//
// Build:
//   g++ -std=c++17 -O2 -mavx -pthread -I include -I include\model
//       test_roundtrip.cpp -o test_roundtrip.exe
//
// Usage:
//   test_roundtrip.exe <tokenizer.nft> ["text to test"]
#include "tokenizer.hpp"
#include <cstdio>
#include <string>

int main (int argc, char** argv) {
    if (argc < 2) {
        printf ("Usage: %s <tokenizer.nft> [\"text\"]\n", argv[0]);
        return 1;
    }

    std::string original = (argc >= 3) ? argv[2] : "int main() {";

    nf::Tokenizer tok;
    tok.load (argv[1]);

    auto ids = tok.encode (original, false);
    std::string decoded = tok.decode (ids, true);

    printf ("Original: %s\n", original.c_str ());
    printf ("Decoded:  %s\n", decoded.c_str ());
    printf ("Round-trip match: %s\n",
            (original == decoded) ? "PASS" : "FAIL (see diff below)");

    if (original != decoded) {
        printf ("Original bytes: ");
        for (unsigned char c : original) printf ("%02X ", c);
        printf ("\nDecoded  bytes: ");
        for (unsigned char c : decoded) printf ("%02X ", c);
        printf ("\n");
    }

    return (original == decoded) ? 0 : 1;
}