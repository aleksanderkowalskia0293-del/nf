#pragma once
// =============================================================================
// NanoForge — BPE Tokenizer
// Minimal Byte-Pair Encoding tokenizer compatible with GPT-2 / LLaMA / tiktoken
// -derived style vocabularies.
//
// File format (.nft):
//   [magic:u32] [version:u32] [vocab_size:u32] [pad:u32]
//   Vocab entries:  [len:u16][bytes:u8*len]    (index = position)
//   Merge table:    [n_merges:u32]
//                   per merge: [a:u32][b:u32]   (merge(a,b) → a+1 in vocab)
//
// -----------------------------------------------------------------------------
// GPT-2 / tiktoken-style byte<->unicode escaping
// -----------------------------------------------------------------------------
// Many modern BPE tokenizers (GPT-2, GPT-NeoX, IBM Granite, and most
// tiktoken-derived vocabularies) do not store raw bytes directly in their
// vocabulary. Bytes that would be visually ambiguous or unsafe as literal
// vocabulary strings — space (0x20), newline (0x0A), and other control
// characters — are instead mapped to unused Unicode codepoints (space
// becomes U+0120 'Ġ', newline becomes U+010A 'Ċ', etc.) so every token can
// be represented as an ordinary, printable string.
//
// This mapping MUST be applied to raw input bytes before vocabulary lookup
// during encode(), and reversed during decode(). Skipping this step causes
// every space/newline/control-byte in real text to fail vocabulary lookup
// (falling through to <unk>), which in turn prevents nearly every
// word-boundary BPE merge from ever firing — silently producing a
// completely different (and wrong) token sequence for any real sentence,
// even though the vocabulary and merge table both load and "look" correct
// on inspection.
//
// Not every tokenizer uses this scheme (some genuinely store raw bytes),
// so NanoForge auto-detects it per-tokenizer: if the vocabulary contains
// the escaped space form ('Ġ') but NOT a literal space character, byte
// escaping is assumed to be in use.
// =============================================================================
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <sstream>
#include <functional>
#include <array>

namespace nf {

    static constexpr uint32_t NFT_MAGIC = 0x4E465446; // "NFTF"
    static constexpr uint32_t NFT_VERSION = 1;

    // Pair hash for unordered_map
    struct PairHash {
        size_t operator()(std::pair<int, int> const& p) const {
            return std::hash<int64_t>()((int64_t)p.first << 32 | (uint32_t)p.second);
        }
    };

    // ---------------------------------------------------------------------------
    // GPT-2 / tiktoken-style byte<->unicode escaping tables
    // ---------------------------------------------------------------------------
    namespace bpe_byte_escape {

        // Byte -> unicode codepoint mapping (identical construction to
        // HuggingFace's / OpenAI's canonical `bytes_to_unicode()`).
        inline std::array<int, 256> const& byte_to_unicode_table() {
            static std::array<int, 256> table = [] {
                std::array<int, 256> t{};
                std::vector<int> bs;
                for (int b = (int)'!'; b <= (int)'~'; ++b) bs.push_back(b);
                for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
                for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
                std::vector<int> cs = bs;
                int n = 0;
                for (int b = 0; b < 256; ++b) {
                    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                        bs.push_back(b);
                        cs.push_back(256 + n);
                        ++n;
                    }
                }
                for (size_t i = 0; i < bs.size(); ++i) t[bs[i]] = cs[i];
                return t;
                }();
            return table;
        }

        // Encode a single raw byte as its escaped UTF-8 string form.
        inline std::string byte_to_escaped_utf8(unsigned char b) {
            int cp = byte_to_unicode_table()[b];
            std::string out;
            if (cp < 0x80) {
                out += (char)cp;
            }
            else {
                // cp is always < 0x400 for this table, so at most 2 UTF-8 bytes.
                out += (char)(0xC0 | (cp >> 6));
                out += (char)(0x80 | (cp & 0x3F));
            }
            return out;
        }

        // Reverse mapping: unicode codepoint -> original byte value.
        inline std::unordered_map<int, int> const& unicode_to_byte_table() {
            static std::unordered_map<int, int> table = [] {
                std::unordered_map<int, int> t;
                auto const& fwd = byte_to_unicode_table();
                for (int b = 0; b < 256; ++b) t[fwd[b]] = b;
                return t;
                }();
            return table;
        }

    } // namespace bpe_byte_escape

    class Tokenizer {
    public:
        // ---- Special tokens ---------------------------------------------------
        int pad_id{ 0 };
        int bos_id{ 1 };
        int eos_id{ 2 };
        int unk_id{ 3 };

        // ---- Vocabulary -------------------------------------------------------
        std::vector<std::string>              vocab;           // id → string
        std::unordered_map<std::string, int>  vocab_index;     // string → id
        std::vector<std::pair<int, int>>       merges;          // BPE merge rules (ordered)
        std::unordered_map<std::pair<int, int>, int, PairHash> merge_map;  // pair -> merged token id
        // pair -> priority rank (lower = higher priority). O(1) lookup during
        // apply_merges() instead of an O(n) linear scan through `merges` --
        // with real vocabularies (50k-100k+ merges) the linear scan made
        // encoding a single short prompt take tens of seconds to minutes.
        std::unordered_map<std::pair<int, int>, int, PairHash> merge_rank;

        // Whether this vocabulary uses GPT-2/tiktoken-style byte escaping.
        // Auto-detected in load() / init_byte_vocab().
        bool uses_byte_escaping{ false };

        void detect_byte_escaping() {
            bool has_literal_space = vocab_index.count(" ") > 0;
            std::string escaped_space = bpe_byte_escape::byte_to_escaped_utf8(' ');
            bool has_escaped_space = vocab_index.count(escaped_space) > 0;
            uses_byte_escaping = has_escaped_space && !has_literal_space;
        }

        // ---- Init from scratch (for testing / bootstrap) ---------------------
        void init_byte_vocab() {
            // First 256 tokens = raw bytes, then special tokens
            vocab.clear();
            vocab_index.clear();

            auto add = [&](std::string s) {
                vocab_index[s] = static_cast<int>(vocab.size());
                vocab.push_back(s);
                };
            add("<pad>");
            add("<bos>");
            add("<eos>");
            add("<unk>");

            for (int i = 0; i < 256; ++i) {
                std::string s = std::string(1, (char)i);
                add(s);
            }

            detect_byte_escaping();  // will be false for this plain-byte vocab
        }

        int vocab_size() const { return static_cast<int>(vocab.size()); }

        // ---- Encode -----------------------------------------------------------
        std::vector<int> encode(std::string const& text, bool add_bos = false) const {
            std::vector<int> ids;
            if (add_bos) ids.push_back(bos_id);

            // Byte-level tokenization first.
            //
            // If this vocabulary uses GPT-2/tiktoken-style byte escaping
            // (detected in load()), each raw input byte must be converted to
            // its escaped Unicode form BEFORE lookup -- e.g. a literal space
            // (0x20) becomes 'Ġ' (U+0120) because that is how the vocabulary
            // actually stores it. Without this, every space/newline/control
            // byte in real text falls through to <unk>, and essentially all
            // word-boundary BPE merges never fire.
            std::vector<int> tokens;
            tokens.reserve(text.size());
            for (unsigned char c : text) {
                std::string s = uses_byte_escaping
                    ? bpe_byte_escape::byte_to_escaped_utf8(c)
                    : std::string(1, (char)c);
                auto it = vocab_index.find(s);
                tokens.push_back(it != vocab_index.end() ? it->second : unk_id);
            }

            // Apply BPE merges
            tokens = apply_merges(tokens);

            ids.insert(ids.end(), tokens.begin(), tokens.end());
            return ids;
        }

        // ---- Decode -----------------------------------------------------------
        std::string decode(std::vector<int> const& ids, bool skip_special = true) const {
            std::string escaped_result;
            for (int id : ids) {
                if (id < 0 || id >= (int)vocab.size()) continue;
                if (skip_special && (id == pad_id || id == bos_id || id == eos_id)) continue;
                escaped_result += vocab[id];
            }

            if (!uses_byte_escaping) return escaped_result;

            // Reverse the byte escaping: walk the UTF-8 string, decode each
            // codepoint, map it back through unicode_to_byte_table(), and
            // emit the original raw byte. Without this, output would show
            // literal 'Ġ'/'Ċ' etc. instead of spaces/newlines.
            return unescape_bytes(escaped_result);
        }

        std::string decode_token(int id) const {
            if (id < 0 || id >= (int)vocab.size()) return "<unk>";
            if (!uses_byte_escaping) return vocab[id];
            return unescape_bytes(vocab[id]);
        }

    private:
        // Decode a UTF-8-encoded, byte-escaped string back to raw bytes by
        // mapping each Unicode codepoint through unicode_to_byte_table().
        // Codepoints not present in the reverse table are passed through as
        // their raw UTF-8 encoding, to fail safe rather than silently drop data.
        static std::string unescape_bytes(std::string const& s) {
            std::string out;
            out.reserve(s.size());
            auto const& rev = bpe_byte_escape::unicode_to_byte_table();

            size_t i = 0;
            while (i < s.size()) {
                unsigned char c0 = (unsigned char)s[i];
                int cp; int len;
                if (c0 < 0x80) { cp = c0; len = 1; }
                else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size())
                {
                    cp = ((c0 & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F); len = 2;
                }
                else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size())
                {
                    cp = ((c0 & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6)
                        | ((unsigned char)s[i + 2] & 0x3F); len = 3;
                }
                else { cp = c0; len = 1; }  // invalid/unexpected lead byte, pass through

                auto it = rev.find(cp);
                if (it != rev.end()) {
                    out += (char)(unsigned char)it->second;
                }
                else {
                    out.append(s, i, len);
                }
                i += len;
            }
            return out;
        }

    public:
        // ---- File I/O --------------------------------------------------------
        void save(std::string const& path) const {
            std::ofstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("Tokenizer: cannot write '" + path + "'");

            uint32_t vs = vocab_size(), nm = static_cast<uint32_t>(merges.size()), pad = 0;
            f.write(reinterpret_cast<char const*>(&NFT_MAGIC), 4);
            f.write(reinterpret_cast<char const*>(&NFT_VERSION), 4);
            f.write(reinterpret_cast<char const*>(&vs), 4);
            f.write(reinterpret_cast<char const*>(&pad), 4);

            for (auto const& s : vocab) {
                uint16_t l = static_cast<uint16_t>(s.size());
                f.write(reinterpret_cast<char const*>(&l), 2);
                f.write(s.data(), l);
            }

            f.write(reinterpret_cast<char const*>(&nm), 4);
            for (auto const& m : merges) {
                uint32_t a = m.first, b = m.second;
                f.write(reinterpret_cast<char const*>(&a), 4);
                f.write(reinterpret_cast<char const*>(&b), 4);
            }
        }

        void load(std::string const& path) {
            std::ifstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("Tokenizer: cannot open '" + path + "'");

            uint32_t magic, version, vs, pad;
            f.read(reinterpret_cast<char*>(&magic), 4);
            f.read(reinterpret_cast<char*>(&version), 4);
            f.read(reinterpret_cast<char*>(&vs), 4);
            f.read(reinterpret_cast<char*>(&pad), 4);

            if (magic != NFT_MAGIC)
                throw std::runtime_error("Tokenizer: bad magic");

            vocab.resize(vs);
            vocab_index.clear();
            for (uint32_t i = 0; i < vs; ++i) {
                uint16_t l; f.read(reinterpret_cast<char*>(&l), 2);
                vocab[i].resize(l);
                f.read(vocab[i].data(), l);
                vocab_index[vocab[i]] = i;
            }

            uint32_t nm; f.read(reinterpret_cast<char*>(&nm), 4);
            merges.resize(nm);
            merge_map.clear();
            merge_rank.clear();
            merge_rank.reserve(nm);
            for (uint32_t i = 0; i < nm; ++i) {
                uint32_t a, b;
                f.read(reinterpret_cast<char*>(&a), 4);
                f.read(reinterpret_cast<char*>(&b), 4);
                merges[i] = { (int)a, (int)b };
                merge_rank[{(int)a, (int)b}] = (int)i;
                // merged token id: find vocab entry for vocab[a]+vocab[b]
                std::string merged = vocab[a] + vocab[b];
                auto it = vocab_index.find(merged);
                if (it != vocab_index.end())
                    merge_map[{(int)a, (int)b}] = it->second;
            }

            detect_byte_escaping();
        }

        // ---- Build a minimal test tokenizer (character-level fallback) --------
        static Tokenizer make_char_level(std::string const& chars) {
            Tokenizer t;
            t.vocab.clear();
            t.vocab_index.clear();
            auto add = [&](std::string s) {
                t.vocab_index[s] = (int)t.vocab.size();
                t.vocab.push_back(s);
                };
            add("<pad>"); add("<bos>"); add("<eos>"); add("<unk>");
            for (char c : chars) {
                std::string s(1, c);
                if (t.vocab_index.find(s) == t.vocab_index.end()) add(s);
            }
            t.pad_id = 0; t.bos_id = 1; t.eos_id = 2; t.unk_id = 3;
            t.detect_byte_escaping();
            return t;
        }

    private:
        std::vector<int> apply_merges(std::vector<int> tokens) const {
            if (merges.empty()) return tokens;

            bool changed = true;
            while (changed && tokens.size() > 1) {
                changed = false;
                // Find the highest-priority (lowest rank) applicable merge.
                // O(1) rank lookup via merge_rank -- see the field comment
                // above for why this matters at real vocabulary scale.
                int best_pos = -1;
                int best_rank = (int)merges.size();
                int best_id = -1;

                for (int i = 0; i + 1 < (int)tokens.size(); ++i) {
                    auto rit = merge_rank.find({ tokens[i], tokens[i + 1] });
                    if (rit == merge_rank.end()) continue;
                    int rank = rit->second;
                    if (rank < best_rank) {
                        auto mit = merge_map.find({ tokens[i], tokens[i + 1] });
                        if (mit == merge_map.end()) continue;  // rank known but no target id
                        best_rank = rank;
                        best_pos = i;
                        best_id = mit->second;
                    }
                }

                if (best_pos >= 0) {
                    tokens[best_pos] = best_id;
                    tokens.erase(tokens.begin() + best_pos + 1);
                    changed = true;
                }
            }
            return tokens;
        }
    };

} // namespace nf