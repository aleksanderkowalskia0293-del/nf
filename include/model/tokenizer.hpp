#pragma once
// =============================================================================
// NanoForge — BPE Tokenizer
// Minimal Byte-Pair Encoding tokenizer compatible with GPT-2 / LLaMA style.
//
// File format (.nft):
//   [magic:u32] [version:u32] [vocab_size:u32] [pad:u32]
//   Vocab entries:  [len:u16][bytes:u8*len]    (index = position)
//   Merge table:    [n_merges:u32]
//                   per merge: [a:u32][b:u32]   (merge(a,b) → a+1 in vocab)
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

namespace nf {

static constexpr uint32_t NFT_MAGIC   = 0x4E465446; // "NFTF"
static constexpr uint32_t NFT_VERSION = 1;

// Pair hash for unordered_map
struct PairHash {
    size_t operator()(std::pair<int,int> const& p) const {
        return std::hash<int64_t>()((int64_t)p.first << 32 | (uint32_t)p.second);
    }
};

class Tokenizer {
public:
    // ---- Special tokens ---------------------------------------------------
    int pad_id{0};
    int bos_id{1};
    int eos_id{2};
    int unk_id{3};

    // ---- Vocabulary -------------------------------------------------------
    std::vector<std::string>              vocab;           // id → string
    std::unordered_map<std::string, int>  vocab_index;     // string → id
    std::vector<std::pair<int,int>>       merges;          // BPE merge rules (ordered)
    std::unordered_map<std::pair<int,int>, int, PairHash> merge_map; // fast lookup

    // ---- Init from scratch (for testing / bootstrap) ---------------------
    void init_byte_vocab() {
        // First 256 tokens = raw bytes, then special tokens
        vocab.clear();
        vocab_index.clear();

        // Special tokens
        auto add = [&](std::string s) {
            vocab_index[s] = static_cast<int>(vocab.size());
            vocab.push_back(s);
        };
        add("<pad>");
        add("<bos>");
        add("<eos>");
        add("<unk>");

        // 256 byte tokens
        for (int i = 0; i < 256; ++i) {
            std::string s = std::string(1, (char)i);
            add(s);
        }
    }

    int vocab_size() const { return static_cast<int>(vocab.size()); }

    // ---- Encode -----------------------------------------------------------
    std::vector<int> encode(std::string const& text, bool add_bos = false) const {
        std::vector<int> ids;
        if (add_bos) ids.push_back(bos_id);

        // Byte-level tokenization first
        std::vector<int> tokens;
        tokens.reserve(text.size());
        for (unsigned char c : text) {
            std::string s(1, (char)c);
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
        std::string result;
        for (int id : ids) {
            if (id < 0 || id >= (int)vocab.size()) continue;
            if (skip_special && (id == pad_id || id == bos_id || id == eos_id)) continue;
            result += vocab[id];
        }
        return result;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)vocab.size()) return "<unk>";
        return vocab[id];
    }

    // ---- File I/O --------------------------------------------------------
    void save(std::string const& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Tokenizer: cannot write '" + path + "'");

        uint32_t vs = vocab_size(), nm = static_cast<uint32_t>(merges.size()), pad = 0;
        f.write(reinterpret_cast<char const*>(&NFT_MAGIC),   4);
        f.write(reinterpret_cast<char const*>(&NFT_VERSION), 4);
        f.write(reinterpret_cast<char const*>(&vs),          4);
        f.write(reinterpret_cast<char const*>(&pad),         4);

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
        f.read(reinterpret_cast<char*>(&magic),   4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&vs),      4);
        f.read(reinterpret_cast<char*>(&pad),     4);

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
        for (uint32_t i = 0; i < nm; ++i) {
            uint32_t a, b;
            f.read(reinterpret_cast<char*>(&a), 4);
            f.read(reinterpret_cast<char*>(&b), 4);
            merges[i] = {(int)a, (int)b};
            // merged token id: find vocab entry for vocab[a]+vocab[b]
            std::string merged = vocab[a] + vocab[b];
            auto it = vocab_index.find(merged);
            if (it != vocab_index.end())
                merge_map[{(int)a, (int)b}] = it->second;
        }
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
        return t;
    }

private:
    std::vector<int> apply_merges(std::vector<int> tokens) const {
        if (merges.empty()) return tokens;

        bool changed = true;
        while (changed && tokens.size() > 1) {
            changed = false;
            // Find the highest-priority (lowest index) applicable merge
            int best_pos  = -1;
            int best_rank = (int)merges.size();
            int best_id   = -1;

            for (int i = 0; i + 1 < (int)tokens.size(); ++i) {
                auto it = merge_map.find({tokens[i], tokens[i+1]});
                if (it != merge_map.end()) {
                    // Find rank of this merge in merges list
                    for (int r = 0; r < (int)merges.size(); ++r) {
                        if (merges[r].first == tokens[i] && merges[r].second == tokens[i+1]) {
                            if (r < best_rank) {
                                best_rank = r;
                                best_pos  = i;
                                best_id   = it->second;
                            }
                            break;
                        }
                    }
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
