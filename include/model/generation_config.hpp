#pragma once
// =============================================================================
// NanoForge — GenerationConfig
// Extracted here so transformer.hpp and nanoforge_api.cpp can both include it
// without circular dependency.
// =============================================================================
#include <functional>

namespace nf {

struct GenerationConfig {
    int   max_new_tokens = 128;
    float temperature    = 0.8f;
    float top_p          = 0.9f;
    int   top_k          = 50;
    bool  do_sample      = true;
    // Optional streaming callback: called after each new token is sampled.
    // Returning false stops generation early.
    std::function<bool(int /*token_id*/)> on_token;
};

} // namespace nf
