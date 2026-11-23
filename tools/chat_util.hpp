#pragma once
// =============================================================================
// nf_cli chat — pure helpers (no model, no I/O), so they can be unit-tested:
//   * chat templates (plain / chatml / llama2) -> prompt string
//   * StreamFilter: streams a reply, withholding text that might turn out to
//     be the start of a stop marker, and cuts the reply at the marker
//   * history trimming: drop the oldest turns until the prompt fits a token
//     budget
//   * ensemble synthesis: build the "merge these drafts" message and shrink
//     the drafts if the merge prompt would not fit
// The token counter is injected (CountFn) so tests need no tokenizer.
// =============================================================================
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

namespace nfchat {

struct Turn {
    std::string user;
    std::string assistant;
};

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------
enum class TemplateKind { PLAIN,
                          CHATML,
                          LLAMA2 };

inline bool parse_template (std::string const& name, TemplateKind& out) {
    if (name == "plain") {
        out = TemplateKind::PLAIN;
        return true;
    }
    if (name == "chatml") {
        out = TemplateKind::CHATML;
        return true;
    }
    if (name == "llama2") {
        out = TemplateKind::LLAMA2;
        return true;
    }
    return false;
}

inline const char* template_name (TemplateKind k) {
    switch (k) {
        case TemplateKind::PLAIN: return "plain";
        case TemplateKind::CHATML: return "chatml";
        case TemplateKind::LLAMA2: return "llama2";
    }
    return "?";
}

// Text that marks "the assistant's turn is over" for each template. The reply
// is cut at the first occurrence and generation is stopped.
inline std::vector<std::string> default_stops (TemplateKind k) {
    switch (k) {
        case TemplateKind::PLAIN: return {"\nUser:"};
        case TemplateKind::CHATML: return {"<|im_end|>", "<|im_start|>"};
        case TemplateKind::LLAMA2: return {"</s>", "[INST]"};
    }
    return {};
}

// Full prompt for: [system] + history + a new user message + an OPEN
// assistant turn (the model continues from there). A BOS token is added by the
// tokenizer call, so none is written here.
inline std::string render (TemplateKind k, std::string const& system,
                           std::vector<Turn> const& history, std::string const& user) {
    std::string out;
    switch (k) {
        case TemplateKind::PLAIN:
            if (!system.empty ()) out += system + "\n\n";
            for (auto const& t : history)
                out += "User: " + t.user + "\nAssistant: " + t.assistant + "\n";
            out += "User: " + user + "\nAssistant:";
            break;
        case TemplateKind::CHATML:
            if (!system.empty ()) out += "<|im_start|>system\n" + system + "<|im_end|>\n";
            for (auto const& t : history)
                out += "<|im_start|>user\n" + t.user + "<|im_end|>\n<|im_start|>assistant\n" +
                       t.assistant + "<|im_end|>\n";
            out += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
            break;
        case TemplateKind::LLAMA2: {
            // The system prompt lives inside the FIRST [INST] block only.
            std::string sys = system.empty () ? "" : "<<SYS>>\n" + system + "\n<</SYS>>\n\n";
            for (size_t i = 0; i < history.size (); ++i)
                out += "[INST] " + (i == 0 ? sys : std::string ()) + history[i].user +
                       " [/INST] " + history[i].assistant + " </s><s>";
            out += "[INST] " + (history.empty () ? sys : std::string ()) + user + " [/INST]";
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// StreamFilter
//
// Feed it the text of each generated token. It
//   * drops leading whitespace (the model's first token is usually " word"),
//   * forwards text to `sink` as soon as it is certain not to be part of a
//     stop marker — it holds back the last (longest_stop - 1) bytes, because a
//     marker such as "\nUser:" arrives split across several tokens and must
//     never be shown even briefly,
//   * on a complete marker, discards it (and anything after), reports "stop".
// text() is the accepted reply with trailing whitespace removed.
// ---------------------------------------------------------------------------
class StreamFilter {
public:
    using Sink = std::function<void (std::string const&)>;

    StreamFilter () = default;
    explicit StreamFilter (std::vector<std::string> stops, Sink sink = nullptr)
        : sink_ (std::move (sink)) {
        for (auto& s : stops)
            if (!s.empty ()) {
                hold_ = std::max (hold_, s.size () - 1);
                stops_.push_back (std::move (s));
            }
    }

    // Returns true to keep generating, false once a stop marker completed.
    bool feed (const char* piece) {
        if (stopped_) return false;
        std::string s = piece ? piece : "";
        if (!started_) {
            size_t i = s.find_first_not_of (" \t\r\n");
            if (i == std::string::npos) return true; // still only whitespace
            s.erase (0, i);
            started_ = true;
        }
        if (s.empty ()) return true;

        text_ += s;
        pending_ += s;

        size_t best = std::string::npos;
        for (auto const& stop : stops_) best = std::min (best, pending_.find (stop));
        if (best != std::string::npos) {
            emit (pending_.substr (0, best));
            text_.resize (text_.size () - (pending_.size () - best));
            pending_.clear ();
            stopped_ = true;
            return false;
        }
        if (pending_.size () > hold_) {
            size_t n = pending_.size () - hold_;
            emit (pending_.substr (0, n));
            pending_.erase (0, n);
        }
        return true;
    }

    // Call once after generation ends: flushes held-back text.
    void finish () {
        if (!stopped_ && !pending_.empty ()) {
            emit (pending_);
            pending_.clear ();
        }
        size_t e = text_.find_last_not_of (" \t\r\n");
        text_.erase (e == std::string::npos ? 0 : e + 1);
    }

    std::string const& text () const { return text_; }
    bool stopped () const { return stopped_; }

private:
    void emit (std::string const& s) const {
        if (sink_ && !s.empty ()) sink_ (s);
    }

    std::vector<std::string> stops_;
    Sink sink_;
    size_t hold_{0};
    std::string pending_;
    std::string text_;
    bool started_{false};
    bool stopped_{false};
};

// ---------------------------------------------------------------------------
// History trimming
// ---------------------------------------------------------------------------
// Token counter: returns the number of tokens of `prompt`, or < 0 on error.
using CountFn = std::function<int (std::string const&)>;

struct FitResult {
    bool ok{false};
    bool count_error{false}; // the token counter failed
    int trimmed{0};          // turns dropped from the front of history
    int tokens{0};           // tokens of the final prompt
    std::string prompt;
};

// Drops the OLDEST turns from `history` (in place) until
// render(system, history, user) fits `budget` tokens. The system prompt and
// the new user message are never dropped; ok == false if they alone do not fit.
inline FitResult fit_history (TemplateKind k, std::string const& system,
                              std::vector<Turn>& history, std::string const& user,
                              int budget, CountFn const& count) {
    FitResult r;
    // Drop the fewest OLDEST turns that make the prompt fit. Token count is
    // monotonic in the number of dropped turns, so binary search it:
    // O(log turns) render+tokenize passes instead of one per dropped turn.
    auto eval = [&] (size_t drop, std::string& prompt, int& tokens) {
        std::vector<Turn> h (history.begin () + (std::ptrdiff_t) drop, history.end ());
        prompt = render (k, system, h, user);
        tokens = count (prompt);
    };

    r.prompt = render (k, system, history, user);
    r.tokens = count (r.prompt);
    if (r.tokens < 0) {
        r.count_error = true;
        return r;
    }
    if (r.tokens <= budget) {
        r.ok = true;
        return r;
    }
    if (history.empty ()) return r;

    const size_t H = history.size ();
    std::string p_hi;
    int t_hi = 0;
    eval (H, p_hi, t_hi); // everything dropped
    if (t_hi < 0) {
        r.count_error = true;
        return r;
    }
    if (t_hi > budget) { // even the bare prompt does not fit
        history.clear ();
        r.trimmed = (int) H;
        r.prompt = std::move (p_hi);
        r.tokens = t_hi;
        return r;
    }
    size_t lo = 1, hi = H; // smallest drop in [lo, hi] that fits
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        std::string p;
        int t = 0;
        eval (mid, p, t);
        if (t < 0) {
            r.count_error = true;
            return r;
        }
        if (t <= budget) {
            hi = mid;
            p_hi = std::move (p);
            t_hi = t;
        }
        else { lo = mid + 1; }
    }
    if (hi == H) { /* p_hi / t_hi already describe dropping everything */
    }
    history.erase (history.begin (), history.begin () + (std::ptrdiff_t) hi);
    r.trimmed = (int) hi;
    r.prompt = std::move (p_hi);
    r.tokens = t_hi;
    r.ok = true;
    return r;
}

// ---------------------------------------------------------------------------
// Ensemble synthesis ("run the same prompt N times, then merge the ideas")
// ---------------------------------------------------------------------------
inline std::string build_synthesis_message (std::string const& question,
                                            std::vector<std::string> const& drafts) {
    std::string m = question + "\n\nHere are " + std::to_string (drafts.size ()) +
                    " draft answers to the question above.\n";
    for (size_t i = 0; i < drafts.size (); ++i)
        m += "\n[Draft " + std::to_string (i + 1) + "]\n" + drafts[i] + "\n";
    m += "\nCombine the best ideas from all drafts into one final answer. Keep the points "
         "the drafts agree on, include useful points that appear in only one of them, "
         "resolve any contradictions, and do not mention the drafts.";
    return m;
}

// Cut `s` to at most `max_bytes` without splitting a UTF-8 sequence.
inline std::string utf8_truncate (std::string const& s, size_t max_bytes) {
    if (s.size () <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char> (s[n]) & 0xC0) == 0x80) --n;
    return s.substr (0, n);
}

struct SynthFit {
    bool ok{false};
    bool count_error{false};
    int trimmed_turns{0}; // history turns dropped (from the COPY)
    int shrink_rounds{0}; // times the drafts were cut to 3/4 length
    std::string prompt;
};

// Builds the merge prompt and makes it fit `budget`: first by dropping old
// history from `history` (pass a COPY — the real conversation memory should
// not lose turns just because one merge prompt is large), then by shortening
// every draft by a quarter, repeatedly (at most 12 times).
inline SynthFit fit_synthesis (TemplateKind k, std::string const& system,
                               std::vector<Turn>& history, std::string const& question,
                               std::vector<std::string> drafts, int budget,
                               CountFn const& count) {
    SynthFit r;
    for (int round = 0; round <= 12; ++round) {
        FitResult f = fit_history (k, system, history,
                                   build_synthesis_message (question, drafts), budget, count);
        r.trimmed_turns += f.trimmed;
        if (f.count_error) {
            r.count_error = true;
            return r;
        }
        if (f.ok) {
            r.ok = true;
            r.prompt = std::move (f.prompt);
            r.shrink_rounds = round;
            return r;
        }
        for (auto& d : drafts) d = utf8_truncate (d, d.size () * 3 / 4);
    }
    return r;
}

} // namespace nfchat
