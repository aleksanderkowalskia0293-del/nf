// =============================================================================
// NanoForge Tests — nf_cli chat helpers (templates, stop filtering, history
// trimming, ensemble synthesis). Pure logic: no model, no tokenizer.
// =============================================================================
#include "../tools/chat_util.hpp"
#include <iostream>
#include <sstream>

using namespace nfchat;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                \
    do {                                                           \
        if (!(cond)) {                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " #cond "\n"; \
            ++g_fail;                                              \
        }                                                          \
        else                                                       \
            ++g_pass;                                              \
    } while (0)

// Word-count "tokenizer": deterministic and easy to reason about.
static int words (std::string const& s) {
    std::istringstream is (s);
    std::string w;
    int n = 0;
    while (is >> w) ++n;
    return n;
}

static void test_parse_template () {
    TemplateKind k;
    CHECK (parse_template ("plain", k) && k == TemplateKind::PLAIN);
    CHECK (parse_template ("chatml", k) && k == TemplateKind::CHATML);
    CHECK (parse_template ("llama2", k) && k == TemplateKind::LLAMA2);
    CHECK (!parse_template ("nope", k));
    CHECK (std::string (template_name (TemplateKind::CHATML)) == "chatml");
}

static void test_render () {
    std::vector<Turn> h = {{"hi", "hello"}, {"how are you", "fine"}};
    CHECK (render (TemplateKind::PLAIN, "", {}, "yo") == "User: yo\nAssistant:");
    CHECK (render (TemplateKind::PLAIN, "Be brief.", h, "bye") ==
           "Be brief.\n\nUser: hi\nAssistant: hello\nUser: how are you\nAssistant: fine\n"
           "User: bye\nAssistant:");

    CHECK (render (TemplateKind::CHATML, "S", {}, "q") ==
           "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n");
    std::string c = render (TemplateKind::CHATML, "", {{"a", "b"}}, "c");
    CHECK (c == "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n"
                "<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n");

    // llama2: system only inside the FIRST [INST]
    CHECK (render (TemplateKind::LLAMA2, "S", {}, "q") == "[INST] <<SYS>>\nS\n<</SYS>>\n\nq [/INST]");
    std::string l = render (TemplateKind::LLAMA2, "S", {{"a", "b"}}, "c");
    CHECK (l == "[INST] <<SYS>>\nS\n<</SYS>>\n\na [/INST] b </s><s>[INST] c [/INST]");
    CHECK (l.find ("<<SYS>>", l.find ("<<SYS>>") + 1) == std::string::npos);

    CHECK (default_stops (TemplateKind::PLAIN).size () == 1);
    CHECK (default_stops (TemplateKind::CHATML)[0] == "<|im_end|>");
}

static void test_stream_filter_basic () {
    std::string printed;
    StreamFilter f ({"\nUser:"}, [&] (std::string const& s) { printed += s; });
    CHECK (f.feed (" ")); // leading whitespace-only piece ignored
    CHECK (f.feed (" Hello"));
    CHECK (f.feed (" world"));
    f.finish ();
    CHECK (printed == "Hello world");
    CHECK (f.text () == "Hello world");
    CHECK (!f.stopped ());
}

static void test_stream_filter_stop_split_across_tokens () {
    // The marker arrives in pieces; none of it may ever be printed.
    std::string printed;
    StreamFilter f ({"\nUser:"}, [&] (std::string const& s) { printed += s; });
    CHECK (f.feed ("Sure."));
    CHECK (f.feed ("\n"));
    CHECK (printed.find ('\n') == std::string::npos); // held back
    CHECK (f.feed ("Us"));
    CHECK (f.feed ("er"));
    CHECK (!f.feed (":")); // marker complete -> stop
    CHECK (f.stopped ());
    CHECK (!f.feed ("ignored")); // nothing more accepted
    f.finish ();
    CHECK (printed == "Sure.");
    CHECK (f.text () == "Sure.");
    CHECK (printed.find ("User") == std::string::npos);
}

static void test_stream_filter_false_alarm () {
    // "\nUs" looks like the start of the marker but is not -> must still be shown.
    std::string printed;
    StreamFilter f ({"\nUser:"}, [&] (std::string const& s) { printed += s; });
    f.feed ("a");
    f.feed ("\nUs");
    f.feed ("ing it");
    f.finish ();
    CHECK (printed == "a\nUsing it");
    CHECK (f.text () == "a\nUsing it");
}

static void test_stream_filter_multi_stop_and_trailing () {
    std::string printed;
    StreamFilter f ({"</s>", "[INST]"}, [&] (std::string const& s) { printed += s; });
    f.feed ("Done  ");
    f.feed ("[IN");
    CHECK (!f.feed ("ST] more"));
    f.finish ();
    CHECK (f.text () == "Done"); // stop cut + trailing whitespace trimmed
    CHECK (printed.find ("[IN") == std::string::npos);

    StreamFilter g ({}, nullptr); // no stops, no sink: just collects
    g.feed ("x");
    g.feed ("y");
    g.finish ();
    CHECK (g.text () == "xy");
}

static void test_fit_history_trims_oldest () {
    std::vector<Turn> h = {{"one two", "three four"}, {"five six", "seven eight"}, {"nine ten", "eleven twelve"}};
    // Fits untouched
    {
        auto hh = h;
        auto r = fit_history (TemplateKind::PLAIN, "", hh, "q", 1000, words);
        CHECK (r.ok && r.trimmed == 0 && hh.size () == 3);
    }
    // Needs the oldest turn(s) dropped; newest kept
    {
        auto hh = h;
        int full = words (render (TemplateKind::PLAIN, "", h, "q"));
        auto r = fit_history (TemplateKind::PLAIN, "", hh, "q", full - 1, words);
        CHECK (r.ok && r.trimmed >= 1 && r.tokens <= full - 1);
        CHECK (hh.size () == 3 - (size_t) r.trimmed);
        CHECK (hh.back ().user == "nine ten"); // newest survives
        CHECK (r.prompt.find ("one two") == std::string::npos);
    }
    // System prompt and new message alone too big -> not ok, history emptied
    {
        auto hh = h;
        auto r = fit_history (TemplateKind::PLAIN, "sys sys sys", hh, "a b c d e f g", 3, words);
        CHECK (!r.ok && !r.count_error && hh.empty ());
    }
    // Counter failure is reported, not mistaken for "too long"
    {
        auto hh = h;
        auto r = fit_history (TemplateKind::PLAIN, "", hh, "q", 1000, [] (std::string const&) { return -1; });
        CHECK (!r.ok && r.count_error && hh.size () == 3);
    }
}

static void test_utf8_truncate () {
    std::string s = "ab\xC3\xA9\xC3\xA9"; // a b é é  (6 bytes)
    CHECK (utf8_truncate (s, 100) == s);
    CHECK (utf8_truncate (s, 3) == "ab"); // would cut é in half -> back off
    CHECK (utf8_truncate (s, 4) == "ab\xC3\xA9");
    CHECK (utf8_truncate ("", 0).empty ());
}

static void test_synthesis () {
    std::string m = build_synthesis_message ("What is 2+2?", {"It is 4.", "Four."});
    CHECK (m.find ("What is 2+2?") == 0);
    CHECK (m.find ("[Draft 1]\nIt is 4.") != std::string::npos);
    CHECK (m.find ("[Draft 2]\nFour.") != std::string::npos);
    CHECK (m.find ("2 draft answers") != std::string::npos);
    CHECK (m.find ("Combine the best ideas") != std::string::npos);

    std::string big (2000, 'x');
    for (size_t i = 0; i < big.size (); i += 6) big[i] = ' '; // ~330 "words"
    std::vector<std::string> drafts = {big, big};
    std::vector<Turn> h = {{"old q", "old a"}, {"recent q", "recent a"}};

    // Roomy budget: nothing touched
    {
        auto hh = h;
        auto r = fit_synthesis (TemplateKind::PLAIN, "", hh, "q", drafts, 100000, words);
        CHECK (r.ok && r.trimmed_turns == 0 && r.shrink_rounds == 0 && hh.size () == 2);
    }
    // Tight budget: old history goes first, then drafts get shortened
    {
        auto hh = h;
        int budget = 250;
        auto r = fit_synthesis (TemplateKind::PLAIN, "", hh, "q", drafts, budget, words);
        CHECK (r.ok);
        CHECK (words (r.prompt) <= budget);
        CHECK (r.trimmed_turns == 2); // history dropped before drafts shrank
        CHECK (r.shrink_rounds >= 1);
        CHECK (r.prompt.find ("Combine the best ideas") != std::string::npos); // instruction kept
    }
    // Impossible budget -> not ok
    {
        auto hh = h;
        auto r = fit_synthesis (TemplateKind::PLAIN, "", hh, "q", drafts, 5, words);
        CHECK (!r.ok && !r.count_error);
    }
}

int main () {
    std::cout << "=== NanoForge Chat Helper Tests ===\n";
    struct T {
        const char* n;
        void (*f) ();
    } tests[] = {
        {"parse_template", test_parse_template},
        {"render", test_render},
        {"stream_filter_basic", test_stream_filter_basic},
        {"stream_filter_stop_split_across_tokens", test_stream_filter_stop_split_across_tokens},
        {"stream_filter_false_alarm", test_stream_filter_false_alarm},
        {"stream_filter_multi_stop_and_trailing", test_stream_filter_multi_stop_and_trailing},
        {"fit_history_trims_oldest", test_fit_history_trims_oldest},
        {"utf8_truncate", test_utf8_truncate},
        {"synthesis", test_synthesis},
    };
    for (auto& t : tests) {
        int before = g_fail;
        std::cout << "  START " << t.n << "\n";
        t.f ();
        std::cout << "  " << (g_fail == before ? "ok   " : "FAIL ") << " " << t.n << "\n";
    }
    std::cout << "Results: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}
