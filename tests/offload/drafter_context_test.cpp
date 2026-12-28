// tests/offload/drafter_context_test.cpp - the drafter's own tokens against the text they must stand in (tests/offload/drafter_context.hpp): a context that is the text's matches, a
// context that does not fit the text is no match, and the comparison never reads past the text. No device, no model.
#include "drafter_context.hpp"

#include <cstdio>
#include <vector>

using namespace tiny;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

// a text of one token and a context of two: the text does not hold them, and the comparison must not read the token that is not there
static void test_short_text() {
    const std::vector<int32_t> text = {7};
    const std::vector<int32_t> context = {7, 8};
    CHECK(!context_fits(text, 0, context.size()));
    CHECK(!context_matches(text, context, 0));
    const std::vector<int32_t> two = {7, 8};
    CHECK(context_fits(two, 0, context.size()) && context_matches(two, context, 0));
}

// the context that is the text's own tokens, and one that is not
static void test_match() {
    const std::vector<int32_t> text = {7, 8, 9};
    const std::vector<int32_t> context = {8, 9};
    CHECK(context_fits(text, 1, context.size()) && context_matches(text, context, 1));
    CHECK(!context_matches(text, {8, 3}, 1));   // another token at the same place: no match
    CHECK(context_fits(text, 3, 0) && context_matches(text, {}, 3));   // nothing read yet: a match
}

// the place the drafter reads from: before the text, or past it
static void test_from() {
    const std::vector<int32_t> text = {7, 8};
    CHECK(!context_fits(text, -1, 1) && !context_matches(text, {7}, -1));
    CHECK(!context_fits(text, 3, 1) && !context_matches(text, {7}, 3));
    CHECK(context_fits(text, 2, 0) && context_matches(text, {}, 2));
}

int main() {
    test_short_text();
    test_match();
    test_from();
    if (g_fail == 0) std::printf("drafter_context_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
