// tests/backend/gpu_listing_test.cpp - an empty or missing card listing (an AMD or Intel host has no NVML; hidden NVIDIA
// cards list none) must not stop the start before the backend is chosen. The "NVML did not open" stub is the answer
// visible_gpus gives then: known false, no card.
#include "basalt/program/gpu_listing.hpp"

#include <cstdio>
#include <string>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int main() {
    {   // NVML did not open (no management library): the choice still runs, and the line says why
        const ListingVerdict v = judge_card_listing(false, 0, true, false, false);
        CHECK(v.kind == CardListing::NoManagementLibrary);
        CHECK(!v.defer_choice);
        CHECK(has(v.note, "NVML") && has(v.note, "taken as numbered"));
    }
    {   // NVML opened and lists no card: the choice waits for the backend
        const ListingVerdict v = judge_card_listing(true, 0, true, false, false);
        CHECK(v.kind == CardListing::NoneVisible && v.defer_choice);
        CHECK(has(v.note, "lists no NVIDIA GPU") && has(v.note, "backend"));
    }
    {   // the environment hides every card (CUDA_VISIBLE_DEVICES empty or -1): refused, since another backend would run on the hidden card; the line names the variable and the way
        const ListingVerdict v = judge_card_listing(true, 0, true, true, false);
        CHECK(v.kind == CardListing::NoneVisible && !v.defer_choice && v.hidden);
        CHECK(has(v.note, "CUDA_VISIBLE_DEVICES") && has(v.note, "--backend vulkan"));
    }
    {   // the same with another backend named: it may run
        const ListingVerdict v = judge_card_listing(true, 0, true, true, true);
        CHECK(v.kind == CardListing::NoneVisible && v.defer_choice && !v.hidden);
        CHECK(has(v.note, "CUDA_VISIBLE_DEVICES"));
    }
    {   // a setting that names cards is not deferred: with none to name it is refused by the choice, as before
        const ListingVerdict v = judge_card_listing(true, 0, false, false, false);
        CHECK(!v.defer_choice);
        CHECK(v.note.empty());
        const ListingVerdict w = judge_card_listing(false, 0, false, false, false);
        CHECK(!w.defer_choice);
    }
    {   // cards listed: nothing changes and nothing is said
        const ListingVerdict v = judge_card_listing(true, 2, true, false, false);
        CHECK(v.kind == CardListing::Listed && !v.defer_choice && v.note.empty());
    }
    if (g_fail == 0) std::printf("gpu_listing_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
