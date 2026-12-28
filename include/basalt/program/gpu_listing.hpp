// include/basalt/program/gpu_listing.hpp - what the start does when the card listing is empty or missing.
//
// The cards are listed by the management library (NVML), which an AMD or Intel host does not have, and which lists no card
// on a host whose NVIDIA cards are hidden (CUDA_VISIBLE_DEVICES set to nothing). With no gpu setting given, a listing that is
// empty by itself is not an error of the GPU choice: the choice waits for the backend, which says what runs on this host. A gpu
// setting that names cards is still refused when there are none to name, and so is a start whose cards the user has hidden:
// only CUDA reads that variable, so another backend would run on the very card that was hidden. It does so when it is named.
#pragma once

#include <cstddef>
#include <string>

namespace basalt::program {

enum class CardListing {
    Listed,               ///< cards were listed: the choice runs as it always did
    NoManagementLibrary,  ///< the library did not open: cards are taken as numbered (the choice runs, no card is known)
    NoneVisible,          ///< the library or the environment lists no card
};

struct ListingVerdict {
    CardListing kind = CardListing::Listed;
    bool defer_choice = false;   ///< skip the GPU choice before the backend is chosen
    bool hidden = false;         ///< the user hid every card and named no other backend: refused by the choice, and no other backend is asked
    std::string note;            ///< the info line that names the reason; empty when cards were listed
};

/// `known`: the listing is the library's (or the environment's) answer; `visible`: how many cards it holds; `gpu_unset`:
/// no gpu setting was given; `env_given`: CUDA_VISIBLE_DEVICES was set; `other_backend`: --backend names one that is not CUDA.
ListingVerdict judge_card_listing(bool known, size_t visible, bool gpu_unset, bool env_given, bool other_backend);

}  // namespace basalt::program
