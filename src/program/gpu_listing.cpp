// src/program/gpu_listing.cpp - see include/basalt/program/gpu_listing.hpp.
#include "basalt/program/gpu_listing.hpp"

namespace basalt::program {

ListingVerdict judge_card_listing(bool known, size_t visible, bool gpu_unset, bool env_given, bool other_backend) {
    ListingVerdict v;
    if (!known) {
        // no listing at all: the numbers a setting names are taken as given, as they always were
        v.kind = CardListing::NoManagementLibrary;
        v.note = "gpu: NVML did not open, so no card is listed; cards are taken as numbered";
        return v;
    }
    if (visible != 0) return v;
    v.kind = CardListing::NoneVisible;
    if (!gpu_unset) return v;   // a setting that names a card is refused by the choice, as before
    if (env_given && !other_backend) {
        v.hidden = true;
        v.note = "gpu: CUDA_VISIBLE_DEVICES lists no card. Only CUDA reads that variable: --backend vulkan would use a card all the same";
        return v;
    }
    v.defer_choice = true;
    v.note = env_given ? "gpu: CUDA_VISIBLE_DEVICES lists no card, but only CUDA reads it: the backend named may use one"
                       : "gpu: the management library lists no NVIDIA GPU; the GPU choice is skipped and the backend is chosen from what answers";
    return v;
}

}  // namespace basalt::program
