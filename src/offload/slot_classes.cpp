// src/offload/slot_classes.cpp - capacity classes of a layer's card slots (see slot_classes.hpp).
#include "basalt/offload/slot_classes.hpp"

#include <algorithm>

namespace basalt::offload {

std::vector<SlotClass> plan_layer_classes(const std::vector<uint64_t>& bytes, const std::vector<int32_t>& rank, int64_t n_slots) {
    std::vector<SlotClass> out;
    if (n_slots <= 0) return out;
    const int64_t n_expert = (int64_t) bytes.size();
    std::vector<uint64_t> sizes;
    for (uint64_t b : bytes) {
        const uint64_t a = align_class(b);
        if (a > 0 && std::find(sizes.begin(), sizes.end(), a) == sizes.end()) sizes.push_back(a);
    }
    std::sort(sizes.begin(), sizes.end());
    if (sizes.size() <= 1) {
        out.push_back({sizes.empty() ? 0 : sizes[0], n_slots});
        return out;
    }
    const auto expert_at = [&](int64_t r) { return rank.empty() ? (int64_t) r : (int64_t) rank[(size_t) r]; };
    const size_t m = sizes.size();
    const int64_t k = std::min<int64_t>(n_expert, n_slots);
    const int64_t k2 = std::min<int64_t>(n_expert, std::max<int64_t>(n_slots, kDomainRanks));
    std::vector<int64_t> count(m, 0);
    int64_t used = 0;
    // From the largest class down: the slots of every class above the next one's capacity must cover the ranked blobs that
    // do not fit that next class, both in the top n_slots and in the top kDomainRanks scaled to the slot count.
    for (size_t i = m - 1; i >= 1; --i) {
        const uint64_t below = sizes[i - 1];
        int64_t in_top = 0, in_domain = 0;
        for (int64_t r = 0; r < k2; ++r) {
            if (align_class(bytes[(size_t) expert_at(r)]) > below) {
                ++in_domain;
                if (r < k) ++in_top;
            }
        }
        const int64_t scaled = (in_domain * n_slots + k2 - 1) / k2;
        int64_t need = std::max(in_top, scaled);
        if (i == m - 1 && n_slots < n_expert) need = std::max<int64_t>(kLargestClassFloor, need + 1);
        need = std::min<int64_t>(n_slots, need);
        count[i] = std::max<int64_t>(0, need - used);
        used += count[i];
    }
    count[0] = std::max<int64_t>(0, n_slots - used);
    for (size_t i = 0; i < m; ++i)
        if (count[i] > 0) out.push_back({sizes[i], count[i]});
    return out;
}

uint64_t class_bytes(const std::vector<SlotClass>& classes) {
    uint64_t total = 0;
    for (const SlotClass& c : classes) total += c.cap * (uint64_t) c.count;
    return total;
}

int64_t fit_layer_slots(const std::vector<uint64_t>& bytes, const std::vector<int32_t>& rank, uint64_t budget) {
    for (int64_t n = (int64_t) bytes.size(); n > 0; --n)
        if (class_bytes(plan_layer_classes(bytes, rank, n)) <= budget) return n;
    return 0;
}

}  // namespace basalt::offload
