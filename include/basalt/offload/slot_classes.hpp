// include/basalt/offload/slot_classes.hpp - a layer's card slots planned in capacity classes. A pack whose experts differ in
// size (mixed bit rates) would waste, with one slot size per layer, the gap between its largest blob and the mean; a few
// classes of different capacity hold the hot large blobs and the many small ones in what the large slots alone would cost.
// A pack whose experts are all one size gives one class. Pure arithmetic on byte counts; no device.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::offload {

constexpr uint64_t kClassAlign = 256;     ///< a class's capacity is a multiple of this
constexpr int kDomainRanks = 100;         ///< the top ranks the largest classes must also cover, so a shift of topic still fits
constexpr int kLargestClassFloor = 2;     ///< slots the largest class keeps when the layer's slots are fewer than its experts

constexpr uint64_t align_class(uint64_t bytes) { return (bytes + kClassAlign - 1) / kClassAlign * kClassAlign; }

/// `count` slots of `cap` bytes.
struct SlotClass {
    uint64_t cap = 0;
    int64_t count = 0;
    bool operator==(const SlotClass& o) const { return cap == o.cap && count == o.count; }
};

/// The classes, smallest capacity first, of `n_slots` slots over a layer whose expert `e` takes `bytes[e]`; `rank[r]` is the
/// expert of routing rank r (empty: the experts in index order). Every prefix of the ranking, and the top kDomainRanks scaled
/// to the slot count, finds slots that hold its blobs (Hall's condition, largest class first). All experts one size: one class.
std::vector<SlotClass> plan_layer_classes(const std::vector<uint64_t>& bytes, const std::vector<int32_t>& rank, int64_t n_slots);

/// The bytes the classes take together.
uint64_t class_bytes(const std::vector<SlotClass>& classes);

/// The most slots, at most one per expert, whose classes fit in `budget` bytes (0 when not even one does).
int64_t fit_layer_slots(const std::vector<uint64_t>& bytes, const std::vector<int32_t>& rank, uint64_t budget);

}  // namespace basalt::offload
