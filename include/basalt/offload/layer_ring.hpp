// include/basalt/offload/layer_ring.hpp - the layer ring: a model's dense layer weights streamed through a few slots of device memory, for a
// card that cannot hold them all. Only the backend interface is used, so it runs on any device that has it.
//
// What it holds. The first K layers (the resident prefix) live in buffers of their own, loaded once and never written again. The other layers
// are fed, in order, through N ring slots, each one buffer of the size of the largest streamed layer. A layer's bytes come from host memory:
// pinned RAM the caller owns (LayerSource::pinned), or a file read the caller does (LayerSource::fill into the ring's own pinned staging).
//
// Two event chains order everything, and each is one wait:
//   * a copy into slot s waits, on the copy queue, for the event recorded on the compute queue by release() of the layer that last used s:
//     the slot is not overwritten while a kernel may still read it (write-after-read);
//   * the compute queue waits, in acquire(), for the event recorded on the copy queue after the layer's copy: no kernel reads weights that
//     have not landed (read-after-write).
// Where the device's host-visible device-local memory (a resizable BAR) holds the ring, the slots are mapped and the host writes a layer straight
// into its slot, with no staging copy; the copy chain then collapses to the host waiting for the slot's release event before it writes.
//
// Use, per pass over the layers 0 .. L-1 in order:   acquire(l, weights);  <queue the layer's ops on dev.queue()>;  release(l);
// The ring issues the copies of the next layers as slots free up (after each release), so the bus works while the compute queue runs.
// It is not wired into any model: the engine hook is a model's layer loop calling acquire/release around its per-layer ops, with the weights'
// spans cut from the returned buffer.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::offload {

enum class RingDirect { Auto, On, Off };
/// Test-only fault injection: the broken orderings the tests must catch. None in every real use.
enum class RingFault { None, SkipComputeWait, SkipLandedWait };

struct LayerRingOptions {
    int slots = 2;                   ///< ring slots wanted (clipped to the streamed layers)
    int resident_layers = -1;        ///< the prefix kept resident; -1: as many as the budget allows
    uint64_t budget_bytes = 0;       ///< device bytes the layers may take (resident + ring); 0: no bound, so everything is resident
    uint64_t slot_bytes = 0;         ///< a slot's size; 0: the largest streamed layer. A streamed layer above it is refused with both sizes
    RingDirect direct = RingDirect::Auto;
    RingFault fault = RingFault::None;
};

struct LayerRingPlan {
    int n_layers = 0;
    int resident = 0;                ///< layers kept in buffers of their own
    int slots = 0;                   ///< ring slots (0 when everything is resident)
    uint64_t slot_bytes = 0;
    uint64_t resident_bytes = 0;     ///< the resident prefix
    uint64_t ring_bytes = 0;         ///< slots * slot_bytes
    uint64_t streamed_bytes_per_pass = 0;   ///< the bytes the bus carries for one pass over the layers
    bool direct = false;             ///< slots in host-visible device memory, written by the host
    std::string why_not_direct;      ///< when not: the reason, in words
};

/// The plan alone (pure, no device). `host_visible_device_bytes` is Capabilities::host_visible_device_bytes (0: none or unknown).
/// A layer above an explicit slot size, a budget that cannot hold one slot, and a forced prefix that does not fit are refused with the
/// numbers named.
backend::Outcome plan_layer_ring(const std::vector<uint64_t>& layer_bytes, const LayerRingOptions& opt, uint64_t host_visible_device_bytes,
                                 LayerRingPlan& out);

/// Where a layer's bytes come from. Either they already sit in pinned host memory (`pinned`), or `fill` writes them (a file read).
class LayerSource {
public:
    virtual ~LayerSource() = default;
    /// True with the host buffer and the offset of the layer's bytes when they are in memory the device can read by DMA.
    virtual bool pinned(int /*layer*/, backend::HostBuffer& /*buf*/, uint64_t& /*offset*/) { return false; }
    /// Writes the layer's `bytes` at `dst`. Called on the host thread, ahead of the layer's copy.
    virtual backend::Outcome fill(int /*layer*/, uint8_t* /*dst*/, uint64_t /*bytes*/) { return {false, "this source cannot fill"}; }
};

/// The ceiling the bus puts on tokens a second: every pass carries `streamed_bytes_per_pass` over a bus of `bus_bytes_per_s`.
struct RingCeiling {
    double bus_bytes_per_s = 0;
    double streamed_bytes_per_pass = 0;
    double tokens_per_s = 0;         ///< 0 with no bus figure; infinity (reported as "no streaming") when nothing is streamed
    bool ci_stand_in = false;        ///< the device is a software stand-in: the figure says nothing about a real bus
    bool measured = false;           ///< the bandwidth was measured by this run, not given
};
RingCeiling ring_ceiling(const LayerRingPlan& plan, double bus_bytes_per_s, bool ci_stand_in, bool measured);
/// The startup line: the plan and the ceiling, in words, labelled when the figure is a stand-in's.
std::string ring_report(const LayerRingPlan& plan, const RingCeiling& c);

/// Measures the host-to-device bandwidth of `dev` by copying `bytes` from pinned memory `repeats` times and waiting for the last.
backend::Outcome measure_bus(backend::Device& dev, uint64_t bytes, int repeats, double& bytes_per_s);

struct RingCounters {
    uint64_t copies = 0;             ///< layer copies issued (resident loads included)
    uint64_t fills = 0;              ///< LayerSource::fill calls
    uint64_t direct_writes = 0;      ///< layers the host wrote straight into a mapped slot
    uint64_t compute_waits = 0;      ///< waits a copy (or a direct write) took on a slot's release
    uint64_t landed_waits = 0;       ///< waits the compute queue took on a layer's landing
    uint64_t host_waits = 0;         ///< times the host blocked on an event (a staging buffer or a mapped slot not yet free)
};

class LayerRing {
public:
    explicit LayerRing(backend::Device& dev);
    ~LayerRing();
    LayerRing(const LayerRing&) = delete;
    LayerRing& operator=(const LayerRing&) = delete;

    /// Plans, allocates the resident buffers, the slots, the staging and the copy queue, loads the resident prefix (waiting for it, bounded) and
    /// issues the first copies. `src` must outlive the ring.
    backend::Outcome open(const std::vector<uint64_t>& layer_bytes, LayerSource& src, const LayerRingOptions& opt);
    const LayerRingPlan& plan() const;
    bool is_open() const;

    /// The layer's weights as a U8 buffer, ready for the compute queue: a streamed layer's copy is issued if it was not yet, and the compute
    /// queue waits for it. Layers are taken in order and each acquired layer is released before the next is acquired.
    backend::Outcome acquire(int layer, backend::Buffer& weights);
    /// The layer's ops are queued: records the slot's release on the compute queue and issues the copies this frees.
    backend::Outcome release(int layer);

    RingCounters counters() const;
    /// Frees nothing: drops the events that have settled (called by release).
    void collect();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::offload
