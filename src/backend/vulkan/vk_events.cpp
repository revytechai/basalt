// src/backend/vulkan/vk_events.cpp - events: timeline semaphores as points in a queue's order, and as events the host completes.
#include "vk_device.hpp"

namespace basalt::backend::vulkan_detail {

namespace {
constexpr uint64_t kFirstValue = 1;   // an event is one semaphore that goes from 0 to 1 once
}  // namespace

VulkanEvent::~VulkanEvent() {
    if (owner != nullptr) owner->release_event(semaphore, value, host_side);
}

// ready() is true once the event is settled: completed, or failed (a lost device settles every event, as failed)
bool VulkanEvent::ready() const {
    if (owner->lost()) return true;
    const bool done = owner->semaphore_reached(semaphore, value);
    if (done) owner->note_completed(queue, serial);
    return done || owner->lost();
}

Outcome VulkanEvent::wait() {
    Outcome o = owner->semaphore_wait(semaphore, value, "event wait");
    if (o.ok) owner->note_completed(queue, serial);
    return o;
}

Outcome VulkanEvent::wait_for(uint64_t ns) {
    Outcome o = owner->semaphore_wait_for(semaphore, value, ns);
    if (o.ok) owner->note_completed(queue, serial);
    return o;
}

Outcome VulkanEvent::fire() {
    if (!host_side) return {false, "not an event the host completes"};
    Outcome o = owner->semaphore_signal(semaphore, value);
    if (o.ok && !fired) {
        fired = true;
        owner->host_wait_closed();
        return owner->flush_after_host_event();   // what was gathered only because the event was open goes to the queue now, ahead of the host's next wait for it
    }
    return o;
}

Outcome VulkanDevice::record(Queue& queue, std::unique_ptr<Event>& out) {
    Outcome u = usable("record");
    if (u.ok) u = not_while_recording("record");
    if (!u.ok) return u;
    auto ev = std::make_unique<VulkanEvent>();
    ev->owner = this;
    ev->value = kFirstValue;
    Outcome o = new_timeline_semaphore(ev->semaphore);
    if (!o.ok) return {false, "record: " + o.why};
    // the signal follows everything submitted to the queue before it, behind a barrier to the host stage: what the host reads after waiting on the event is what the device wrote
    VulkanQueue& vq = as_queue(queue);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    o = begin_cb(vq, cb, nullptr);   // an event's own command buffer: its access is not tracked, so it keeps its barrier
    if (o.ok) {
        record_host_barrier(cb, vq.compute);
        o = submit(vq, cb, {}, {{ev->semaphore, ev->value}});
        vq.host_sees_all = o.ok;
    }
    if (!o.ok) {
        destroy_semaphore(ev->semaphore);   // never named by a submit: safe to destroy at once
        ev->owner = nullptr;
        return o;
    }
    ev->queue = &as_queue(queue);
    ev->serial = next_serial(*ev->queue) ;   // the submit that carries the signal: an open batch is that submit, not yet made
    out = std::move(ev);
    return {};
}

Outcome VulkanDevice::wait(Queue& queue, const Event& event) {
    Outcome u = usable("wait");
    if (u.ok) u = not_while_recording("wait");
    if (!u.ok) return u;
    const VulkanEvent* ev = dynamic_cast<const VulkanEvent*>(&event);
    if (ev == nullptr || ev->owner != this) return {false, "wait: the event is not one of this device"};
    return submit_sync(as_queue(queue), {{ev->semaphore, ev->value}}, {});   // the queue's later work waits on the device side
}

Outcome VulkanDevice::signal_from_host(Queue& queue, std::unique_ptr<Event>& out) {
    Outcome u = usable("signal_from_host");
    if (u.ok) u = not_while_recording("signal_from_host");
    if (!u.ok) return u;
    auto ev = std::make_unique<VulkanEvent>();
    ev->owner = this;
    ev->value = kFirstValue;
    ev->host_side = true;
    Outcome o = new_timeline_semaphore(ev->semaphore);
    if (!o.ok) return {false, "signal_from_host: " + o.why};
    // the queue waits for the host; nothing behind this runs until fire()
    if (!(o = submit_sync(as_queue(queue), {{ev->semaphore, ev->value}}, {})).ok) {
        destroy_semaphore(ev->semaphore);
        ev->owner = nullptr;
        return o;
    }
    as_queue(queue).host_writes_behind = true;   // the host writes for the device until it fires: the next command's barrier names those writes
    ++host_waits_open_;
    host_peak_.events = std::max(host_peak_.events, host_waits_open_);
    out = std::move(ev);
    return {};
}

}  // namespace basalt::backend::vulkan_detail
