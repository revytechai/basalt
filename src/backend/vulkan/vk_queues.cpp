// src/backend/vulkan/vk_queues.cpp - the queue plan.
#include "vk_queues.hpp"

namespace basalt::backend::vulkan_detail {

const char* second_queue_name(SecondQueue k) {
    switch (k) {
    case SecondQueue::TransferFamily: return "a transfer-only queue family";
    case SecondQueue::SecondQueueOfComputeFamily: return "a second queue of the compute family";
    case SecondQueue::SameQueue: return "the compute queue itself";
    }
    return "the compute queue itself";
}

QueuePlan single_queue_plan(uint32_t compute_family) {
    QueuePlan p;
    p.compute_family = compute_family;
    return p;   // one queue, no other family: copies share the compute queue
}

QueuePlan plan_queues(const std::vector<FamilyInfo>& families, uint32_t compute_family) {
    constexpr uint32_t kTransferBit = 0x4, kComputeBit = 0x2, kGraphicsBit = 0x1;   // VK_QUEUE_TRANSFER_BIT, _COMPUTE_BIT, _GRAPHICS_BIT
    constexpr uint32_t kTwoQueues = 2;
    QueuePlan p = single_queue_plan(compute_family);
    for (uint32_t i = 0; i < families.size(); ++i) {
        const FamilyInfo& f = families[i];
        if (i == compute_family || f.count == 0) continue;
        if ((f.flags & kTransferBit) && !(f.flags & (kComputeBit | kGraphicsBit))) {   // transfer only: the DMA engines
            p.second = SecondQueue::TransferFamily;
            p.transfer_family = i;
            return p;
        }
    }
    if (compute_family < families.size() && families[compute_family].count >= kTwoQueues) {
        p.second = SecondQueue::SecondQueueOfComputeFamily;
        p.compute_queues = kTwoQueues;
    }
    return p;
}

}  // namespace basalt::backend::vulkan_detail
