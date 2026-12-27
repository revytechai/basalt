// src/backend/vulkan/vk_queues.hpp - which queues a device is created with: the compute queue, and the second one.
//
// A copy queue beside the compute queue is a TRANSFER-only family when the device has one (the DMA engines of a discrete
// GPU), else a second queue of the compute family, else the same queue, and the choice is named so it can be logged.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::backend::vulkan_detail {

struct FamilyInfo {
    uint32_t flags = 0;    ///< VkQueueFlags
    uint32_t count = 0;    ///< queues in the family
    uint32_t timestamp_bits = 0;   ///< VkQueueFamilyProperties::timestampValidBits (0: no timestamps on its queues)
};

enum class SecondQueue {
    TransferFamily,             ///< a family that can only transfer
    SecondQueueOfComputeFamily, ///< another queue of the compute family
    SameQueue,                  ///< nothing else to use: copies share the compute queue
};
const char* second_queue_name(SecondQueue k);

struct QueuePlan {
    uint32_t compute_family = 0;
    uint32_t compute_queues = 1;    ///< queues to create in the compute family (1 or 2)
    SecondQueue second = SecondQueue::SameQueue;
    uint32_t transfer_family = 0;   ///< valid when second is TransferFamily
};

/// The plan of a device with one queue only (a driver whose compute family has one queue and no other family to copy on): the copies share the
/// compute queue. plan_queues returns it when nothing else is on offer; a device opened with the one-queue option is given it whatever it has.
QueuePlan single_queue_plan(uint32_t compute_family);

/// `compute_family` is the family the shaders run on (one that has the compute bit).
QueuePlan plan_queues(const std::vector<FamilyInfo>& families, uint32_t compute_family);

}  // namespace basalt::backend::vulkan_detail
