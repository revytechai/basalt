// tests/backend/vulkan_queue_plan_test.cpp - which queues a device is created with, over fixtures of queue families: a
// transfer-only family when there is one, else a second queue of the compute family, else the same queue.
#include "vulkan_test.hpp"

#include "vk_queues.hpp"

using namespace vkt;

static constexpr uint32_t kGraphics = VK_QUEUE_GRAPHICS_BIT, kCompute = VK_QUEUE_COMPUTE_BIT, kTransfer = VK_QUEUE_TRANSFER_BIT;
static constexpr uint32_t kSparse = VK_QUEUE_SPARSE_BINDING_BIT;

int main() {
    {   // a discrete card: one graphics+compute family, a family of DMA engines
        const QueuePlan p = plan_queues({{kGraphics | kCompute | kTransfer, 1}, {kTransfer | kSparse, 2}}, 0);
        CHECK(p.second == SecondQueue::TransferFamily && p.transfer_family == 1 && p.compute_family == 0 && p.compute_queues == 1);
    }
    {   // the transfer-only family is found whatever its index, and a compute-only family can be the compute one
        const QueuePlan p = plan_queues({{kTransfer, 1}, {kCompute | kTransfer, 4}}, 1);
        CHECK(p.second == SecondQueue::TransferFamily && p.transfer_family == 0 && p.compute_family == 1);
    }
    {   // lavapipe: one family with two queues
        const QueuePlan p = plan_queues({{kGraphics | kCompute | kTransfer | kSparse, 2}}, 0);
        CHECK(p.second == SecondQueue::SecondQueueOfComputeFamily && p.compute_queues == 2);
    }
    {   // one family, one queue: the copy queue is the compute queue
        const QueuePlan p = plan_queues({{kGraphics | kCompute | kTransfer, 1}}, 0);
        CHECK(p.second == SecondQueue::SameQueue && p.compute_queues == 1);
    }
    {   // a family with an empty queue count is no family
        const QueuePlan p = plan_queues({{kGraphics | kCompute | kTransfer, 1}, {kTransfer, 0}}, 0);
        CHECK(p.second == SecondQueue::SameQueue);
    }
    {   // a family that transfers and also computes is not "transfer only"
        const QueuePlan p = plan_queues({{kGraphics | kCompute | kTransfer, 1}, {kCompute | kTransfer, 1}}, 0);
        CHECK(p.second == SecondQueue::SameQueue);
    }
    for (SecondQueue k : {SecondQueue::TransferFamily, SecondQueue::SecondQueueOfComputeFamily, SecondQueue::SameQueue})
        std::printf("%s\n", second_queue_name(k));
    return finish("vulkan_queue_plan_test");
}
