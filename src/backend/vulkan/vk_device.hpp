// src/backend/vulkan/vk_device.hpp - one opened Vulkan device: memory, queue, bounded waits and the op table.
//
// Everything a caller sees goes through the neutral Device interface; the extra members here are what the ops and the
// tests need (the entry points as this device holds them, the sync timeout, the reduction mode, the block count).
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include "vk_memory.hpp"
#include "vk_queues.hpp"
#include "vk_runtime.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::backend::vulkan_detail {

/// The threads of a workgroup in every shader (the `local_size_x` of each .comp).
inline constexpr uint32_t kWorkgroupSize = 256;
/// The most workgroups one dispatch asks for on an axis; the shaders loop over the rest (the guaranteed minimum limit).
inline constexpr uint32_t kMaxGroupsPerAxis = 65535;
/// How long `sync` waits for the device before it says so: the watchdog of the strictest driver (amdgpu) is 10 s.
inline constexpr uint64_t kSyncTimeoutNs = 10'000'000'000ull;
/// The same for a CPU implementation (lavapipe), which has no watchdog and runs one prompt pass of a large model for tens of seconds.
inline constexpr uint64_t kCpuSyncTimeoutNs = 600'000'000'000ull;
inline constexpr uint64_t default_sync_timeout_ns(DeviceKind kind) { return kind == DeviceKind::Cpu ? kCpuSyncTimeoutNs : kSyncTimeoutNs; }
/// Submitted work that may be outstanding before the device drains it: command buffers, fences and descriptor sets.
inline constexpr uint32_t kMaxPendingSubmits = 1024;
/// Submissions that may queue behind a host event (signal_from_host) the host has not fired: a drain cannot make room there (it would wait on the event), so the fences and command buffers
/// grow past kMaxPendingSubmits, but only to this many; past it the command is refused with a reason, so an event that is never fired is a clean failure, not unbounded growth.
/// The bound is under what the NVIDIA driver of the GB10 takes: it lost the device (VK_ERROR_DEVICE_LOST at vkQueueSubmit) after 5460 submissions of one copy each queued behind one unfired
/// semaphore, and after 2520 rounds of a copy, a wait on the event of the round before and a signal (the shape of the engine's fullest hand-off): a round of those is TWO submissions here (the
/// wait starts a new batch), so that is about 5040 submissions, the same ring within 8%: it counts submissions, whatever they carry, and a submission with more waits and signals may use more
/// of it, so the bound does not lean on that. The engine itself needs 1: the commands behind an open event are gathered into one batch (VulkanDevice::gathering), so one submission carries them
/// all. 1024 keeps a margin of about 5 to the measured loss (and of 2 to 2.5 if a submission cost twice as much).
inline constexpr uint32_t kMaxQueuedBehindHost = 1024;
/// The storage buffers one shader binds, at most (sizes the descriptor pool).
inline constexpr uint32_t kMaxBindings = 16;   // (the banked attention binds fourteen: q, four banks of K and of V, the two int8 scale spans, the page table, the selection and the partials)
/// What one host-device copy moves through the staging memory at a time.
inline constexpr uint64_t kStagingChunkBytes = 8 * kMiB;
/// Buffers start at a multiple of this at least (cache lines, and every offset a driver may require).
inline constexpr uint64_t kMinBufferAlignment = 64;

/// How the reductions of the shaders run.
enum class ReduceMode {
    Subgroup,   ///< subgroup operations plus a shared-memory sum over the subgroups; shared only when the device has none
    Shared,     ///< the shared-memory tree only (the shaders' specialization constant), whatever the device has
    SharedModule,   ///< the module built with no subgroup operation in it, as a device without any would get
};

/// A timeline semaphore and the value a queue signals or waits for.
struct SyncPoint {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 0;
};

/// Every shader the backend embeds, in the order of vk_shaders.def (which lists them: the table of modules is built from the same lines). The lines that say BASALT_OPT_IN are the opt-in variants.
enum class ShaderId {
#define BASALT_SHADER(id, ...) id,
#define BASALT_SHADER_PAIR(id, ...) id,
#define BASALT_SHADER_ALIAS(id, ...) id,
#define BASALT_SHADER_INT_DOT(id, ...) id,
#define BASALT_OPT_IN(id)
#include "vk_shaders.def"
#undef BASALT_OPT_IN
#undef BASALT_SHADER
#undef BASALT_SHADER_PAIR
#undef BASALT_SHADER_ALIAS
#undef BASALT_SHADER_INT_DOT
    Count
};

/// A buffer binding of one dispatch.
struct Binding {
    uint64_t id = 0;                     ///< the Buffer it is a binding of, for the lifetime check
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;
    uint64_t range = 0;
};

class VulkanDevice;

/// Adds the time of its scope, in nanoseconds, to `acc` when `on`: the profiler's host timer (a branch and nothing else when off).
class ProfTimer {
public:
    ProfTimer(bool on, uint64_t& acc) : on_(on), acc_(acc), t0_(on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~ProfTimer() {
        if (on_) acc_ += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0_).count();
    }
    ProfTimer(const ProfTimer&) = delete;
    ProfTimer& operator=(const ProfTimer&) = delete;

private:
    bool on_;
    uint64_t& acc_;
    std::chrono::steady_clock::time_point t0_;
};
class VulkanRecording;
struct ShaderBlob;

/// A byte range of a VkBuffer a command reads or writes (the hazard tracker's unit).
struct AccessRange {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t begin = 0, end = 0;   ///< [begin, end)
    /// A null buffer is a wildcard (a command whose accesses are not known): it overlaps everything.
    bool overlaps(const AccessRange& o) const {
        if (buffer == VK_NULL_HANDLE || o.buffer == VK_NULL_HANDLE) return true;
        return buffer == o.buffer && begin < o.end && o.begin < end;
    }
};

/// What one command touches: the ranges it reads and the ranges it writes (a writable binding is both: the tracker does not know a shader reads none of it). `unknown`: the command's accesses are not
/// known (a barrier is recorded before it, and every later command is ordered after it).
struct CommandAccess {
    std::vector<AccessRange> reads, writes;
    bool unknown = false;
};

/// One queue and what is outstanding on it: its own command pool (a pool belongs to a family), command buffers and fences.
class VulkanQueue : public Queue {
public:
    ~VulkanQueue() override;
    VulkanDevice* owner = nullptr;
    VkQueue handle = VK_NULL_HANDLE;
    uint32_t family = 0;
    bool compute = true;                 ///< can run a shader (a transfer-only queue cannot)
    VkCommandPool pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cbs;
    std::vector<VkFence> fences;
    uint32_t cbs_used = 0, fences_used = 0;   ///< outstanding since the last drain
    VulkanRecording* recording = nullptr;     ///< the recording this queue's dispatches go into, between record_begin and record_end
    QueuePriority requested = QueuePriority::Normal;   ///< what make_queue was asked for (see VulkanDevice::priority_note)
    uint64_t submitted = 0, completed = 0;    ///< submits made, and the last one known complete (an event of this queue, or a drain)
    // command batching (VulkanDevice::set_batching; only the device's own queue batches): the open batch, not yet submitted. It is the submit `submitted + 1`.
    VkCommandBuffer batch_cb = VK_NULL_HANDLE;   ///< the command buffer the commands are appended to, begun and not ended
    uint32_t batch_commands = 0;
    /// The hazard tracker (VulkanDevice::set_hazard_barriers): what the commands since the last barrier of the open batch read and write. A command is appended with no barrier before it unless it conflicts
    /// with one of those (it reads or writes what one wrote, or writes what one read); a barrier orders every command before it, so the sets start empty again after it.
    std::vector<AccessRange> since_reads, since_writes;
    bool host_sees_all = true;   ///< no command since the last barrier to the host stage (VulkanDevice::show_host)
    bool host_writes_behind = false;   ///< a wait for the host was submitted (signal_from_host) and no command since: the next one is behind a barrier that names the host's writes
    std::vector<SyncPoint> batch_waits, batch_signals;   ///< what the batch's submission waits for before its first command and signals after its last
    bool batch_open() const { return batch_cb != VK_NULL_HANDLE || !batch_waits.empty() || !batch_signals.empty(); }
};

class VulkanEvent;

/// What a recorded dispatch carries: the bindings, the push constants and the grid.
struct RecordDispatch {
    const Binding* bindings = nullptr;
    uint32_t n_bindings = 0;
    const void* push = nullptr;
    uint32_t push_bytes = 0;
    uint32_t groups_x = 0, groups_y = 0;
};

class VulkanDevice : public Device {
public:
    /// `cache_dir`: where the pipeline cache file lives; empty is the platform's cache directory for this product.
    /// `one_queue`: the device is made with one queue only, whatever it offers (the copies share the compute queue), as it is on a driver that has no second one; for
    /// tests that run every code path as that driver runs it. The option is this device's: nothing else is affected.
    /// `pretended`: for tests, the cooperative-matrix support the planner reads (given at open, so nothing can change it later); the device itself is made with what it has of that.
    /// `pipeline_statistics`: the driver's statistics of every pipeline are logged when it is made (VulkanBackend::set_pipeline_statistics).
    static Outcome create(std::shared_ptr<Runtime> runtime, int index, const std::string& cache_dir, std::unique_ptr<VulkanDevice>& out, bool one_queue = false, bool pipeline_statistics = false,
                          const MatrixSupport* pretended = nullptr);
    ~VulkanDevice() override;

    const DeviceDesc& desc() const override { return desc_; }
    Outcome alloc(uint64_t bytes, bool host_visible, Buffer& out) override;
    void free(Buffer& b) override;
    Outcome upload(const Buffer&, uint64_t offset, const void* src, uint64_t bytes, Queue&) override;
    Outcome download(const Buffer&, uint64_t offset, void* dst, uint64_t bytes, Queue&) override;
    Queue& queue() override { return queue_; }
    Outcome sync() override;
    Outcome set_batching(bool on) override;
    Outcome flush(Queue& queue) override;
    /// KernelChoices (backend.hpp): the alternative forms of the NVFP4 experts and the BF16 matvec; every one gives the plain form's bits, but for the fp16 expert kernel. `report` says what will run and which request fell back.
    Outcome select_kernels(const KernelChoices& c, std::string* report = nullptr) override;
    /// The forms that run by default (vk_kernel_plan.cpp: the table of proven forms), from the device's reports and never its name; `why` says what is off and why.
    KernelChoices default_kernels(std::string* why = nullptr) const override;
    /// The same decision for a given table of proven forms (a test passes its own; the device's own is kProvenForms): only the forms the table names are asked for.
    struct ProvenForm { const char* field; int value; const char* basis; };   ///< value 0: not proven (basis says why); else the value to turn on (4 or 8 rows, a layer count, 1)
    KernelChoices defaults_from(const ProvenForm* rows, size_t n, std::string* why) const;
    /// For a test: default_kernels reads this table instead of kProvenForms (the rows must outlive the device's use of them); n = 0 puts the device's own back.
    void set_proven_forms_for_test(const ProvenForm* rows, size_t n) { test_proven_ = rows; test_proven_n_ = n; }
    /// What the ops read to pick their shader (select_kernels fills it; the default is all plain: Count).
    struct KernelPlan {
        ShaderId gate_up = ShaderId::Count, down = ShaderId::Count;   ///< the NVFP4 grouped expert shaders, Count: the plain ones
        uint32_t expert_rows = 1;                                     ///< rows a workgroup of the expert variant (the grid's x is divided by it)
        ShaderId bf16 = ShaderId::Count;                              ///< the BF16 matvec, Count: the plain one
        uint32_t bf16_rows = 1;
        ShaderId dense_tok_i8 = ShaderId::Count, dense_tok_fp8 = ShaderId::Count, dense_tok_bf16 = ShaderId::Count, dense_tok_head = ShaderId::Count;   ///< the 16-tokens dense matvecs (dense_tokens), Count: the plain ones
        static constexpr uint32_t kDenseTokens = 16;                  ///< tokens a workgroup of those
        uint32_t dense_min_rows = 2;                                  ///< the 16-tokens forms run for a matvec over at least this many rows (KernelChoices::dense_tokens_min_rows), the plain one for fewer
        ShaderId dense_matrix_i8 = ShaderId::Count, dense_matrix_fp8 = ShaderId::Count, dense_matrix_bf16 = ShaderId::Count;   ///< the dense products on cooperative matrices (dense_matrix), Count: the plain ones
        uint32_t dense_matrix_min_rows = 32;                          ///< the cooperative-matrix form runs for a matvec over at least this many rows (KernelChoices::dense_matrix_min_rows)
        MatrixShape dense_matrix_shape;                               ///< the dense products' shape (dense_matrix): the module a shape has it, so the workgroup's width is its own
        ShaderId int8_matrix = ShaderId::Count;                       ///< the head's whole-number product on int8 cooperative matrices (int8_matrix), Count: the plain one
        uint32_t int8_matrix_min_rows = 32;                           ///< the int8 matrix head runs for a head over at least this many tokens (KernelChoices::int8_matrix_min_rows)
        MatrixShape int8_matrix_shape;                                ///< the int8 head's shape (int8_matrix): the module a shape has it, so the workgroup's width is its own
        bool route_rank = false;                                      ///< moe_route by rank (moe_route_rank.comp): the same ids and weights without k passes of barriers
        bool act_lanes = false;                                       ///< quantize_q8_0's f32 values with a lane an element (quantize_q8_0_lanes.comp)
        bool argmax_split = false;                                   ///< the argmax over a long row in two stages (128 workgroups, then a merge) instead of one workgroup; the same index
        bool fusion = false;                                          ///< the fused hc_read and shared_write forms are on (KernelChoices::fusion: the model calls them; the same bits)
        bool attend_lanes = false;                             ///< qsa_attend_splitk through qsa_attend_splitk_lanes (a lane a (cell, query head)), where the device takes its workgroup
        int flush_layers = 0;                                  ///< KernelChoices::flush_layers as the model runs it (batching on; the plan holds it for the report and the promise)
        bool ple_late = false;                                 ///< KernelChoices::ple_late likewise
        MatrixShape matrix;                                    ///< the fp16 expert kernel's shape (KernelChoices::expert_kernel); m 0: the experts are not coded, moe_experts refuses
        ShaderId gate_up_one = ShaderId::Count, down_one = ShaderId::Count;   ///< the one-token experts (KernelChoices::expert_one_token): Count: the plan's own gate_up and down run
    };
    const KernelPlan& kernel_plan() const { return kernel_plan_; }
    bool coded_experts() const override { return kernel_plan_.matrix.m != 0; }
    int coded_group_max() const override { return (int) (kMatrixSubgroups * kMatrixPairTiles * kernel_plan_.matrix.n); }   // n 0: not selected
    const MatrixSupport& matrix_support() const { return pd_.matrix; }
    const MatrixFeaturesOn& matrix_features_on() const { return matrix_on_; }   ///< what the device was created with (create_logical_device)
    /// The whole plan as one line of `name=value` words (every shader by its module's name, "plain" for none): what the test of the plan compares, and what a report may print.
    std::string describe_plan() const;
    /// True when the shuffle-tree kernels may run here (relative shuffles, subgroups always 32 lanes wide).
    bool shuffle_tree_usable() const { return workgroup_limits().shuffle32; }
    bool batching() const { return batching_; }
    /// The most commands one batch holds: the one past it is the first of the next batch (a batch is split by count, each its own submit). The descriptor sets of its dispatches
    /// are counted too: past kMaxDescriptorSets the device drains (and the sets are reused) before the next dispatch.
    static constexpr uint32_t kMaxBatchCommands = 4096;
    static constexpr uint32_t kMaxDescriptorSets = 16384;
    bool can_record() const override { return !lost(); }
    Outcome record_begin(Queue&) override;
    Outcome record_end(Queue&, std::unique_ptr<Recording>& out) override;
    Outcome replay(Queue&, Recording&) override;
    const OpTable& ops() const override { return ops_; }

    Outcome make_queue(std::unique_ptr<Queue>& out, QueuePriority priority = QueuePriority::Normal) override;
    // CPD-OFF: the Device interface's functions, which every backend's device has to declare again to override them
    Outcome alloc_host(uint64_t bytes, HostBuffer& out) override;
    Outcome register_host(void* ptr, uint64_t bytes, HostBuffer& out) override;
    void free_host(HostBuffer&) override;
    Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome copy_async(Queue&, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome record(Queue&, std::unique_ptr<Event>& out) override;
    Outcome wait(Queue& q, const Event&) override;
    Outcome signal_from_host(Queue& q, std::unique_ptr<Event>& out) override;
    // CPD-ON
    Outcome fill_async(Queue&, const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value) override;

    // ---- what the ops use ----
    /// The device's buffer for a handle, as a binding of its whole range; the reason says why a handle is no buffer here.
    Outcome binding_of(const Buffer& b, Binding& out) const;
    /// One dispatch of `shader` over the bindings with the push constants, `groups_x` by `groups_y` workgroups, on `q`.
    Outcome dispatch(VulkanQueue& q, ShaderId shader, const Binding* bindings, uint32_t n_bindings, const void* push,
                     uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y);
    const VkPhysicalDeviceLimits& limits() const { return pd_.limits; }
    /// For a test of what a binding range refuses: the range one storage binding may span, set to `bytes` (the device's own is what it opened with). The ops
    /// and the caps read the same number, so a test needs no device with a small range (a GB10's is 4 GiB, lavapipe's 128 MiB).
    void limit_storage_range(uint64_t bytes) { pd_.limits.maxStorageBufferRange = (uint32_t) std::min<uint64_t>(bytes, UINT32_MAX); desc_.caps.max_storage_range_bytes = bytes; }
    /// The most storage buffers one shader may bind: the device's own limit, or what limit_storage_buffers set.
    uint32_t storage_buffer_limit() const;
    /// Whether the device's storage buffer limit takes the dense products of that module (vk_binding_limit.cpp): the int8 and the FP8 builds bind five buffers, the BF16 build four.
    bool dense_matrix_fits(ShaderId id) const;
    /// Pretends the device allows only `n` storage buffers to a shader (0: its own limit again) and rebuilds the op table: an op whose shader needs more is dropped from it
    /// (null, so listed as missing), with its reason in binding_refusals(). The device does this itself at open with its real limit; this is for tests.
    void limit_storage_buffers(uint32_t n);
    /// One sentence for each op dropped for a binding limit: the op, the buffers its shader binds, the limit.
    const std::vector<std::string>& binding_refusals() const;
    /// The most workgroup shared memory one shader may declare, and the most push-constant bytes it may take: the device's own limits (maxComputeSharedMemorySize,
    /// maxPushConstantsSize), or what limit_shared_memory / limit_push_constants set (for tests, as limit_storage_buffers). A shader above either is refused by name when its pipeline
    /// is made, and the ops that dispatch it are dropped from the table (listed in binding_refusals()) when the device opens or a limit is set.
    uint32_t shared_memory_limit() const;
    uint32_t push_constant_limit() const;
    void limit_shared_memory(uint32_t bytes);
    /// What the opt-in kernel variants (select_kernels) ask of a device: the workgroup's invocations and x size, its shared memory (limit_shared_memory applies) and whether the shuffle tree is usable.
    /// limit_workgroup_invocations and limit_subgroup_shuffle set them for a test, as the limits above do (0 and true: the device's own).
    struct WorkgroupLimits { uint32_t invocations = 0, size_x = 0, shared_bytes = 0; bool shuffle32 = false; };
    WorkgroupLimits workgroup_limits() const;
    void limit_workgroup_invocations(uint32_t n) { invocation_limit_override_ = n; }
    enum class ShuffleLimit { Device, On, Off };   ///< limit_subgroup_shuffle: the device's own answer, or forced for a test
    void limit_subgroup_shuffle(ShuffleLimit m) { shuffle_limit_ = m; }
    /// Whether a shader is an opt-in variant: one no default path runs (the microbench variants, the DenseTok ones and the lanes attention). select_kernels may put some of them in
    /// a plan, only where workgroup_limits() fit them (vulkan_variant_limits_test); the audit of workgroup limits holds every other shader to the bounds of a device at the specification's minimum.
    static bool opt_in_shader(ShaderId id);   // a line of the shader table says so (vk_shaders.def: BASALT_OPT_IN)
    /// The shaders the current kernel plan runs instead of the plain ones (select_kernels): what the audit of workgroup limits checks against those limits.
    std::vector<ShaderId> selected_variant_shaders() const;
    void limit_push_constants(uint32_t bytes);
    /// Counts a dispatch made beyond the first of its op because a tensor was bound as several ranges.
    void note_split_dispatch() { ++split_dispatches_; }

    // ---- semaphores, for the events (vk_events.cpp) ----
    Outcome new_timeline_semaphore(VkSemaphore& out);
    void destroy_semaphore(VkSemaphore s);
    /// Retires an event's semaphore: a host event nobody fired is completed first (so no queue hangs on a dead semaphore),
    /// queued work is waited for (bounded), then the semaphore is destroyed.
    void release_event(VkSemaphore s, uint64_t value, bool host_side);
    /// Submits an empty batch on `q` that waits for and signals timeline values; later work on `q` follows them in order.
    Outcome submit_sync(VulkanQueue& q, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals);
    bool semaphore_reached(VkSemaphore s, uint64_t value);
    Outcome semaphore_wait(VkSemaphore s, uint64_t value, const char* what);
    /// The same wait with the caller's bound; a timeout names it in nanoseconds.
    Outcome semaphore_wait_for(VkSemaphore s, uint64_t value, uint64_t ns);
    Outcome semaphore_signal(VkSemaphore s, uint64_t value);
    Outcome usable(const char* what) const;

    // ---- the lifetime contract, checked (debug builds on by default) ----
    /// Records that work submitted next on `q` uses these buffers.
    void note_use(VulkanQueue& q, std::initializer_list<uint64_t> ids);
    /// An event of `q` that covers its submits up to `serial` has completed.
    void note_completed(VulkanQueue* q, uint64_t serial) { if (q != nullptr && serial > q->completed) q->completed = serial; }
    void forget_queue(VulkanQueue* q);

    // ---- for the tests ----
    VkApi& api() { return api_; }
    /// vkCmdFillBuffer commands recorded, and vkWaitSemaphores calls made through the bounded wait.
    uint64_t fill_commands() const { return fill_commands_; }
    /// Shader dispatches and buffer-to-buffer copy commands this device has made, each one queue submission (or one command of a recording for a dispatch): what a layer costs in
    /// submissions, counted where the work is made, not estimated.
    uint64_t dispatch_commands() const { return dispatch_commands_; }
    /// The dispatches of one shader since the device was opened (the module that ran: a substitute counts as the shader that was substituted in).
    uint64_t shader_dispatches(ShaderId id) const { return id == ShaderId::Count ? 0 : shader_count_[(size_t) id]; }
    std::string kernels_ran() const override;
    /// The workgroups all dispatches asked for so far (groups x by groups y of each): what a test of a work decomposition counts.
    uint64_t dispatch_workgroups() const { return dispatch_workgroups_; }
    /// The same of one shader (the module that ran, as shader_dispatches counts it).
    uint64_t shader_workgroups(ShaderId id) const { return id == ShaderId::Count ? 0 : shader_groups_[(size_t) id]; }
    /// The copies asked for with copy_async; an upload's and a download's own copies are not counted.
    uint64_t copy_commands() const { return copy_commands_; }
    /// Barriers to the host stage recorded so far (one a record() event), and the flags of the last: a test reads them, the driver cannot be asked.
    struct HostBarrier { uint64_t stage_src = 0, stage_dst = 0, access_src = 0, access_dst = 0; };
    uint64_t host_barrier_commands() const { return host_barriers_; }
    const HostBarrier& last_host_barrier() const { return last_host_barrier_; }
    /// The same of the barrier that makes the host's writes visible to the device behind an event the host fires, and how many were recorded.
    uint64_t host_write_barrier_commands() const { return host_write_barriers_; }
    const HostBarrier& last_host_write_barrier() const { return last_host_write_barrier_; }

    // ---- profiling (model_run --profile; vk_profile.cpp) ----
    /// One dispatch or copy of the compute queue and the GPU time between the timestamps written around it.
    struct ProfSample {
        std::string label;       ///< the op: its shader's name, or "copy"
        uint64_t gpu_ns = 0;
    };
    /// What happened between profile_begin and profile_end.
    struct ProfReport {
        std::vector<ProfSample> samples;   ///< in the order the commands were recorded
        uint64_t submits = 0, dispatches = 0, copies = 0;   ///< queue submissions, and the shader dispatches and the copies of copy_async among them
        uint64_t fence_waits = 0, sem_waits = 0, readbacks = 0;   ///< waits for the queue's fences (that waited for work), waits on a semaphore, downloads
        uint64_t dropped = 0;              ///< commands past the query pool's room: counted, not timed
        double host_dispatch_ms = 0, host_submit_ms = 0, host_wait_ms = 0, host_readback_ms = 0;   ///< the host's time inside dispatch(), vkQueueSubmit, the waits, download()
        uint64_t barriers = 0, unbarriered = 0;   ///< pipeline barriers recorded between commands, and commands appended with none before them (hazard barriers on)
        double gpu_gap_ms = 0, gpu_span_ms = 0;  ///< the GPU idle between a command's end and the next one's start, and the first command's start to the last one's end
    };
    /// The lines of the pipeline statistics logged so far (vk_pipeline_stats.cpp): one a pipeline, or the one that says why there are none; empty when they were not asked for.
    const std::vector<std::string>& pipeline_statistics() const { return pipeline_stats_lines_; }
    /// Starts timing: every dispatch and copy on the compute queue gets a timestamp before and after it (a query pool), and the counters start from here. The device must be idle.
    /// `max_events`: the commands it has room to time (two timestamps each, in one query pool); past it a command is counted, not timed (ProfReport::dropped). A step of the Qwen4
    /// model makes about 2100: the default has room for it; a software driver pays for the pool's size on every submit, so a small test asks for less.
    Outcome profile_begin(uint32_t max_events = 4096);
    /// Waits for the queue, reads the timestamps and the counters into `out`, and stops timing.
    Outcome profile_end(ProfReport& out);
    bool profiling() const { return profiling_; }
    uint64_t semaphore_waits() const { return semaphore_waits_; }
    /// What priority the second queue has and why (said in the log when a queue is made).
    const std::string& priority_note() const { return priority_note_; }
    /// The lifetime contract: a Buffer or HostBuffer freed while queued work that no completed event covers still uses it is counted
    /// and logged (the free is still made safe by deferring it). On by default where NDEBUG is not defined.
    void set_lifetime_check(bool on) { lifetime_check_ = on; }
    /// The CPU engine's Q8_0 activation rule, which quantize_q8_0 follows so that a pair rounds alike on the card and on the host: both CPU
    /// builds take d = amax / 127 (stored fp16) and round x * id to nearest, a tie to even, and differ only in id: NEON 1 / d, AVX2 127 / amax.
    /// This build's rule by default; a test sets the other build's to check it on this host.
    static constexpr uint32_t kQ8RuleReciprocal = 0, kQ8RuleRatio = 1;
    uint32_t q8_rule() const { return q8_rule_; }
    void set_q8_rule(uint32_t rule) { q8_rule_ = rule == kQ8RuleRatio ? kQ8RuleRatio : kQ8RuleReciprocal; }
    uint64_t lifetime_breaches() const { return lifetime_breaches_; }
    /// Event semaphores whose signal is still pending, kept until it is reached; buffers freed under queued work, kept until it is done.
    uint64_t parked_events() const { return retired_.size(); }
    uint64_t deferred_buffers() const { return deferred_.size(); }
    const std::string& last_lifetime_breach() const { return last_breach_; }
    void set_sync_timeout_ns(uint64_t ns) { sync_timeout_ns_ = ns; }
    uint64_t sync_timeout_ns() const { return sync_timeout_ns_; }
    /// The device's own bound; the least one from a wait that gave up until one succeeds again, so that closing down after a hang does not wait the full time for every queue.
    uint64_t host_wait_bound_ns() const override { return gave_up_ ? kHostWaitLeastNs : std::max(sync_timeout_ns_, kHostWaitLeastNs); }
    void set_reduce_mode(ReduceMode m);
    ReduceMode reduce_mode() const { return reduce_mode_; }
    /// vkAllocateMemory calls made so far (every block of every pool).
    uint32_t memory_blocks() const { return memory_blocks_; }
    /// Pipelines made so far for a reducing shader, by how its reduction runs: [0] subgroup operations, [1] the shared
    /// tree chosen by the specialization constant, [2] the module without subgroup operations.
    uint32_t reduce_pipelines(int how) const;
    uint64_t live_buffers() const { return buffers_.size(); }
    bool lost() const { return !lost_reason_.empty(); }
    const std::string& lost_reason() const { return lost_reason_; }
    /// Waits for everything pending on every queue, bounded by the sync timeout.
    Outcome drain();
    void host_wait_closed() { if (host_waits_open_ > 0 && --host_waits_open_ == 0) behind_submits_ = behind_commands_ = 0; }
    /// Host events (signal_from_host) whose wait is queued and not yet fired or let go: while any is open the pending-submit limits do not drain (see host_waits_open_).
    int host_events_open() const { return host_waits_open_; }
    /// Commands of the device's own queue are gathered into the batch command buffer when batching is on, and also while a host event is open even if batching is off: nothing behind the
    /// event can start before the host fires it, so one submission per command there would only grow the queue's pending work (a driver loses the device at some thousands of submits
    /// waiting on one semaphore). fire() and a let-go event submit what was gathered only because of the event (flush_after_host_event).
    bool gathering() const { return batching_ || host_waits_open_ > 0; }
    /// A submission made now counts toward the open stretch of host events (host_queue_peak).
    void note_submit_behind_host() { if (host_waits_open_ > 0) host_peak_.submits = std::max(host_peak_.submits, ++behind_submits_); }
    Outcome flush_after_host_event() { return batching_ ? Outcome{} : flush_all(); }
    /// The most submissions and commands made while a host event was open, one open stretch at a time (it ends when the last open event is fired or let go), and the most events open at once:
    /// what the engine's own worst case is, counted where the work is made (model_run --profile prints it).
    struct HostQueuePeak { uint64_t submits = 0, commands = 0; int events = 0; };
    const HostQueuePeak& host_queue_peak() const { return host_peak_; }
    /// TEST HOOK: the most submissions that may queue behind an open host event (default kMaxQueuedBehindHost), so a test reaches the refusal without making thousands.
    /// It is looked at from kMaxPendingSubmits on: a smaller number acts as that one.
    void set_queued_behind_host_limit(uint32_t n) { behind_host_limit_ = n; }
    /// A test hook: the next n looks at whether a parked semaphore has reached its value say "not yet", as a driver does when the fence of the work is
    /// signalled before the semaphore's counter shows it (the spec does not promise the order).
    void set_settled_lag_for_test(uint32_t n) { settled_lag_ = n; }
    /// TEST HOOK (the microbench): dispatches of `from` run `to` instead, with the grid's workgroup count divided by `grid_divisor` (rounded up; a variant that takes several rows a workgroup).
    /// Nothing else about the dispatch changes (the bindings, the push constants, the order), so an op runs through its own checks and the substituted shader does the work. `to` = Count clears.
    void set_shader_substitute(ShaderId from, ShaderId to, uint32_t grid_divisor = 1, bool divide_x = false) { substitutes_[(size_t) from] = {to, grid_divisor < 1 ? 1u : grid_divisor, divide_x}; }
    /// TEST HOOK (the microbench): no pipeline barrier is recorded between the commands of a batch (independent commands then overlap on the GPU; the results of dependent ones are not defined).
    /// The measure of what the barriers cost; never on in a model.
    void set_barriers_elided(bool on) { barriers_elided_ = on; }
    /// HAZARD BARRIERS (off by default): in a batch, a command gets a pipeline barrier before it only if it conflicts with a command since the last barrier (it reads or writes a range an earlier
    /// one wrote, or writes a range one read), so independent commands overlap on the GPU. What a command touches comes from its bindings (readonly ones from the shader's SPIR-V, the rest
    /// read and write), copies and fills by their ranges. Bit for bit the same results: a barrier is only left out where no hazard exists.
    void set_hazard_barriers(bool on) { hazard_barriers_ = on; }
    bool hazard_barriers() const { return hazard_barriers_; }
    /// Pipeline barriers recorded between commands so far, and commands appended to a batch with none before them (hazard barriers on).
    uint64_t barriers_recorded() const { return barriers_recorded_; }
    uint64_t commands_unbarriered() const { return commands_unbarriered_; }
    /// The bindings of a shader the SPIR-V says it may write (bit i = binding i); false when its pipeline cannot be made here. For the tests.
    bool shader_write_mask(ShaderId id, uint32_t& mask);
    /// TEST HOOK: the `nth` (1-based) command that conflicts with an earlier one gets NO barrier (0: none dropped): a synchronization validation layer, or a result, must show it.
    void drop_hazard_barrier_for_test(uint64_t nth) { drop_nth_ = nth; hazard_seen_ = 0; }
    /// Dispatches made beyond the first of an op because a tensor was bound as several ranges.
    uint64_t split_dispatches() const { return split_dispatches_; }
    /// Free device memory now: the driver's budget when it has one, else the total minus what this device allocated.
    uint64_t free_bytes();
    /// Makes the device ignore the driver's budget, so the total-minus-own-allocations path can be tested.
    void set_budget_for_test(bool use);
    /// Bytes of device memory this device has allocated itself (the blocks of its pools).
    uint64_t memory_allocated_bytes() const { return allocated_bytes_; }
    /// Bytes of the buffers that are alive, the host's among them: what was asked for, without the rounding to blocks.
    uint64_t memory_buffer_bytes() const {
        uint64_t sum = 0;
        for (const auto& b : buffers_) sum += b.second.bytes;
        return sum;
    }
    /// The host buffer as a device buffer an op can read or write (an allocated or imported host range).
    Outcome host_as_buffer(const HostBuffer&, Buffer&) override;
    /// Which queue make_queue hands out.
    SecondQueue second_queue_kind() const { return pd_.queues.second; }
    bool has_host_import() const { return pd_.host_import && api_.GetMemoryHostPointerPropertiesEXT != nullptr; }
    size_t host_import_alignment() const { return (size_t) pd_.host_import_alignment; }
    /// The device has VK_KHR_shader_integer_dot_product; whether this build made the shader for it; and whether the Q8_0 matvec takes
    /// the integer-dot path now (the hardware, the shader and not turned off by a test).
    bool has_int8_dot_hardware() const { return int8_dot_hw_; }
    bool has_int8_dot_usable() const { return int8_dot_hw_ && int_dot_shader_built(); }
    bool has_int8_dot() const { return use_int8_dot_; }
    void set_int8_dot_for_test(bool use) { use_int8_dot_ = use && has_int8_dot_usable(); }
    // ---- the pipeline cache and the submits, for the tests ----
    uint64_t pipelines_created() const { return pipelines_created_; }               ///< vkCreateComputePipelines calls (one pipeline each)
    uint64_t pipeline_cache_loaded_bytes() const { return cache_loaded_bytes_; }    ///< bytes of a cache file the device started from
    uint64_t pipeline_cache_hits() const { return cache_hits_; }                    ///< pipelines the driver reports it took from the cache
    bool has_pipeline_feedback() const { return pd_.api_version >= VK_API_VERSION_1_3; }   ///< the driver reports cache hits per pipeline
    uint64_t pipeline_cache_bytes();                                                ///< the cache's size now
    const std::string& pipeline_cache_ignored() const { return cache_ignored_; }    ///< why a cache file was not used; empty when it was or none existed
    const std::string& pipeline_cache_path() const { return cache_path_; }
    /// vkQueueSubmit calls made so far, counted at the one wrapper every submission goes through.
    uint64_t submit_count() const { return submit_count_; }
    /// A device buffer of at least `bytes` this device owns and reuses (the quantised activations of the integer-dot matvec).
    Outcome scratch_buffer(uint64_t bytes, Buffer& out);
    bool can_address_buffers() const override { return address_; }
    Outcome buffer_address(const Buffer&, uint64_t& address) override;
    bool has_timeline_semaphores() const { return timeline_ && api_.WaitSemaphores != nullptr; }

private:
    friend class VulkanQueue;
    friend class VulkanRecording;
    VulkanDevice() = default;
    enum class PoolKind { Device, Host };
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkBuffer buffer = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
    };
    struct Pool {
        uint32_t memory_type = 0;
        bool host_visible = false;
        std::vector<Block> blocks;
        std::unique_ptr<Suballocator> sub;
    };
    struct BufferInfo {
        Pool* pool = nullptr;            ///< null for an imported host range, which owns its buffer and memory
        Allocation at;
        uint64_t bytes = 0;
        VkBuffer own_buffer = VK_NULL_HANDLE;
        VkDeviceMemory own_memory = VK_NULL_HANDLE;
    };
    struct Pipeline {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkShaderModule module = VK_NULL_HANDLE;
        uint32_t bindings = 0;
        uint32_t write_mask = 0xFFFFFFFFu;   ///< bit i: binding i may be written by the shader (not declared readonly); from the SPIR-V, all ones where it cannot be read
    };

    MatrixFeaturesOn matrix_on_;
    Outcome init(std::shared_ptr<Runtime> runtime, int index, const std::string& cache_dir, const MatrixSupport* pretended);
    // the pipeline statistics (vk_pipeline_stats.cpp): the feature to enable when the device has it (false: a line says why not), the entry points, and one pipeline's line
    bool prepare_pipeline_statistics(VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR& feature);
    void load_pipeline_statistics();
    void report_pipeline(const char* kernel, const char* module, const VkSpecializationInfo* spec, VkPipeline pipeline);
    void pipeline_stats_line(const std::string& text);
    bool pipeline_stats_ = false;   ///< asked for, and once the device is made: the driver answers
    std::vector<std::string> pipeline_stats_lines_;
    bool one_queue_ = false;   ///< create(..., one_queue): this device is planned with one queue only
    Outcome select_device(std::shared_ptr<Runtime> runtime, int index);
    void plan_queue_infos(const QueuePlan& plan, std::vector<VkDeviceQueueCreateInfo>& qi, VkDeviceQueueGlobalPriorityCreateInfoKHR& global, bool& use_global);
    std::vector<const char*> device_extensions(bool use_global) const;
    Outcome create_logical_device();
    Outcome load_device_functions();
    Outcome open_queue_and_pools();
    void load_pipeline_cache(const std::string& cache_dir);
    void save_pipeline_cache();
    Outcome init_queue(VulkanQueue& q, VkQueue handle, uint32_t family, bool compute);
    void retire_queue(VulkanQueue& q);
    Outcome make_pool(PoolKind kind, Pool*& out);
    Outcome make_block(Pool& p, uint32_t index, uint64_t bytes);
    Outcome alloc_in(Pool& pool, uint64_t bytes, Buffer& out);
    Outcome fail(const char* call, VkResult r);
    /// Begins (or appends to the batch with) the command buffer of one command. `acc` says what the command reads and writes: with hazard barriers on, the barrier before an appended command is
    /// recorded only if it conflicts with the commands since the last barrier; without them (the default), or when `acc` is null, it is always recorded.
    Outcome begin_cb(VulkanQueue& q, VkCommandBuffer& cb, const CommandAccess* acc);
    /// `fresh`: the command buffer was begun by begin_cb (it is ended here and counted in the queue's pool); not fresh is a recording's.
    Outcome submit(VulkanQueue& q, VkCommandBuffer cb, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals, bool fresh = true);
    /// The submission itself (vkQueueSubmit): what submit does when nothing is batched, and what a flushed batch is.
    Outcome submit_now(VulkanQueue& q, VkCommandBuffer cb, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals, bool fresh);
    /// Submits the queue's open batch (its commands, the waits it starts with and the signals it ends with); nothing open: nothing.
    Outcome flush_batch(VulkanQueue& q);
    Outcome flush_all();   ///< flush_batch of every queue
    /// The serial the next submit of `q` will have, counting an open batch as that submit: what an event recorded now completes with.
    uint64_t next_serial(const VulkanQueue& q) const { return q.submitted + (q.batch_open() ? 1 : 0); }
    uint32_t desc_sets_used_ = 0;   ///< descriptor sets taken from desc_pool_ since the last drain
    /// Host events (signal_from_host) whose wait is queued and not yet fired. While any is open a drain would wait on the very submit that waits for the host, so the limits that drain
    /// (kMaxPendingSubmits, kMaxDescriptorSets) do not: the fences and command buffers grow past the first, and the sets refuse with a reason.
    int host_waits_open_ = 0;
    struct ShaderSubstitute { ShaderId to = ShaderId::Count; uint32_t grid_divisor = 1; bool divide_x = false; };
    ShaderSubstitute substitutes_[(size_t) ShaderId::Count];   ///< set_shader_substitute
    bool barriers_elided_ = false;                              ///< set_barriers_elided
    bool hazard_barriers_ = false;                              ///< set_hazard_barriers
    uint64_t barriers_recorded_ = 0, commands_unbarriered_ = 0, drop_nth_ = 0, hazard_seen_ = 0;
    uint64_t prof_barriers0_ = 0, prof_unbarriered0_ = 0;
    KernelPlan kernel_plan_;                                    ///< select_kernels
    const ProvenForm* test_proven_ = nullptr;                   ///< set_proven_forms_for_test
    size_t test_proven_n_ = 0;
    Outcome behind_host_refusal(const VulkanQueue& q) const;
    void record_barrier(VkCommandBuffer cb, bool compute, bool host_wrote = false);   ///< host_wrote: with the host stage and its writes in the first scope (VulkanQueue::host_writes_behind)
    void write_descriptors(VkDescriptorSet set, const Binding* bindings, uint32_t n_bindings);
    bool expert_rows_fit(uint32_t rows) const;                    ///< select_kernels: a rows-a-workgroup expert variant fits the device
    // the planners of select_kernels, one a family (vk_kernel_plan.cpp)
    Outcome plan_experts(KernelPlan& plan, const KernelChoices& c, bool shuffle, int& rows, std::string& said) const;
    std::string plan_matrix_experts(KernelPlan& plan, const KernelChoices& c) const;   ///< the fp16 kernel into the plan, or why it cannot run
    void plan_expert_one_token(KernelPlan& plan, const KernelChoices& c, std::string& said) const;   ///< the one-token experts into the plan, or why they cannot run
    std::vector<uint32_t> specialization_of(ShaderId id, uint32_t via_shared) const;   ///< the values of constants 0, 1, ... its pipeline is made with
    void plan_dense(KernelPlan& plan, const KernelChoices& c, bool shuffle, std::string& said) const;
    void plan_dense_matrix(KernelPlan& plan, const KernelChoices& c, std::string& said) const;
    void plan_int8_matrix(KernelPlan& plan, const KernelChoices& c, std::string& said) const;
    std::string int8_shape_refusal(const MatrixShape& shape) const;
    bool int8_module_of_plan(ShaderId id) const;
    void plan_attention(KernelPlan& plan, const KernelChoices& c, std::string& said) const;
    bool dense_tokens_fit() const;                                ///< select_kernels: the 16-tokens dense matvecs fit the device (64 invocations, 16 trees of 64 floats)
    int fit_expert_rows(int asked, std::string& said) const;       ///< select_kernels: the rows a workgroup the device takes, what it refused said
    void apply_substitute(ShaderId& shader, uint32_t& groups_x, uint32_t& groups_y) const;   ///< set_shader_substitute
    /// The memory dependency that makes the device's writes visible to the HOST: what an event the host will wait on (record) carries, so the host's reads after the wait see them.
    void record_host_barrier(VkCommandBuffer cb, bool compute);
    Outcome show_host(VulkanQueue& q);   ///< what the queue's work wrote becomes visible to the host once it is done: sync()
    /// The ordering before a command: the barrier, unless hazard barriers are on and the command conflicts with nothing since the last one (see begin_cb). `first`: the first command of a batch (always
    /// ordered after what was submitted before it).
    void order_before(VulkanQueue& q, VkCommandBuffer cb, const CommandAccess* acc, bool first);
    Outcome record_dispatch(VulkanQueue& q, ShaderId shader, const void* pipeline, const RecordDispatch& d);
    Outcome not_while_recording(const char* what) const;
    void retire_recording(VulkanRecording& r);
    Outcome shader_fits(ShaderId id, const ShaderBlob& blob) const;
    Outcome pipeline_for(ShaderId id, Pipeline*& out);
    Outcome create_shader_module(const ShaderBlob& blob, Pipeline& p);       ///< the module of the shader
    Outcome create_descriptor_layout(const ShaderBlob& blob, Pipeline& p);    ///< the set layout of the pipeline
    Outcome create_pipeline_layout(const ShaderBlob& blob, Pipeline& p);      ///< the pipeline layout, with the push constants
    Outcome create_compute_pipeline(ShaderId id, const ShaderBlob& blob, const std::vector<uint32_t>& constants, Pipeline& p);   ///< the pipeline itself
    void destroy_pipelines();
    Outcome copy_cmd(VulkanQueue& q, const Binding& src, uint64_t src_off, const Binding& dst, uint64_t dst_off, uint64_t bytes,
                     bool host_reads_after);
    void release_info(const BufferInfo& b);
    void free_unchecked(Buffer& b, bool hold = false);   // hold: kept until the next drain whatever is in flight (a copy gathered in a batch still reads it)
    /// Every queue's outstanding submits waited for, each at most the sync timeout; false when any is still pending.
    bool wait_fences_bounded();
    /// No queue has a submit pending (a poll).
    bool queues_idle();
    bool semaphore_settled(VkSemaphore s, uint64_t value);
    /// Destroys the parked semaphores whose signal has been reached and that no pending submit can still name.
    void reap_retired();
    void reap_queues();   // the library's own staging: freed under queued work by design
    void release_deferred();
    void destroy_kept();
    void let_go_of_queries();   // the profiler's query pool: destroyed, or kept while submitted work may still write it
    bool anything_pending() const;
    void fill_sharing(VkBufferCreateInfo& bi);
    VulkanQueue& as_queue(Queue& q) { return static_cast<VulkanQueue&>(q); }

    std::shared_ptr<Runtime> runtime_;
    VkApi api_;
    int index_ = 0;
    DeviceDesc desc_;
    PhysicalDevice pd_;
    VkDevice device_ = VK_NULL_HANDLE;
    bool timeline_ = false;                       ///< timeline semaphores were enabled at creation
    bool int8_dot_hw_ = false, use_int8_dot_ = false;
    bool address_ = false;                        ///< buffers are made with device addresses (bufferDeviceAddress enabled and its entry point loaded)
    VkBufferUsageFlags block_usage() const;   ///< what every block buffer is for: storage, copies, and its device address when the device gives one
    Buffer scratch_;                              ///< see scratch_buffer
    bool budget_ext_ = false;                     ///< VK_EXT_memory_budget was enabled at creation
    bool use_budget_ = false;
    uint32_t sharing_families_[2] = {0, 0};       ///< both families when buffers are shared between two (concurrent)
    uint32_t sharing_count_ = 0;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    std::vector<VulkanQueue*> queues_;            ///< every queue made by make_queue, still alive
    std::vector<std::unique_ptr<Pool>> pools_;    ///< one per memory type in use
    Pool* device_pool_ = nullptr;                 ///< where device buffers come from
    Pool* host_pool_ = nullptr;                   ///< where staging and host-visible buffers come from (may be the same pool)
    std::unordered_map<uint64_t, BufferInfo> buffers_;
    std::map<const void*, uint64_t> host_ids_;    ///< host buffers handed out, by pointer, to their buffer id
    std::vector<BufferInfo> deferred_;            ///< freed while work was in flight: released after the next drain
    struct Kept {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkDescriptorPool sets = VK_NULL_HANDLE;
        VkQueryPool queries = VK_NULL_HANDLE;
    };
    std::vector<Kept> kept_;                      ///< let go after a wait that timed out: destroyed after the next drain that succeeds
    uint64_t next_id_ = 1;
    uint64_t submit_count_ = 0;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    std::string cache_ignored_, cache_path_;
    uint64_t cache_loaded_bytes_ = 0, pipelines_created_ = 0, cache_hits_ = 0;
    uint32_t storage_limit_override_ = 0;            // limit_storage_buffers: 0 is the device's own
    uint32_t invocation_limit_override_ = 0;   // limit_workgroup_invocations: 0 is the device's own
    ShuffleLimit shuffle_limit_ = ShuffleLimit::Device;   // limit_subgroup_shuffle
    uint32_t shared_limit_override_ = 0, push_limit_override_ = 0;   // limit_shared_memory, limit_push_constants: 0 is the device's own
    std::vector<std::string> binding_refusals_;      // the ops dropped for the limit, each with its reason
    void apply_binding_limit();                      // ops_ = the table, less the ops whose shaders bind more buffers than the limit
    uint32_t memory_blocks_ = 0;
    uint64_t allocated_bytes_ = 0;
    uint64_t split_dispatches_ = 0;
    uint64_t sync_timeout_ns_ = kSyncTimeoutNs;
    bool gave_up_ = false;                        ///< the last bounded wait for an event (of at least kHostWaitLeastNs) did not see it complete: see host_wait_bound_ns
    ReduceMode reduce_mode_ = ReduceMode::Subgroup;
    std::map<std::pair<int, int>, Pipeline> pipelines_;
    std::string lost_reason_;
    VulkanRecording* active_recording_ = nullptr;   ///< at most one recording is open at a time
    std::vector<VulkanRecording*> recordings_;      ///< every recording still alive
    uint64_t fill_commands_ = 0, semaphore_waits_ = 0, dispatch_commands_ = 0, copy_commands_ = 0, host_barriers_ = 0, dispatch_workgroups_ = 0;
    uint64_t shader_count_[(size_t) ShaderId::Count] = {};     ///< dispatches of each shader (VulkanDevice::dispatch), for kernels_ran
    uint64_t shader_groups_[(size_t) ShaderId::Count] = {};    ///< the workgroups they asked for
    HostBarrier last_host_barrier_, last_host_write_barrier_;
    uint64_t host_write_barriers_ = 0;
    // profiling state (vk_profile.cpp)
    bool profiling_ = false;
    VkQueryPool prof_pool_ = VK_NULL_HANDLE;
    uint32_t prof_events_ = 0, prof_capacity_ = 0;   ///< commands recorded since profile_begin, each two queries, and the pool's room for them; past it they are counted in prof_dropped_ only
    uint64_t prof_dropped_ = 0;
    std::vector<std::string> prof_labels_;
    bool batching_ = false;                 ///< command batching on the device's own queue (set_batching; vk_batch.cpp)
    uint32_t behind_host_limit_ = kMaxQueuedBehindHost;   ///< the limit the refusal uses (a test hook sets it)
    uint32_t settled_lag_ = 0;                            ///< see set_settled_lag_for_test
    uint64_t behind_submits_ = 0, behind_commands_ = 0;   ///< submissions and commands made in the open stretch of host events
    HostQueuePeak host_peak_;
    uint64_t prof_submit0_ = 0, prof_dispatch0_ = 0, prof_copy0_ = 0, prof_sem0_ = 0;
    uint64_t prof_fence_waits_ = 0, prof_readbacks_ = 0, prof_dispatch_ns_ = 0, prof_submit_ns_ = 0, prof_wait_ns_ = 0, prof_readback_ns_ = 0;
    uint32_t prof_open(VkCommandBuffer cb, const VulkanQueue& q, const char* label);   ///< the first timestamp of a command on the compute queue: its event, or UINT32_MAX
    void prof_close(VkCommandBuffer cb, uint32_t event);                               ///< the second
    std::string priority_note_;
    uint32_t q8_rule_ = platform::kArm64 ? kQ8RuleReciprocal : kQ8RuleRatio;
#ifdef NDEBUG
    bool lifetime_check_ = false;
#else
    bool lifetime_check_ = true;
#endif
    struct Retired {
        VkSemaphore semaphore;
        uint64_t value;
    };
    std::vector<Retired> retired_;       ///< event semaphores whose signal is pending: destroyed once reached, never before
    struct RetiredQueue {
        VkCommandPool pool;
        std::vector<VkFence> fences;
        uint32_t pending;
    };
    std::vector<RetiredQueue> retired_queues_;   ///< queues let go with a submit pending: pool and fences kept until it is done
    uint64_t lifetime_breaches_ = 0;
    std::string last_breach_;
    struct Use {
        VulkanQueue* queue;
        uint64_t serial;
    };
    std::unordered_map<uint64_t, std::vector<Use>> uses_;   ///< buffer id -> the submits that use it
    VulkanQueue queue_;
    OpTable ops_;
};

/// A replayable record of dispatches: one command buffer (not one-time), the descriptor sets that bind the buffers, and a scratch
/// buffer of its own for ops that need one. It holds the buffers, not their values. Free it before the device and before the buffers.
class VulkanRecording : public Recording {
public:
    ~VulkanRecording() override;
    VulkanDevice* owner = nullptr;
    uint32_t family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorPool sets = VK_NULL_HANDLE;
    uint32_t dispatches = 0;
    bool open = true;          ///< between record_begin and record_end
    bool in_flight = false;    ///< replayed and not yet waited for
    std::vector<Buffer> scratch;   ///< grown, never replaced: earlier dispatches keep the buffer they bound
};

/// A timeline semaphore at a value: a point in a queue's order, or one the host completes.
class VulkanEvent : public Event {
public:
    ~VulkanEvent() override;
    bool ready() const override;
    Outcome wait() override;
    Outcome wait_for(uint64_t ns) override;
    Outcome fire() override;
    VulkanDevice* owner = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 1;
    bool host_side = false;
    bool fired = false;   ///< fire() was called: the wait it ends is closed (VulkanDevice::host_waits_open_)
    VulkanQueue* queue = nullptr;   ///< the queue it was recorded on (null for a host event); events die before their queue
    uint64_t serial = 0;            ///< that queue's submits up to this one are complete when the event is
};

/// The op table of a Vulkan device (vk_ops.cpp).
OpTable vulkan_op_table();

}  // namespace basalt::backend::vulkan_detail
