// tests/backend/recording_backend.hpp - a device that runs on the host and keeps a log: every copy, fill, record, wait and fire is
// appended with its queue, so a test asserts what was issued and in which order, not when it finished. Work does not run when it is
// issued: it waits in its queue until the host waits on an event (or syncs), as it would on a device, so a buffer freed under
// queued work, an event behind an event nobody completed, and a failed op are all real states here.
//
// It also enforces the contracts of include/basalt/backend/backend.hpp and counts each breach: a buffer freed while queued work
// still uses it, a queue destroyed with events alive, a device destroyed with queues alive. A failed op poisons its queue: every
// later op of the queue is skipped and every event recorded after it fails, as does an event chained to a failed one.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fake {

using namespace basalt::backend;

enum class What { CopyIn, CopyOut, CopyDev, Fill, Record, Wait, Signal, Fire, Op };
/// The ops the recording device fills (Entry::event of a What::Op entry).
enum OpCode { kOpRoute = 1, kOpGateUp, kOpDown, kOpCombine, kOpAdd, kOpQuantize };

struct Entry {
    What what = What::CopyIn;
    int queue = 0;
    uint64_t buf = 0, off = 0, bytes = 0;
    int event = -1;        ///< Record, Wait, Signal and Fire: the event's number
    std::vector<uint64_t> touches;   ///< the device buffers a copy or an op uses (read or written: not told apart), for a happens-before check
};

enum class EvState { Pending, Done, Failed };
struct EvData {
    int id = 0;
    int queue = 0;         ///< the queue the event is in the order of
    bool host = false;     ///< completed by Event::fire
    EvState state = EvState::Pending;
    std::string why;
};

struct Pending {
    std::function<Outcome()> run;       ///< a data op; empty for a record or a wait
    std::vector<uint64_t> bufs;         ///< device buffers it uses, held in flight until it ran or was skipped
    std::vector<const void*> hosts;     ///< host buffers likewise
    std::shared_ptr<EvData> record;     ///< completes this event when reached
    std::shared_ptr<EvData> wait_on;    ///< blocks until this event is settled
};

class RecQueue;
class RecDevice;

/// A slow device without a clock: a bounded wait shorter than `event_takes_ns` gives up at once, as if the time had passed; a longer one finds the event completed. `wait_bound_ns` is what the
/// device says of its own bound (Device::host_wait_bound_ns). For every recording device of the process; Slow sets them for a scope.
inline uint64_t event_takes_ns = 0, wait_bound_ns = kHostWaitLeastNs;
struct Slow {
    Slow(uint64_t takes, uint64_t bound) { event_takes_ns = takes; wait_bound_ns = bound; }
    ~Slow() { event_takes_ns = 0; wait_bound_ns = kHostWaitLeastNs; }
};

struct Book {                           ///< shared, so a destructor that runs late can still count
    int freed_in_use = 0;               ///< buffers freed under queued work
    int order_violations = 0;           ///< queues destroyed with events alive, devices with queues alive
    int live_queues = 0;
    std::map<int, int> live_events;     ///< per queue
    std::map<int, RecQueue*> queues;
    std::map<uint64_t, int> in_flight;  ///< device buffer id -> ops using it
    std::map<const void*, int> host_in_flight;
    std::string last_breach;
    int fail_data_op = 0;               ///< the n-th data op that executes fails (1-based); 0: none
    int data_ops_run = 0;
    RecDevice* dev = nullptr;
};

class RecQueue : public Queue {
public:
    RecQueue(std::shared_ptr<Book> b, int i, QueuePriority p) : book(std::move(b)), id(i), prio(p) {
        ++book->live_queues;
        book->queues[id] = this;
    }
    ~RecQueue() override {
        if (book->live_events[id] > 0) {
            ++book->order_violations;
            book->last_breach = "queue " + std::to_string(id) + " destroyed with events alive";
        }
        --book->live_queues;
        book->queues.erase(id);
    }
    std::shared_ptr<Book> book;
    int id;
    QueuePriority prio;
    std::deque<Pending> ops;
    bool poisoned = false;
    std::string why;
};

class RecEvent : public Event {
public:
    RecEvent(std::shared_ptr<Book> b, std::shared_ptr<EvData> d) : book(std::move(b)), data(std::move(d)) { ++book->live_events[data->queue]; }
    // a host event dropped before the host fired it is completed, so the work queued behind it can end (as a real device does)
    ~RecEvent() override {
        if (data->host && data->state == EvState::Pending) data->state = EvState::Done;
        --book->live_events[data->queue];
    }
    bool ready() const override { return data->state != EvState::Pending; }   // settled: completed or failed
    Outcome wait() override { return settle(false, 0); }
    Outcome wait_for(uint64_t ns) override { return settle(true, ns); }
    Outcome fire() override;
    std::shared_ptr<Book> book;
    std::shared_ptr<EvData> data;

private:
    Outcome settle(bool bounded, uint64_t ns);
};

class RecDevice : public Device {
public:
    RecDevice() : book_(std::make_shared<Book>()) {
        book_->dev = this;
        desc_.name = "recording device";
        queues_.push_back(std::make_unique<RecQueue>(book_, 0, QueuePriority::Normal));
        table_.moe_route = &RecDevice::fake_route;
        table_.moe_gate_up_fp4 = &RecDevice::fake_gate_up;
        table_.moe_down_fp4 = &RecDevice::fake_down;
        table_.moe_combine = &RecDevice::fake_combine;
        table_.moe_gate_up_banked = &RecDevice::fake_gate_up_banked;
        table_.moe_down_banked = &RecDevice::fake_down_banked;
        table_.add = &RecDevice::fake_add;
        table_.quantize_q8_0 = &RecDevice::fake_quantize;
    }
    ~RecDevice() override {
        if (book_->live_queues > 1) {   // the device's own queue is one of them
            ++book_->order_violations;
            book_->last_breach = "device destroyed with queues alive";
        }
        queues_.clear();
        book_->dev = nullptr;
    }

    const DeviceDesc& desc() const override { return desc_; }
    uint64_t host_wait_bound_ns() const override { return wait_bound_ns; }
    Outcome alloc(uint64_t bytes, bool, Buffer& out) override {
        out.id = ++next_;
        out.bytes = bytes;
        mem_[out.id].assign(bytes, 0);
        return {};
    }
    void free(Buffer& b) override {
        if (book_->in_flight[b.id] > 0) {
            ++book_->freed_in_use;
            book_->last_breach = "buffer " + std::to_string(b.id) + " freed with queued work using it";
        }
        mem_.erase(b.id);
        b = {};
    }
    Outcome upload(const Buffer& b, uint64_t off, const void* src, uint64_t bytes, Queue& q) override {
        drain(static_cast<RecQueue&>(q).id);
        uint64_t n = 0;
        unsigned char* p = view(b.id, n);
        if (p == nullptr || off > n || bytes > n - off) return {false, "upload: bad range"};
        std::memcpy(p + off, src, bytes);
        return {};
    }
    Outcome download(const Buffer& b, uint64_t off, void* dst, uint64_t bytes, Queue& q) override {
        drain(static_cast<RecQueue&>(q).id);
        uint64_t n = 0;
        unsigned char* p = view(b.id, n);
        if (p == nullptr || off > n || bytes > n - off) return {false, "download: bad range"};
        std::memcpy(dst, p + off, bytes);
        return {};
    }
    Queue& queue() override { return *queues_[0]; }
    Outcome sync() override {
        for (auto& [id, q] : book_->queues) drain(id);
        for (auto& [id, q] : book_->queues) {
            if (q->poisoned) return {false, "sync: queue " + std::to_string(id) + " failed: " + q->why};
            if (!q->ops.empty()) return {false, "sync: queue " + std::to_string(id) + " is blocked behind an event nobody completed"};
        }
        return {};
    }
    const OpTable& ops() const override { return table_; }
    Outcome make_queue(std::unique_ptr<Queue>& out, QueuePriority p = QueuePriority::Normal) override {
        prios.push_back(p);
        out = std::make_unique<RecQueue>(book_, ++next_queue_, p);
        return {};
    }
    Outcome alloc_host(uint64_t bytes, HostBuffer& out) override {
        hosts_.push_back(std::make_unique<std::vector<unsigned char>>(bytes, (unsigned char) 0));
        out.ptr = hosts_.back()->data();
        out.bytes = bytes;
        out.device_readable = true;
        const uint64_t id = ++next_;
        alias_[id] = {hosts_.back()->data(), bytes};
        host_ids_[out.ptr] = id;
        return {};
    }
    Outcome register_host(void*, uint64_t, HostBuffer&) override { return {false, "not here"}; }
    void free_host(HostBuffer& h) override {
        const auto alias = host_ids_.find(h.ptr);
        if (book_->host_in_flight[h.ptr] > 0 || (alias != host_ids_.end() && book_->in_flight[alias->second] > 0)) {
            ++book_->freed_in_use;
            book_->last_breach = "host buffer freed with queued work using it";
        }
        h = {};   // the bytes stay until the device goes, so a queued copy cannot fault the test
    }
    Outcome copy_async(Queue& q, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t so, uint64_t bytes) override {
        const uint64_t id = dst.id;
        const unsigned char* from = static_cast<const unsigned char*>(src.ptr) + so;
        return issue_host_copy(q, What::CopyIn, id, off, bytes, src.ptr, [this, id, off, from, bytes] { return into(id, off, from, bytes); });
    }
    Outcome copy_async(Queue& q, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t so, uint64_t bytes) override {
        const uint64_t id = src.id;
        unsigned char* to = static_cast<unsigned char*>(dst.ptr) + off;
        return issue_host_copy(q, What::CopyOut, id, so, bytes, dst.ptr, [this, id, so, to, bytes] { return outof(id, so, to, bytes); });
    }
    Outcome copy_async(Queue& q, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t so, uint64_t bytes) override {
        const uint64_t d = dst.id, s = src.id;
        Pending p;
        p.run = [this, d, off, s, so, bytes]() -> Outcome {
            uint64_t n = 0;
            unsigned char* p = view(s, n);
            if (p == nullptr || so + bytes > n) return {false, "buffer freed under queued work"};
            return into(d, off, p + so, bytes);
        };
        p.bufs = {d, s};
        return issue(q, What::CopyDev, std::move(p), d, off, bytes);
    }
    Outcome fill_async(Queue& q, const Buffer& b, uint64_t off, uint64_t bytes, uint32_t value) override {
        if (off % 4 != 0 || bytes % 4 != 0) return {false, "fill_async: offset and size must be multiples of 4"};
        const uint64_t id = b.id;
        Pending p;
        p.run = [this, id, off, bytes, value]() -> Outcome {
            uint64_t n = 0;
            unsigned char* p = view(id, n);
            if (p == nullptr || off > n || bytes > n - off) return {false, "buffer freed under queued work"};
            for (uint64_t i = 0; i < bytes; i += 4) std::memcpy(p + off + i, &value, 4);
            return {};
        };
        p.bufs = {id};
        return issue(q, What::Fill, std::move(p), id, off, bytes);
    }
    Outcome record(Queue& q, std::unique_ptr<Event>& out) override {
        RecQueue& rq = static_cast<RecQueue&>(q);
        auto d = std::make_shared<EvData>();
        d->id = ++next_event_;
        d->queue = rq.id;
        Pending p;
        p.record = d;
        rq.ops.push_back(std::move(p));
        log.push_back({What::Record, rq.id, 0, 0, 0, d->id, {}});
        out = std::make_unique<RecEvent>(book_, d);
        return {};
    }
    Outcome wait(Queue& q, const Event& e) override {
        RecQueue& rq = static_cast<RecQueue&>(q);
        const RecEvent* re = dynamic_cast<const RecEvent*>(&e);
        if (!re) return {false, "wait: not an event of this device"};
        Pending p;
        p.wait_on = re->data;
        rq.ops.push_back(std::move(p));
        log.push_back({What::Wait, rq.id, 0, 0, 0, re->data->id, {}});
        return {};
    }
    Outcome signal_from_host(Queue& q, std::unique_ptr<Event>& out) override {
        RecQueue& rq = static_cast<RecQueue&>(q);
        auto d = std::make_shared<EvData>();
        d->id = ++next_event_;
        d->queue = rq.id;
        d->host = true;
        Pending p;
        p.wait_on = d;
        rq.ops.push_back(std::move(p));
        log.push_back({What::Signal, rq.id, 0, 0, 0, d->id, {}});
        out = std::make_unique<RecEvent>(book_, d);
        return {};
    }

    /// Runs queue `id`'s work as far as it can go.
    /// Runs queue `id`'s work as far as it can go.
    void drain(int id, int depth = 0) {
        auto it = book_->queues.find(id);
        if (it == book_->queues.end()) return;
        RecQueue& q = *it->second;
        while (!q.ops.empty()) {
            Pending* fp = &q.ops.front();
            if (fp->wait_on && fp->wait_on->state == EvState::Pending && !fp->wait_on->host && depth < 8) {
                // draining the queue that holds the event can drain this one too (two queues waiting on each other's earlier events,
                // as a copy queue and a compute queue do): the work at the front may be gone when it returns, so look again
                const size_t before = q.ops.size();
                drain(fp->wait_on->queue, depth + 1);
                if (q.ops.empty()) return;
                if (q.ops.size() != before) continue;
                fp = &q.ops.front();
            }
            if (!check_chain(q, *fp)) return;   // blocked: the front waits for an event that has not come
            Pending p = std::move(*fp);
            q.ops.pop_front();
            run_front(q, p);
        }
    }

    /// The chain of the front's event: the queue is poisoned when the event it waits for failed; false when the event has not come.
    bool check_chain(RecQueue& q, const Pending& front) {
        if (!front.wait_on) return true;
        if (front.wait_on->state == EvState::Pending) return false;   // blocked
        if (front.wait_on->state == EvState::Failed && !q.poisoned) {
            q.poisoned = true;
            q.why = "chained to a failed event: " + front.wait_on->why;
        }
        return true;
    }

    /// Runs the queue's front: the record it settles, the data op it runs, and the buffers it holds.
    void run_front(RecQueue& q, Pending& p) {
        if (p.record) {
            p.record->state = q.poisoned ? EvState::Failed : EvState::Done;
            if (q.poisoned) p.record->why = q.why;
        } else if (p.run && !q.poisoned) {
            ++book_->data_ops_run;
            Outcome o = book_->fail_data_op == book_->data_ops_run ? Outcome{false, "injected device fault"} : p.run();
            if (!o.ok) {
                q.poisoned = true;
                q.why = o.why;
            }
        }
        for (uint64_t b : p.bufs) --book_->in_flight[b];
        for (const void* h : p.hosts) --book_->host_in_flight[h];
    }

    Book& book() { return *book_; }
    std::shared_ptr<Book> shared_book() const { return book_; }   ///< for a look at the counters after the device is gone
    std::vector<Entry> log;
    std::vector<QueuePriority> prios;

    // ---- the fake ops: arithmetic that depends only on what the protocol must deliver, so a placement that moves a pair between the card
    // and the host changes nothing but where the bytes come from. gate_up and down give y[p][d] = x[row][0] * tag + d, where tag is the
    // first byte of the pair's blob (the test writes expert + 1 there); route takes the k largest logits (the lower index wins a tie)
    // with weights 1/k; combine is the contract's order (first product rounded, then fma, the shared row last); add is dst += src.
    float* f32(const Span& s) {
        uint64_t n = 0;
        unsigned char* p = view(s.buf.id, n);
        return p == nullptr || (s.offset + s.count) * 4 > n ? nullptr : reinterpret_cast<float*>(p) + s.offset;
    }
    int32_t* i32(const Span& s) { return reinterpret_cast<int32_t*>(f32(s)); }
    static RecDevice& self(Device& d) { return static_cast<RecDevice&>(d); }
    static Outcome fake_route(Device& d, Queue& q, const MoeRouteArgs& a) {
        RecDevice& me = self(d);
        return me.op(q, kOpRoute, [&me, a]() -> Outcome {
            const float* l = me.f32(a.logits);
            int32_t* id = me.i32(a.ids);
            float* w = me.f32(a.weights);
            if (!l || !id || !w) return {false, "route: a buffer is gone"};
            for (int r = 0; r < a.rows; ++r) {
                std::vector<char> taken((size_t) a.n_expert, 0);
                for (int j = 0; j < a.k; ++j) {
                    int best = -1;
                    for (int e = 0; e < a.n_expert; ++e)
                        if (!taken[(size_t) e] && (best < 0 || l[(size_t) r * a.n_expert + e] > l[(size_t) r * a.n_expert + best])) best = e;
                    taken[(size_t) best] = 1;
                    id[r * a.k + j] = best;
                    w[r * a.k + j] = 1.0f / (float) a.k;
                }
            }
            return {};
        }, {a.logits.buf.id, a.ids.buf.id, a.weights.buf.id});
    }
    static Outcome fake_gate_up(Device& d, Queue& q, const MoeGateUpFp4Args& a) {
        RecDevice& me = self(d);
        return me.op(q, kOpGateUp, [&me, a]() -> Outcome {
            uint64_t n = 0;
            const unsigned char* b = me.view(a.blobs.buf.id, n);
            const int32_t* id = me.i32(a.ids);
            const float* xv = me.f32(a.x);
            float* hv = me.f32(a.h);
            if (!b || !id || !xv || !hv) return {false, "gate_up: a buffer is gone"};
            for (int p = 0; p < a.pairs; ++p) {
                if ((uint64_t) (id[p] + 1) * a.blob_bytes > n) return {false, "gate_up: a blob index is outside the bank"};
                const float tag = (float) b[(uint64_t) id[p] * a.blob_bytes];
                for (int j = 0; j < a.n_ff; ++j) hv[(size_t) p * a.n_ff + j] = j == 0 ? xv[(size_t) (p / a.k) * a.n_embd] * tag : 0.0f;
            }
            return {};
        }, {a.blobs.buf.id, a.ids.buf.id, a.x.buf.id, a.h.buf.id});
    }
    static Outcome fake_gate_up_banked(Device& d, Queue& q, const MoeGateUpBankedArgs& a) {
        RecDevice& me = self(d);
        const std::vector<Span> spans = a.banks.banks;
        const Span table = a.banks.table;
        const Span groups = a.banks.groups;
        const int n_groups = a.banks.n_groups;   // the grouped form: pair p reads the x row the table names, writes h row p
        std::vector<uint64_t> held = {table.buf.id, a.ids.buf.id, a.x.buf.id, a.h.buf.id};
        if (n_groups > 0) held.push_back(groups.buf.id);
        for (const Span& b : spans) held.push_back(b.buf.id);
        return me.op(q, kOpGateUp, [&me, spans, table, a, groups, n_groups]() -> Outcome {
            const int32_t* id = me.i32(a.ids);
            const int32_t* tab = me.i32(table);
            const float* xv = me.f32(a.x);
            float* hv = me.f32(a.h);
            const int32_t* gr = n_groups > 0 ? me.i32(groups) : nullptr;
            if (!id || !tab || !xv || !hv || (n_groups > 0 && !gr)) return {false, "gate_up_banked: a buffer is gone"};
            for (int p = 0; p < a.pairs; ++p) {
                const int bank = tab[2 * id[p]];
                const uint64_t at = (uint64_t) tab[2 * id[p] + 1];
                uint64_t n = 0;
                const unsigned char* b = bank >= 0 && (size_t) bank < spans.size() ? me.view(spans[(size_t) bank].buf.id, n) : nullptr;
                if (!b || at >= n) return {false, "gate_up_banked: an expert's blob is outside its bank"};
                const float tag = (float) b[at];
                const size_t xrow = n_groups > 0 ? (size_t) gr[2 * n_groups + 2 * p] : (size_t) (p / a.k);
                for (int j = 0; j < a.n_ff; ++j) hv[(size_t) p * a.n_ff + j] = j == 0 ? xv[xrow * a.n_embd] * tag : 0.0f;
            }
            return {};
        }, held);
    }
    static Outcome fake_down_banked(Device& d, Queue& q, const MoeDownBankedArgs& a) {
        if (a.banks.n_groups == 0)
            return fake_down(d, q, MoeDownFp4Args{.fmt = a.fmt, .blobs = Span{}, .blob_bytes = 0, .ids = a.ids, .h = a.h, .y = a.y, .pairs = a.pairs,
                                                  .n_embd = a.n_embd, .n_ff = a.n_ff});
        // the grouped form: pair p reads h row p and writes the y row the table names
        RecDevice& me = self(d);
        const Span groups = a.banks.groups;
        const int n_groups = a.banks.n_groups;
        return me.op(q, kOpDown, [&me, a, groups, n_groups]() -> Outcome {
            const float* hv = me.f32(a.h);
            float* yv = me.f32(a.y);
            const int32_t* gr = me.i32(groups);
            if (!hv || !yv || !gr) return {false, "down: a buffer is gone"};
            for (int p = 0; p < a.pairs; ++p)
                for (int c = 0; c < a.n_embd; ++c) yv[(size_t) gr[2 * n_groups + 2 * p + 1] * a.n_embd + c] = hv[(size_t) p * a.n_ff] + (float) c;
            return {};
        }, {a.h.buf.id, a.y.buf.id, groups.buf.id});
    }
    static Outcome fake_down(Device& d, Queue& q, const MoeDownFp4Args& a) {
        RecDevice& me = self(d);
        return me.op(q, kOpDown, [&me, a]() -> Outcome {
            const float* hv = me.f32(a.h);
            float* yv = me.f32(a.y);
            if (!hv || !yv) return {false, "down: a buffer is gone"};
            for (int p = 0; p < a.pairs; ++p)
                for (int c = 0; c < a.n_embd; ++c) yv[(size_t) p * a.n_embd + c] = hv[(size_t) p * a.n_ff] + (float) c;
            return {};
        }, {a.h.buf.id, a.y.buf.id});
    }
    static Outcome fake_combine(Device& d, Queue& q, const MoeCombineArgs& a) {
        RecDevice& me = self(d);
        return me.op(q, kOpCombine, [&me, a]() -> Outcome {
            const float* pv = me.f32(a.parts);
            const float* wv = me.f32(a.weights);
            const float* sv = a.shared.count ? me.f32(a.shared) : nullptr;
            float* ov = me.f32(a.out);
            if (!pv || !wv || !ov) return {false, "combine: a buffer is gone"};
            for (int r = 0; r < a.rows; ++r)
                for (int c = 0; c < a.n_embd; ++c) {
                    float acc = wv[r * a.k] * pv[((size_t) r * a.k) * a.n_embd + c];
                    for (int j = 1; j < a.k; ++j) acc = std::fmaf(wv[r * a.k + j], pv[((size_t) r * a.k + j) * a.n_embd + c], acc);
                    ov[(size_t) r * a.n_embd + c] = sv ? acc + sv[(size_t) r * a.n_embd + c] : acc;
                }
            return {};
        }, {a.parts.buf.id, a.weights.buf.id, a.shared.buf.id, a.out.buf.id});
    }
    // the rounding of the hidden rows: the values the fake experts exchange are whole numbers, which Q8_0 keeps, so it copies them
    static Outcome fake_quantize(Device& d, Queue& q, Span x, Span, Span rounded, int rows, int n) {
        RecDevice& me = self(d);
        return me.op(q, kOpQuantize, [&me, x, rounded, rows, n]() -> Outcome {
            const float* a = me.f32(x);
            float* b = me.f32(rounded);
            if (!a || !b) return {false, "quantize: a buffer is gone"};
            std::memcpy(b, a, (size_t) rows * n * 4);
            return {};
        }, {x.buf.id, rounded.buf.id});
    }
    static Outcome fake_add(Device& d, Queue& q, Span dst, Span src) {
        RecDevice& me = self(d);
        return me.op(q, kOpAdd, [&me, dst, src]() -> Outcome {
            float* a = me.f32(dst);
            const float* b = me.f32(src);
            if (!a || !b) return {false, "add: a buffer is gone"};
            for (uint64_t i = 0; i < dst.count; ++i) a[i] += b[i];
            return {};
        }, {dst.buf.id, src.buf.id});
    }

    /// A host buffer as a device operand: the same memory under a buffer id, freed with free_host.
    Outcome host_as_buffer(const HostBuffer& h, Buffer& out) override {
        auto it = host_ids_.find(h.ptr);
        if (it == host_ids_.end()) return {false, "not a host buffer of this device"};
        out.id = it->second;
        out.bytes = h.bytes;
        out.host = h.ptr;
        return {};
    }

    /// An op of the fake table: queued like a copy, logged as What::Op with its code, and run on the host when the queue gets to it.
    Outcome op(Queue& q, int code, std::function<Outcome()> run, std::vector<uint64_t> bufs) {
        Pending p;
        p.run = std::move(run);
        p.bufs = std::move(bufs);
        RecQueue& rq = static_cast<RecQueue&>(q);
        for (uint64_t b : p.bufs) ++book_->in_flight[b];
        const std::vector<uint64_t> touched = p.bufs;
        rq.ops.push_back(std::move(p));
        log.push_back({What::Op, rq.id, 0, 0, 0, code, touched});
        return {};
    }
    /// The bytes of a buffer (device or host view) as floats or ints; null when it is gone.
    unsigned char* view(uint64_t id, uint64_t& size) {
        auto m = mem_.find(id);
        if (m != mem_.end()) {
            size = m->second.size();
            return m->second.data();
        }
        auto a = alias_.find(id);
        if (a != alias_.end()) {
            size = a->second.second;
            return a->second.first;
        }
        return nullptr;
    }

private:
    // a copy between a device buffer `id` (at `off`) and the host memory `host`: both are held in flight until the copy ran
    Outcome issue_host_copy(Queue& q, What what, uint64_t id, uint64_t off, uint64_t bytes, const void* host, std::function<Outcome()> run) {
        Pending p;
        p.run = std::move(run);
        p.bufs = {id};
        p.hosts = {host};
        return issue(q, what, std::move(p), id, off, bytes);
    }
    Outcome issue(Queue& q, What what, Pending p, uint64_t buf, uint64_t off, uint64_t bytes) {
        RecQueue& rq = static_cast<RecQueue&>(q);
        for (uint64_t b : p.bufs) ++book_->in_flight[b];
        for (const void* h : p.hosts) ++book_->host_in_flight[h];
        const std::vector<uint64_t> touched = p.bufs;
        rq.ops.push_back(std::move(p));
        log.push_back({what, rq.id, buf, off, bytes, -1, touched});
        return {};
    }
    Outcome into(uint64_t id, uint64_t off, const void* from, uint64_t bytes) {
        uint64_t n = 0;
        unsigned char* p = view(id, n);
        if (p == nullptr) return {false, "buffer freed under queued work"};
        if (off > n || bytes > n - off) return {false, "copy past the end of the buffer"};
        std::memcpy(p + off, from, bytes);
        return {};
    }
    Outcome outof(uint64_t id, uint64_t off, void* to, uint64_t bytes) {
        uint64_t n = 0;
        unsigned char* p = view(id, n);
        if (p == nullptr) return {false, "buffer freed under queued work"};
        if (off > n || bytes > n - off) return {false, "copy past the end of the buffer"};
        std::memcpy(to, p + off, bytes);
        return {};
    }

    std::shared_ptr<Book> book_;
    DeviceDesc desc_;
    OpTable table_;
    std::vector<std::unique_ptr<RecQueue>> queues_;
    std::map<uint64_t, std::vector<unsigned char>> mem_;
    std::map<uint64_t, std::pair<unsigned char*, uint64_t>> alias_;   // a device buffer that is a host buffer's memory
    std::map<const void*, uint64_t> host_ids_;
    std::vector<std::unique_ptr<std::vector<unsigned char>>> hosts_;
    uint64_t next_ = 0;
    int next_queue_ = 0, next_event_ = 0;
};

inline Outcome RecEvent::fire() {
    if (!data->host) return {false, "not an event the host completes"};
    if (data->state == EvState::Pending) data->state = EvState::Done;
    return {};
}

inline Outcome RecEvent::settle(bool bounded, uint64_t ns) {
    if (bounded && event_takes_ns > ns) return {false, "wait_for: event " + std::to_string(data->id) + " not complete within " + std::to_string(ns) + " ns"};
    if (data->state == EvState::Pending && book->dev) book->dev->drain(data->queue);
    if (data->state == EvState::Pending) {
        if (bounded) return {false, "wait_for: event " + std::to_string(data->id) + " not complete within " + std::to_string(ns) + " ns"};
        return {false, "wait: event " + std::to_string(data->id) + " would never complete (queue " + std::to_string(data->queue) +
                           " is blocked behind an event nobody completed)"};
    }
    if (data->state == EvState::Failed) return {false, "event " + std::to_string(data->id) + " failed: " + data->why};
    return {};
}

}  // namespace fake
