// src/core/expert_link.cpp - the remote expert peer's link (basalt/core/expert_link.hpp): header codec, the in-process
// fake stream, the TCP stream over platform/socket.hpp, and the Channel's framing, sequences and credits.
#include "basalt/core/expert_link.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/socket.hpp"

#include <algorithm>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <new>

namespace basalt::core::link {

namespace {
constexpr size_t kFirstPiece = 1u << 20;   // the most of a payload that is made room for before any of it has come: most decode windows fit

void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (v >> (8 * i)); }
void put64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint8_t) (v >> (8 * i)); }
uint32_t get32(const uint8_t* p) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << (8 * i); return v; }
uint64_t get64(const uint8_t* p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i); return v; }

LinkError gone(const char* when) { return LinkError(Fail::peer_gone, std::string("expert link: the other node is gone ") + when); }
LinkError timed_out(const char* what, int ms) {
    return LinkError(Fail::timeout, std::string("expert link: ") + what + " timed out after " + std::to_string(ms) + " ms");
}

// One direction of the fake: a bounded byte queue.
struct Pipe {
    std::mutex m;
    std::condition_variable cv;
    std::deque<uint8_t> bytes;
    size_t capacity = 0;
    bool writer_closed = false;
    bool reader_closed = false;
};

class FakeStream final : public ByteStream {
public:
    FakeStream(std::shared_ptr<Pipe> in, std::shared_ptr<Pipe> out) : in_(std::move(in)), out_(std::move(out)) {}
    ~FakeStream() override { close(); }
    void write_all(const void* data, size_t n, int timeout_ms) override {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        std::unique_lock<std::mutex> lk(out_->m);
        while (n) {
            if (out_->reader_closed || out_->writer_closed) throw gone("(write)");
            if (!out_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
                    return out_->reader_closed || out_->bytes.size() < out_->capacity; }))
                throw timed_out("write", timeout_ms);
            if (out_->reader_closed) throw gone("(write)");
            size_t k = std::min(n, out_->capacity - out_->bytes.size());
            out_->bytes.insert(out_->bytes.end(), p, p + k);
            p += k;
            n -= k;
            out_->cv.notify_all();
        }
    }
    size_t read_some(void* data, size_t n, int timeout_ms) override {
        std::unique_lock<std::mutex> lk(in_->m);
        if (in_->reader_closed) return 0;
        if (!in_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
                return !in_->bytes.empty() || in_->writer_closed || in_->reader_closed; }))
            throw timed_out("read", timeout_ms);
        size_t k = std::min(n, in_->bytes.size());
        std::copy_n(in_->bytes.begin(), k, static_cast<uint8_t*>(data));
        in_->bytes.erase(in_->bytes.begin(), in_->bytes.begin() + (std::ptrdiff_t) k);
        in_->cv.notify_all();
        return k;
    }
    void close() override {
        for (auto& [pipe, writer] : {std::pair{out_, true}, std::pair{in_, false}}) {
            std::lock_guard<std::mutex> lk(pipe->m);
            (writer ? pipe->writer_closed : pipe->reader_closed) = true;
            pipe->cv.notify_all();
        }
    }

private:
    std::shared_ptr<Pipe> in_, out_;
};

class TcpStream final : public ByteStream {
public:
    explicit TcpStream(platform::TcpSocket s) : s_(std::move(s)) {}
    void write_all(const void* data, size_t n, int timeout_ms) override {
        switch (s_.write_all(data, n, timeout_ms)) {
            case platform::SocketIo::ok: return;
            case platform::SocketIo::timeout: throw timed_out("write", timeout_ms);
            default: throw gone("(write)");
        }
    }
    size_t read_some(void* data, size_t n, int timeout_ms) override {
        size_t got = 0;
        switch (s_.read_some(data, n, timeout_ms, got)) {
            case platform::SocketIo::ok: return got;
            case platform::SocketIo::timeout: throw timed_out("read", timeout_ms);
            default: return 0;
        }
    }
    void close() override { s_.close(); }
    void watch(bool on) override { s_.watch(on); }

private:
    platform::TcpSocket s_;
};
}  // namespace

void encode_header(const Header& h, uint8_t out[kHeaderBytes]) {
    put32(out, h.magic);
    put32(out + 4, h.kind);
    put64(out + 8, h.seq);
    put64(out + 16, h.len);
}

bool decode_header(const uint8_t in[kHeaderBytes], Header& h, std::string& why) {
    h.magic = get32(in);
    h.kind = get32(in + 4);
    h.seq = get64(in + 8);
    h.len = get64(in + 16);
    if (h.magic != kMagic) { why = "frame does not start with the link's magic"; return false; }
    if (h.len > kMaxPayload) { why = "frame of " + std::to_string(h.len) + " bytes is over the link's limit"; return false; }
    return true;
}

std::pair<std::unique_ptr<ByteStream>, std::unique_ptr<ByteStream>> fake_pair(size_t capacity) {
    auto ab = std::make_shared<Pipe>(), ba = std::make_shared<Pipe>();
    ab->capacity = ba->capacity = std::max<size_t>(capacity, 1);
    return {std::make_unique<FakeStream>(ba, ab), std::make_unique<FakeStream>(ab, ba)};
}

std::unique_ptr<ByteStream> tcp_connect(const std::string& host, uint16_t port, int timeout_ms) {
    std::string err;
    platform::TcpSocket s = platform::TcpSocket::connect(host, port, timeout_ms, err);
    if (!s.valid()) throw LinkError(Fail::peer_gone, "expert link: cannot reach " + host + ":" + std::to_string(port) + ": " + err);
    return std::make_unique<TcpStream>(std::move(s));
}

struct TcpListener::Impl {
    platform::TcpListenSocket l;
};

TcpListener::TcpListener(const std::string& host, uint16_t port, bool allow_network) : impl_(std::make_unique<Impl>()) {
    std::string err;
    if (impl_->l.open(host, port, allow_network ? platform::ListenOn::any : platform::ListenOn::loopback, err)) return;
    if (impl_->l.not_loopback()) throw NotLoopback(err);
    throw std::runtime_error("expert link: " + err);
}
TcpListener::~TcpListener() = default;
uint16_t TcpListener::port() const { return impl_->l.port(); }
int TcpListener::queue() const { return impl_->l.queue(); }
const std::string& TcpListener::address() const { return impl_->l.address(); }

std::unique_ptr<ByteStream> TcpListener::accept(int timeout_ms) {
    platform::TcpSocket s;
    std::string err;
    switch (impl_->l.accept(timeout_ms, s, err)) {
        case platform::SocketIo::ok: return std::make_unique<TcpStream>(std::move(s));
        case platform::SocketIo::timeout: throw timed_out("waiting for the other node", timeout_ms);
        default: throw std::runtime_error("expert link: accept failed: " + err);
    }
}

namespace {
using Clock = std::chrono::steady_clock;
std::vector<uint8_t> whole_frame(uint32_t kind, uint64_t seq, const void* data, size_t n) {
    std::vector<uint8_t> f(kHeaderBytes + n);
    encode_header({kMagic, kind, seq, n}, f.data());
    if (n) std::memcpy(f.data() + kHeaderBytes, data, n);
    return f;
}

// The connections that were offered the greeting, the oldest first, until one of them starts. One thread waits for all of them.
class Callers {
public:
    Callers(platform::TcpListenSocket& l, const Greeting& g, int take_ms, Clock::time_point until, const std::function<void(const std::string&)>& given_up)
        : l_(l), g_(g), hello_(whole_frame(g.kind, 0, g.payload.data(), g.payload.size())), take_ms_(take_ms), until_(until), given_up_(given_up) {}

    struct Caller {
        platform::TcpSocket s;
        Clock::time_point until;
        size_t sent = 0, got = 0;               // of the greeting; of the header or the body that is being read
        uint8_t head[kHeaderBytes] = {};
        bool taken = false;                     // its credit is here
        uint64_t received = 0;                  // the frames before the start frame
        Frame body;
    };

    // The first that starts, its start frame's header read; an invalid socket when none has by `until`. The others are closed.
    Caller first() {
        for (;;) {
            const auto now = Clock::now();
            if (now >= until_) return {};
            for (size_t i = all_.size(); i-- > 0;)
                if (now >= all_[i].until) drop(i, "it did not take the first frame in time");
            wait(now);
            Caller winner = choose();
            if (winner.s.valid()) return winner;
            if (ready_[0].ready) admit();
        }
    }

private:
    // Collects what every waiting caller has sent, then picks: the main process is the first connection that sends a launch,
    // so of two that send it in one look the older one is served. The others are closed, each with the reason it is given up.
    // Every caller is read, not only the ones the wait marked ready, and the ones that have not started are read once more
    // after a newer one has started: the wait's picture of the connections is a moment old, and a frame that arrived while
    // the others were read is still a frame that arrived.
    Caller choose() {
        std::vector<size_t> started;
        std::vector<std::string> why(all_.size());
        constexpr int kPasses = 2;   // the second pass is for the frames that arrived while the first one was reading
        for (int pass = 0; pass < kPasses; ++pass) {
            for (size_t i = 0; i < all_.size(); ++i) {
                if (!why[i].empty() || std::find(started.begin(), started.end(), i) != started.end()) continue;   // given up, or started already
                if (starts(all_[i], why[i])) started.push_back(i);
            }
            if (started.empty()) break;
        }
        if (started.empty()) {
            for (size_t i = all_.size(); i-- > 0;)   // from the back: one that is dropped moves none that is still to come
                if (!why[i].empty()) drop(i, why[i]);
            return {};
        }
        const size_t win = *std::min_element(started.begin(), started.end());   // the oldest one that starts
        std::vector<std::string> reasons;    // why each of the others is closed, in their order
        for (size_t i = 0; i < why.size(); ++i)
            if (i != win) reasons.push_back(why[i].empty() ? "another one started before it" : why[i]);
        Caller c = std::move(all_[win]);
        all_.erase(all_.begin() + (std::ptrdiff_t) win);
        while (!all_.empty()) {
            drop(0, reasons.front());
            reasons.erase(reasons.begin());
        }
        return c;
    }

    void wait(Clock::time_point now) {
        auto next = until_;
        ready_ = {{l_.fd()}};
        for (const Caller& c : all_) {
            next = std::min(next, c.until);
            ready_.push_back({c.s.fd(), c.sent < hello_.size()});
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(next - now).count() + 1;
        platform::wait_any(ready_, (int) std::min<int64_t>(ms, INT_MAX));
    }

    // Closes one. It is told why if it has read the greeting, as far as that goes without waiting.
    void drop(size_t i, const std::string& why) {
        size_t n = 0;
        if (Caller& c = all_[i]; c.taken) {
            const auto f = whole_frame(g_.refusal, 1, why.data(), why.size());
            (void) c.s.write_some(f.data(), f.size(), 0, n);
        }
        all_.erase(all_.begin() + (std::ptrdiff_t) i);
        if (given_up_) given_up_("a connection is closed: " + why);
    }

    void admit() {
        platform::TcpSocket s;
        std::string err;
        const platform::SocketIo io = l_.accept(0, s, err);
        if (io == platform::SocketIo::timeout) return;   // it was reset meanwhile
        if (io != platform::SocketIo::ok) throw std::runtime_error("expert link: accept failed: " + err);
        if (all_.size() >= kGreetedCallers) {
            const auto one = std::find_if(all_.begin(), all_.end(), [](const Caller& c) { return !c.taken; });
            drop(one == all_.end() ? 0 : (size_t) (one - all_.begin()), "too many newer ones came");
        }
        Caller c;
        c.s = std::move(s);
        c.until = std::min(until_, Clock::now() + std::chrono::milliseconds(take_ms_));
        all_.push_back(std::move(c));
    }

    // Reads up to n bytes into p without waiting; true when they are all there. `why`: the connection ended.
    static bool filled(Caller& c, uint8_t* p, size_t n, std::string& why) {
        size_t k = 0;
        platform::SocketIo io = platform::SocketIo::ok;
        while (c.got < n && (io = c.s.read_some(p + c.got, n - c.got, 0, k)) == platform::SocketIo::ok) c.got += k;
        if (c.got < n && io != platform::SocketIo::timeout) why = c.taken ? "it ended before it started" : "it ended before it took the first frame";
        return c.got == n;
    }

    // Writes and reads what goes without waiting. True when the start frame's header is there. `why`: the connection is to be closed.
    bool starts(Caller& c, std::string& why) {
        size_t n = 0;
        while (c.sent < hello_.size() && c.s.write_some(hello_.data() + c.sent, hello_.size() - c.sent, 0, n) == platform::SocketIo::ok) c.sent += n;
        while (why.empty()) {
            const bool in_body = c.body.kind != 0;
            if (!(in_body ? filled(c, c.body.payload.data(), c.body.payload.size(), why) : filled(c, c.head, kHeaderBytes, why))) return false;
            c.got = 0;
            if (in_body) finish_early(c, why);
            else if (begin(c, why)) return true;
        }
        return false;
    }

    // A header is there: the credit for the greeting, the start frame (true), or one that has to come before it.
    bool begin(Caller& c, std::string& why) {
        Header h;
        if (!decode_header(c.head, h, why)) return false;
        if (!c.taken) {
            c.taken = h.kind == kCreditKind && h.len == 0 && h.seq == 1 && c.sent == hello_.size();
            if (!c.taken) why = "it sent something before it took the first frame";
            c.until = until_;
        } else if (h.kind == g_.close && h.seq == c.received) why = "it closed before it started";
        else if (h.seq == c.received && h.kind == g_.start && (!g_.early || c.received == 1)) return true;
        else if (h.seq != c.received || h.kind == kCreditKind || !g_.early || c.received != 0 || h.len > kEarlyBytes) why = "it sent a frame that may not come before it starts";
        else {
            c.body.kind = h.kind;
            c.body.payload.resize(h.len);
        }
        return false;
    }

    void finish_early(Caller& c, std::string& why) {
        why = g_.early(c.body);
        c.body = {};
        ++c.received;
        size_t n = 0;
        const auto credit = whole_frame(kCreditKind, 1, nullptr, 0);
        if (why.empty() && (c.s.write_some(credit.data(), credit.size(), 0, n) != platform::SocketIo::ok || n != credit.size())) why = "it does not read";
    }

    platform::TcpListenSocket& l_;
    const Greeting& g_;
    const std::vector<uint8_t> hello_;
    const int take_ms_;
    const Clock::time_point until_;
    const std::function<void(const std::string&)>& given_up_;
    std::deque<Caller> all_;
    std::vector<platform::SocketWait> ready_;
};
}  // namespace

std::unique_ptr<Channel> TcpListener::accept_starter(const Greeting& greeting, uint32_t window, int timeout_ms, int take_ms, Clock::time_point until,
                                                     const std::function<void(const std::string&)>& given_up) {
    Callers::Caller c = Callers(impl_->l, greeting, take_ms, until, given_up).first();
    if (!c.s.valid()) return nullptr;
    auto ch = std::make_unique<Channel>(std::make_unique<TcpStream>(std::move(c.s)), window, timeout_ms);
    ch->resume(1, c.received, c.head);
    return ch;
}

Channel::Channel(std::unique_ptr<ByteStream> stream, uint32_t window, int timeout_ms, int frame_ms)
    : stream_(std::move(stream)), window_(window), credits_(window), timeout_ms_(timeout_ms), frame_ms_(frame_ms) {
    if (!stream_ || window == 0 || timeout_ms <= 0 || frame_ms <= 0) throw std::invalid_argument("expert link: a channel needs a stream, a window and a timeout");
}

uint64_t Channel::send(uint32_t kind, const void* data, size_t n) {
    if (kind == kCreditKind) throw std::invalid_argument("expert link: kind 0 is the link's credit frame");
    if (n > kMaxPayload) throw std::invalid_argument("expert link: payload over the link's limit");
    usable();
    while (credits_ == 0) take_one();
    Header h;
    h.kind = kind;
    h.seq = send_seq_;
    h.len = n;
    write_frame(h, data, n);
    --credits_;
    return send_seq_++;
}

void Channel::resume(uint64_t sent, uint64_t received, const uint8_t header[kHeaderBytes]) {
    send_seq_ = sent;
    recv_seq_ = received;
    header_.assign(header, header + kHeaderBytes);
}

void Channel::usable() const {
    if (broken_) throw LinkError(Fail::protocol, "expert link: channel unusable after a partial frame");
}

// A timeout or error (other than the stream closing) once the first byte may have left breaks the channel: the other
// side would read the rest out of step.
void Channel::write_frame(const Header& h, const void* data, size_t n) {
    try {
        // header and a small payload leave in one write, so a decode window is one segment on TCP
        if (n <= 64 * 1024) {
            std::vector<uint8_t> buf(kHeaderBytes + n);
            encode_header(h, buf.data());
            if (n) std::memcpy(buf.data() + kHeaderBytes, data, n);
            stream_->write_all(buf.data(), buf.size(), timeout_ms_);
        } else {
            uint8_t b[kHeaderBytes];
            encode_header(h, b);
            stream_->write_all(b, kHeaderBytes, timeout_ms_);
            stream_->write_all(data, n, timeout_ms_);
        }
    } catch (const LinkError& e) {
        broken_ |= e.kind != Fail::peer_gone;   // a closed stream keeps reporting itself; a cut one would misframe
        throw;
    }
}

Frame Channel::recv() {
    usable();
    while (pending_.empty()) take_one();
    Frame f = std::move(pending_.front());
    pending_.pop_front();
    Header credit;
    credit.kind = kCreditKind;
    credit.seq = 1;
    // the frame is the caller's now: a credit the other side can no longer take does not lose it. A closed stream
    // shows on the next call; a cut credit (timeout) has broken the channel through write_frame.
    try {
        write_frame(credit, nullptr, 0);
    } catch (const LinkError&) {
    }
    return f;
}

void Channel::read_exact(uint8_t* p, size_t n, bool in_frame) {
    size_t done = 0;
    while (done < n) {
        size_t k = 0;
        try {
            k = stream_->read_some(p + done, n - done, in_frame || done > 0 ? std::min(timeout_ms_, frame_ms_) : timeout_ms_);
        } catch (const LinkError& e) {
            broken_ |= e.kind != Fail::peer_gone && (in_frame || done > 0);   // part of a frame is consumed: the next read would start mid-frame
            throw;
        }
        if (k == 0) throw gone(done ? "(part way through a frame)" : "(read)");
        done += k;
    }
}

void Channel::take_one() {
    uint8_t b[kHeaderBytes];
    if (header_.empty()) read_exact(b, kHeaderBytes, false);
    else std::copy(header_.begin(), header_.end(), b);
    header_.clear();
    Header h;
    std::string why;
    if (!decode_header(b, h, why)) {
        broken_ = true;
        throw LinkError(Fail::protocol, "expert link: " + why);
    }
    if (h.kind == kCreditKind) {
        if (h.len != 0 || h.seq == 0 || h.seq > window_ - credits_) {
            broken_ = true;   // not a credit frame, or more credits than were spent: what follows cannot be trusted to be in step
            throw LinkError(Fail::protocol, "expert link: bad credit frame");
        }
        credits_ += (uint32_t) h.seq;
        return;
    }
    if (h.seq != recv_seq_) {
        broken_ = true;   // its payload is still unread on the stream
        throw LinkError(Fail::protocol, "expert link: frame " + std::to_string(h.seq) + " arrived where " + std::to_string(recv_seq_) + " is due");
    }
    if (pending_.size() >= window_) {
        broken_ = true;   // sent without a credit: its payload is not read, and nothing more is queued
        throw LinkError(Fail::protocol, "expert link: a frame beyond the window of " + std::to_string(window_) + " unread frames");
    }
    ++recv_seq_;
    Frame f;
    f.kind = h.kind;
    f.seq = h.seq;
    // the length is only announced: the payload grows with the bytes that came, by at most as many again
    try {
        while (f.payload.size() < h.len) {
            const size_t have = f.payload.size(), more = std::min<size_t>(h.len - have, std::max(have, kFirstPiece));
            f.payload.resize(have + more);
            read_exact(f.payload.data() + have, more, true);
        }
        pending_.push_back(std::move(f));
    } catch (const std::bad_alloc&) {
        broken_ = true;   // the rest of the payload is still unread on the stream
        throw LinkError(Fail::protocol, "expert link: no memory for a frame of " + std::to_string(h.len) + " bytes");
    }
}

}  // namespace basalt::core::link
