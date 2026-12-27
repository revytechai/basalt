// src/core/expert_link.cpp - the remote expert peer's link (basalt/core/expert_link.hpp): header codec, the in-process
// fake stream, the TCP stream over platform/socket.hpp, and the Channel's framing, sequences and credits.
#include "basalt/core/expert_link.hpp"

#include "basalt/platform/socket.hpp"

#include <algorithm>
#include <chrono>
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

void Channel::await_taken() {
    usable();
    while (credits_ < window_) take_one();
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
    read_exact(b, kHeaderBytes, false);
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
#if !defined(BASALT_LINK_SEED_BUG)
    if (h.seq != recv_seq_) {
        broken_ = true;   // its payload is still unread on the stream
        throw LinkError(Fail::protocol, "expert link: frame " + std::to_string(h.seq) + " arrived where " + std::to_string(recv_seq_) + " is due");
    }
#endif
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
