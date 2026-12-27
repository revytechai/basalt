// src/core/remote_peer.cpp - RemotePeer and the worker loop (basalt/core/remote_peer.hpp).
#include "basalt/core/remote_peer.hpp"

#include <algorithm>
#include <cstring>
#include <exception>

namespace basalt::core {

namespace {
struct LaunchHead {
    int64_t layer, n_tok, k, n_embd;
};
// Bounds a launch must stay within before any size is multiplied: a decode window or a prompt chunk's rows, top-k.
constexpr int64_t kMaxRows = 1 << 16, kMaxK = 64;

template <class T> void append(std::vector<uint8_t>& b, const T* p, size_t n) {
    const auto* c = reinterpret_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n * sizeof(T));
}

// The worker's reason as one line for the log: printable ASCII, the rest as '?', at most kMaxReason characters of it.
constexpr size_t kMaxReason = 500;
std::string plain_text(const std::vector<uint8_t>& payload) {
    std::string s(payload.begin(), payload.begin() + (std::ptrdiff_t) std::min(payload.size(), kMaxReason));
    for (char& c : s) c = c >= 0x20 && c < 0x7f ? c : '?';
    return payload.size() > kMaxReason ? s + "..." : s;
}
}  // namespace

bool RemotePeer::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                        std::string& err, float* out) {
    if (broken_) { err = "remote peer: the link failed on an earlier window"; return false; }
    if (launched_) { err = "remote peer: launch while a share is running"; return false; }
    if (n_tok <= 0 || n_tok > kMaxRows || k <= 0 || k > kMaxK || n_tok * k > kMaxEntries) { err = "remote peer: window outside the link's bounds"; return false; }
    const size_t entries = (size_t) (n_tok * k);
    LaunchHead h{layer, n_tok, k, n_embd_};
    std::vector<uint8_t> msg;
    msg.reserve(sizeof h + (size_t) (n_tok * n_embd_) * sizeof(float) + entries * 2 * sizeof(int32_t));
    append(msg, &h, 1);
    append(msg, x, (size_t) (n_tok * n_embd_));
    append(msg, ids, entries);
    append(msg, kind, entries);
    remote_entries_.clear();
    for (size_t e = 0; e < entries; ++e)
        if (kind[e] == kExpertKindPeer) remote_entries_.push_back((int64_t) e);
    try {
        ch_.send(kLaunch, msg.data(), msg.size());
    } catch (const link::LinkError& e) {
        broken_ = true;   // part of the frame may be on the link: nothing more can be sent in step
        err = std::string("remote peer: ") + e.what();
        return false;
    }
    direct_ = out;
    launched_ = true;
    return true;
}

bool RemotePeer::finish(float* out, std::string& err) {
    if (!launched_) { err = "remote peer: finish without a launch"; return false; }
    launched_ = false;
    broken_ = true;   // until this window's rows are in: a failure leaves a late reply on the link
    link::Frame f;
    try {
        f = ch_.recv();
    } catch (const link::LinkError& e) {
        err = std::string("remote peer: ") + e.what();
        return false;
    }
    if (f.kind == kError) {   // a whole reply: the link stays in step
        broken_ = false;
        err = "remote peer: the worker refused: " + plain_text(f.payload);
        return false;
    }
    const size_t row = (size_t) n_embd_ * sizeof(float);
    if (f.kind != kRows || f.payload.size() != remote_entries_.size() * row) {
        err = "remote peer: the worker's answer is not this launch's rows";
        return false;
    }
    float* dst = direct_ ? direct_ : out;
    for (size_t i = 0; i < remote_entries_.size(); ++i)
        std::memcpy(dst + remote_entries_[i] * n_embd_, f.payload.data() + i * row, row);
    broken_ = false;
    return true;
}

void RemotePeer::close() {
    try {
        ch_.send(kClose, nullptr, 0);
    } catch (const link::LinkError&) {
    }
    ch_.close();
}

namespace {
// The launch frame's header, checked within bounds before any size from the wire is multiplied. Empty why: usable.
// The entries are bounded by what the local peer takes, since the answer's rows are made for all of them.
std::string check_launch(const link::Frame& f, const ExpertPeer& local, int64_t n_embd, LaunchHead& h) {
    if (f.kind != RemotePeer::kLaunch || f.payload.size() < sizeof h) return "not a launch frame";
    std::memcpy(&h, f.payload.data(), sizeof h);
    if (h.layer < 0 || h.n_embd != n_embd || h.n_tok <= 0 || h.n_tok > kMaxRows || h.k <= 0 || h.k > kMaxK ||
        h.n_tok * h.k > std::min(RemotePeer::kMaxEntries, local.max_entries()))
        return "launch frame outside the link's bounds";
    const size_t entries = (size_t) (h.n_tok * h.k);
    if (f.payload.size() != sizeof h + (size_t) (h.n_tok * n_embd) * sizeof(float) + entries * 2 * sizeof(int32_t))
        return "launch frame of the wrong size";
    return {};
}

// The entries of a launch, before the local peer indexes anything with them: every kind is a known one and every entry given to the peer names an
// expert the local peer holds (has() is false for a pair outside the model). The other entries are the main side's own, and an id there may be -1:
// they are cleared, so nothing here reads them. `mine` counts the peer's entries.
std::string check_entries(const ExpertPeer& local, int64_t layer, std::vector<int32_t>& ids, std::vector<int32_t>& kind, size_t& mine) {
    mine = 0;
    for (size_t e = 0; e < ids.size(); ++e) {
        if (kind[e] < kExpertKindLowest || kind[e] > kExpertKindHighest) return "launch with an entry of unknown kind " + std::to_string(kind[e]);
        if (kind[e] != kExpertKindPeer) {
            ids[e] = kind[e] = 0;
            continue;
        }
        if (!local.has(layer, ids[e])) return "launch for layer " + std::to_string(layer) + " expert " + std::to_string(ids[e]) + ", which is not held here";
        ++mine;
    }
    return {};
}

// Runs one checked launch on the local peer; the answer is the rows of the peer's entries, in entry order.
std::string run_launch(ExpertPeer& local, const link::Frame& f, const LaunchHead& h, int64_t n_embd, std::vector<float>& rows,
                       std::vector<uint8_t>& answer) {
    const size_t entries = (size_t) (h.n_tok * h.k);
    std::vector<float> x((size_t) (h.n_tok * n_embd));
    std::vector<int32_t> ids(entries), kind(entries);
    const uint8_t* p = f.payload.data() + sizeof h;
    std::memcpy(x.data(), p, x.size() * sizeof(float));
    p += x.size() * sizeof(float);
    std::memcpy(ids.data(), p, entries * sizeof(int32_t));
    std::memcpy(kind.data(), p + entries * sizeof(int32_t), entries * sizeof(int32_t));
    size_t mine = 0;
    std::string why = check_entries(local, h.layer, ids, kind, mine);
    if (!why.empty() || mine == 0) return why;   // nothing for this worker: an answer with no rows
    rows.assign(entries * (size_t) n_embd, 0.0f);
    if (!local.launch(h.layer, x.data(), ids.data(), h.n_tok, h.k, kind.data(), why) || !local.finish(rows.data(), why))
        return why.empty() ? "the local peer failed" : why;
    for (size_t e = 0; e < entries; ++e)
        if (kind[e] == kExpertKindPeer) append(answer, rows.data() + e * (size_t) n_embd, (size_t) n_embd);
    return {};
}
}  // namespace

bool serve_expert_peer(link::Channel& ch, ExpertPeer& local, int64_t n_embd, std::string& err, bool* launched) {
    std::vector<float> rows;
    if (launched != nullptr) *launched = false;
    try {
        for (;;) {
            link::Frame f = ch.recv();
            if (f.kind == RemotePeer::kClose) return true;
            if (launched != nullptr && f.kind == RemotePeer::kLaunch) *launched = true;
            LaunchHead h{};
            std::vector<uint8_t> answer;
            std::string why = check_launch(f, local, n_embd, h);
            if (why.empty()) {
                try {   // a throwing local peer (allocation, driver) answers with its reason; the worker keeps serving
                    why = run_launch(local, f, h, n_embd, rows, answer);
                } catch (const std::exception& e) {
                    why = std::string("the local peer threw: ") + e.what();
                    answer.clear();
                } catch (...) {
                    why = "the local peer threw a non-standard exception";
                    answer.clear();
                }
            }
            if (why.empty()) ch.send(RemotePeer::kRows, answer.data(), answer.size());
            else ch.send(RemotePeer::kError, why.data(), why.size());
        }
    } catch (const link::LinkError& e) {
        err = std::string("worker: ") + e.what();
        return false;
    }
}

}  // namespace basalt::core
