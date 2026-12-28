// src/offload/host_experts.cpp - the host side of MoeHandoff over the CPU expert pool (see host_experts.hpp).
#include "basalt/offload/host_experts.hpp"

#include "basalt/backend/stq_types.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace basalt::offload {

namespace cpu = basalt::kernels::cpu;
using backend::Outcome;

struct HostExperts::Impl {
    ExpertStream& stream;
    HostExpertsSpec spec;
    cpu::NativeFmt fmt;
    std::map<int, cpu::NativeFmt> stq_fmts;   ///< fmt Stq: the engine's format of each PAIR1 rate in use (a job names its own)
    std::unique_ptr<cpu::ExpertPool> pool;
    std::vector<std::vector<uint8_t>> acts;   ///< [row] the row's Q8_0 blocks
    Impl(ExpertStream& s, const HostExpertsSpec& sp) : stream(s), spec(sp) {}
};

HostExperts::HostExperts(ExpertStream& stream, const HostExpertsSpec& spec) : impl_(std::make_unique<Impl>(stream, spec)) {}
HostExperts::~HostExperts() = default;

Outcome HostExperts::open() {
    Impl& m = *impl_;
    std::string err;
    if (m.spec.fmt == backend::ExpertFormat::Stq) {
        // the experts are PAIR1 blobs, each at its own rate: one format a rate in use, the activation the row's own floats (no rounding, the kernels prepare it per matrix)
        if (m.spec.n_expert < 1 || m.spec.expert_types.empty() || m.spec.expert_types.size() % (size_t) m.spec.n_expert != 0)
            return {false, "host experts: STQ experts need n_expert and a type for each expert of each layer"};
        for (const int t : m.spec.expert_types) {
            if (m.stq_fmts.count(t) != 0) continue;
            cpu::NativeFmt f;
            // a type the card's shaders do not read is refused here too, though the engine's kernels may read it: an expert can move to the card
            if (!backend::stq_type_read(t) || !cpu::native_fmt(t, t, m.spec.n_embd, m.spec.n_ff, f, err, m.spec.swiglu_limit))
                return {false, "host experts: type " + std::to_string(t) + " is not an STQ-Trellis rate the backend reads (192 to 212)" + (err.empty() ? "" : ": " + err)};
            m.stq_fmts.emplace(t, f);
        }
        m.fmt = m.stq_fmts.begin()->second;
    } else {
        const int type = m.spec.fmt == backend::ExpertFormat::Nvfp4 ? GGML_TYPE_NVFP4 : GGML_TYPE_MXFP8;
        if (!cpu::native_fmt(type, type, m.spec.n_embd, m.spec.n_ff, m.fmt, err, m.spec.swiglu_limit)) return {false, "host experts: " + err};
        if (m.fmt.gu_act != GGML_TYPE_Q8_0) return {false, "host experts: the rows are shared with the card as Q8_0 values, and this format's activation is not Q8_0"};
        m.acts.assign((size_t) m.spec.rows_max, std::vector<uint8_t>(std::max<size_t>(m.fmt.act_bytes, 64)));
    }
    const int workers = m.spec.workers > 0 ? m.spec.workers : (int) std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 8u);
    m.pool = std::make_unique<cpu::ExpertPool>(workers);
    return {};
}

HostHooks HostExperts::hooks() {
    HostHooks h;
    Impl* m = impl_.get();
    h.quantise = [m](int rows, const float* x, float* rounded) {
        const int n = m->spec.n_embd;
        if (m->spec.fmt == backend::ExpertFormat::Stq) {   // the rows as they are: the card and the host prepare them alike
            std::copy(x, x + (size_t) rows * (size_t) n, rounded);
            return;
        }
        for (int r = 0; r < rows && r < (int) m->acts.size(); ++r) {
            cpu::native_quant_act(m->fmt, x + (size_t) r * n, m->acts[(size_t) r].data());
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(m->acts[(size_t) r].data(), rounded + (size_t) r * n, n);
        }
    };
    h.compute = [m](int layer, const std::vector<HostPair>& pairs, const float* rounded, float* out) -> Outcome {
        if (!m->pool) return {false, "host experts: open first"};
        const bool stq = m->spec.fmt == backend::ExpertFormat::Stq;
        const size_t n_acts = stq ? (size_t) m->spec.rows_max : m->acts.size();
        // one job per expert and run of up to MAXT rows: the pool does the tokens routed to one expert together
        std::map<int, std::vector<const HostPair*>> by_expert;
        for (const HostPair& p : pairs) by_expert[p.expert].push_back(&p);
        std::vector<cpu::ExpertJobMulti> jobs;
        for (const auto& [expert, list] : by_expert) {
            const uint8_t* blob = m->stream.ram_ptr(layer, expert);
            if (blob == nullptr) return {false, "host experts: expert " + std::to_string(expert) + " of layer " + std::to_string(layer) + " has no blob in RAM"};
            const cpu::NativeFmt* stq_fmt = nullptr;
            if (stq) {   // this expert's rate, from the layer's line of types
                const size_t at = (size_t) layer * (size_t) m->spec.n_expert + (size_t) expert;
                if (at >= m->spec.expert_types.size())
                    return {false, "host experts: expert " + std::to_string(expert) + " of layer " + std::to_string(layer) + " has no type in the line of types"};
                stq_fmt = &m->stq_fmts.at(m->spec.expert_types[at]);
            }
            for (size_t i = 0; i < list.size(); i += cpu::MAXT) {
                cpu::ExpertJobMulti job;
                job.blob = blob;
                job.fmt = stq_fmt;
                job.nt = (int) std::min<size_t>(cpu::MAXT, list.size() - i);
                for (int t = 0; t < job.nt; ++t) {
                    const HostPair& p = *list[i + (size_t) t];
                    if (p.row < 0 || p.row >= (int) n_acts) return {false, "host experts: a pair names row " + std::to_string(p.row) + " past the ring"};
                    job.nact[t] = stq ? (const void*) (rounded + (size_t) p.row * (size_t) m->spec.n_embd) : (const void*) m->acts[(size_t) p.row].data();
                    job.out[t] = out + (size_t) p.pair * m->spec.n_embd;
                }
                jobs.push_back(job);
            }
        }
        m->pool->run_split_multi_native(m->fmt, jobs.data(), (int) jobs.size(), true);
        return {};
    };
    return h;
}

}  // namespace basalt::offload
