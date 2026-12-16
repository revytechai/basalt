// src/models/ergo/kernels/spec_target.cu - the Ergo model on the GPU as the speculative loop's target (2823). See
// spec_target.cuh.
//
// Red stub: every call refuses; the implementation follows in the next commit.
#include "models/ergo/kernels/spec_target.cuh"

namespace basalt::models::ergo {

ErgoVerifier::ErgoVerifier(const ModelDevice& m) : m_(m) {}

ErgoVerifier::~ErgoVerifier() = default;

std::unique_ptr<ErgoVerifier> ErgoVerifier::create(const ModelDevice&, int, std::vector<int>, std::string& err) {
    err = "ergo verify: not implemented";
    return nullptr;
}

int ErgoVerifier::tap_width() const { return 0; }

int64_t ErgoVerifier::capacity() const { return 0; }

bool ErgoVerifier::verify(const int32_t*, int, int64_t, std::vector<int32_t>&, std::vector<float>&, std::string& err) {
    err = "ergo verify: not implemented";
    return false;
}

bool ErgoVerifier::layer_expert_union(int, std::vector<spec::ExpertUse>&, std::string& err) const {
    err = "ergo verify: not implemented";
    return false;
}

}  // namespace basalt::models::ergo
