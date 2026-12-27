// src/backend/vulkan/vk_spirv.cpp - see vk_spirv.hpp.
#include "vk_spirv.hpp"

#include <unordered_map>
#include <vector>

namespace basalt::backend::vulkan_detail {

namespace {

enum Op : uint32_t {
    OpDecorate = 71, OpMemberDecorate = 72, OpExecutionMode = 16, OpVariable = 59, OpConstant = 43, OpSpecConstant = 50, OpTypeBool = 20, OpTypeInt = 21, OpTypeFloat = 22,
    OpTypeVector = 23, OpTypeMatrix = 24, OpTypeArray = 28, OpTypeStruct = 30, OpTypePointer = 32, OpGroupNonUniformFirst = 333, OpGroupNonUniformLast = 366
};
constexpr uint32_t kStorageWorkgroup = 4, kStoragePushConstant = 9, kExecutionLocalSize = 17, kDecorationBuiltIn = 11;
constexpr uint32_t kBuiltInNumSubgroups = 38, kBuiltInSubgroupSize = 36, kBuiltInSubgroupId = 40, kBuiltInSubgroupLocalInvocationId = 41;

struct Type {
    uint32_t op = 0;
    std::vector<uint32_t> a;   // the operands after the result id
};

struct Reader {
    std::unordered_map<uint32_t, Type> types;
    std::unordered_map<uint32_t, uint32_t> constants;

    uint64_t size(uint32_t id, int depth = 0) const {
        const auto it = types.find(id);
        if (it == types.end() || depth > 16) return 0;
        const Type& t = it->second;
        switch (t.op) {
        case OpTypeBool: return 4;
        case OpTypeInt: case OpTypeFloat: return t.a[0] / 8;
        case OpTypeVector: case OpTypeMatrix: return (uint64_t) t.a[1] * size(t.a[0], depth + 1);
        case OpTypeArray: {
            const auto c = constants.find(t.a[1]);
            return c == constants.end() ? 0 : (uint64_t) c->second * size(t.a[0], depth + 1);
        }
        case OpTypeStruct: {
            uint64_t s = 0;
            for (uint32_t m : t.a) s += size(m, depth + 1);
            return s;
        }
        default: return 0;
        }
    }
};

}  // namespace

namespace {

struct Var {
    uint32_t type, storage;
};

// what the module declares: the types and constants (to size a variable), the pointer types and the variables
struct Scan {
    Reader r;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> pointers;   // id -> (storage class, pointee)
    std::vector<Var> vars;
};

// a declaration: a type, a constant, a pointer type or a variable
void record_declaration(uint32_t op, const uint32_t* a, uint32_t wc, Scan& sc) {
    switch (op) {
    case OpTypeBool: sc.r.types[a[0]] = {op, {}}; break;
    case OpTypeInt: case OpTypeFloat: sc.r.types[a[0]] = {op, {a[1]}}; break;
    case OpTypeVector: case OpTypeMatrix: case OpTypeArray: sc.r.types[a[0]] = {op, {a[1], a[2]}}; break;
    case OpTypeStruct: sc.r.types[a[0]] = {op, std::vector<uint32_t>(a + 1, a + wc - 1)}; break;
    case OpTypePointer: sc.pointers[a[0]] = {a[1], a[2]}; break;
    case OpConstant: case OpSpecConstant: if (wc >= 4) sc.r.constants[a[1]] = a[2]; break;
    case OpVariable: sc.vars.push_back({a[0], a[2]}); break;
    default: break;
    }
}

// what the module says of how it runs: its LocalSize and whether it uses a subgroup operation or built-in
void record_use(uint32_t op, const uint32_t* a, uint32_t wc, SpirvUse& u) {
    switch (op) {
    case OpExecutionMode:
        if (wc >= 6 && a[1] == kExecutionLocalSize) { u.local_size[0] = a[2]; u.local_size[1] = a[3]; u.local_size[2] = a[4]; }
        break;
    case OpDecorate:
        if (wc >= 4 && a[1] == kDecorationBuiltIn && (a[2] == kBuiltInNumSubgroups || a[2] == kBuiltInSubgroupSize || a[2] == kBuiltInSubgroupId || a[2] == kBuiltInSubgroupLocalInvocationId))
            u.subgroup_ops = true;
        break;
    default:
        if (op >= OpGroupNonUniformFirst && op <= OpGroupNonUniformLast) u.subgroup_ops = true;
        break;
    }
}

}  // namespace

SpirvUse spirv_use(const uint32_t* w, size_t n) {
    SpirvUse u;
    constexpr uint32_t kMagic = 0x07230203u;
    if (n < 5 || w[0] != kMagic) return u;
    Scan sc;
    for (size_t i = 5; i < n;) {
        const uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (wc == 0 || i + wc > n) return u;
        const uint32_t* a = w + i + 1;
        record_declaration(op, a, wc, sc);
        record_use(op, a, wc, u);
        i += wc;
    }
    for (const Var& v : sc.vars) {
        const auto p = sc.pointers.find(v.type);
        if (p == sc.pointers.end()) continue;
        if (v.storage == kStorageWorkgroup) u.shared_bytes += sc.r.size(p->second.second);
        else if (v.storage == kStoragePushConstant) u.push_bytes += (uint32_t) sc.r.size(p->second.second);
    }
    u.valid = true;
    return u;
}

}  // namespace basalt::backend::vulkan_detail
