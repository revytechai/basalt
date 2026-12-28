// src/offload/layer_bundle.cpp - the bundles of the model's tensors (see layer_bundle.hpp).
#include "basalt/offload/layer_bundle.hpp"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::offload {

using backend::Buffer;
using backend::Dtype;
using backend::Outcome;
using backend::Span;

namespace {
std::string num(uint64_t v) { return std::to_string(v); }
constexpr uint64_t kQ8BlockBytes = 34, kQ8BlockElems = 32;
uint64_t align_up(uint64_t v) { return (v + kBundleAlign - 1) / kBundleAlign * kBundleAlign; }

bool read_at(const PackSpan& s, uint64_t off, uint8_t* dst, uint64_t n, std::string& err) {
    if (off > s.bytes || n > s.bytes - off) {
        err = "a read of " + num(n) + " B at " + num(off) + " runs past a range of " + num(s.bytes) + " B";
        return false;
    }
    const core::FileRange r(s.path, s.offset, s.bytes);
    return n == 0 || core::read_range_at(r, off, dst, n, err);
}
const char* form_name(int kind) {
    switch (kind) {
    case 0: return "verbatim";
    case 1: return "promoted bf16";
    case 2: return "f32";
    case 3: return "promoted f16";
    case 4: return "raw bf16";
    default: return "raw f16";
    }
}
float f16_to_f32(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) {   // an infinity or a NaN, with its payload
        const uint32_t x = ((uint32_t) (h & 0x8000) << 16) | 0x7f800000u | ((uint32_t) m << 13);
        float f;
        std::memcpy(&f, &x, 4);
        return f;
    }
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}
// f32 -> f16 of a value that is exactly an f16 (a promoted one): the sign, exponent and mantissa moved over
uint16_t f32_to_f16_exact(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if ((x & 0x7fffffffu) == 0) return (uint16_t) sign;
    if ((x & 0x7f800000u) == 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (man >> 13) | (man != 0 ? 0x200u : 0u));   // an infinity, or a NaN that stays one
    if (exp <= 0) {   // an f16 subnormal
        man |= 0x800000u;
        return (uint16_t) (sign | (man >> (14 - exp)));
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
}
}  // namespace

LayerBundles::LayerBundles(const Pack& pack, int groups) : pack_(pack), items_((size_t) groups), size_((size_t) groups, 0) {}

Outcome LayerBundles::put(int g, BundleItem item) {
    if (g < 0 || (size_t) g >= items_.size()) return {false, "bundle group " + std::to_string(g) + " does not exist"};
    for (const BundleItem& i : items_[(size_t) g])
        if (i.name == item.name) return {false, "bundle group " + std::to_string(g) + " has " + item.name + " twice"};
    // a Q8_0 span counts elements, 32 to a block of 34 bytes: it can only start on a whole number of blocks
    const uint64_t start = item.dtype == Dtype::Q8_0 ? kBundleAlign * kQ8BlockBytes / 2 : kBundleAlign;   // the least common multiple of 256 and 34
    item.offset = (size_[(size_t) g] + start - 1) / start * start;
    size_[(size_t) g] = item.offset + align_up(item.bytes);
    items_[(size_t) g].push_back(std::move(item));
    return {};
}

Outcome LayerBundles::add_i8(int g, const std::string& name) {
    const PackSection* sec = pack_.section("dense_i8");
    const DenseI8Tensor* t = nullptr;
    for (const DenseI8Tensor& x : pack_.dense_i8)
        if (x.name == name) t = &x;
    if (t == nullptr || sec == nullptr) return {false, "the pack's dense_i8 section has no tensor " + name};
    if (t->scale_bytes != 4) return {false, "dense_i8 " + name + ": its scales are fp16, the int8 matvec reads f32 ones"};
    const uint64_t codes = t->in * t->out;
    if (t->scales != t->codes + codes)
        return {false, "dense_i8 " + name + ": its scales start at " + num(t->scales) + ", not right after its codes (" + num(t->codes + codes) +
                           "); the int8 matvec reads them as one plane"};
    BundleItem it;
    it.name = name;
    it.form = ItemForm::I8Plane;
    it.bytes = codes + 4 * t->out;
    it.count = it.bytes;
    it.dtype = Dtype::U8;
    it.src = PackSpan{sec->span.path, sec->span.offset + t->codes, it.bytes};
    return put(g, std::move(it));
}

Outcome LayerBundles::add_fp8(int g, const std::string& name) {
    const PackSection* sec = pack_.section("hc_fp8");
    const Fp8Matrix* m = nullptr;
    for (const Fp8Matrix& x : pack_.hc_fp8)
        if (x.name == name) m = &x;
    if (m == nullptr || sec == nullptr) return {false, "the pack's hc_fp8 section has no matrix " + name};
    BundleItem c;
    c.name = name;
    c.form = ItemForm::Fp8Codes;
    c.bytes = m->rows * m->cols;
    c.count = c.bytes;
    c.dtype = Dtype::U8;
    c.src = PackSpan{sec->span.path, sec->span.offset + m->codes, c.bytes};
    Outcome o = put(g, std::move(c));
    if (!o.ok) return o;
    BundleItem s;
    s.name = name + "#scales";
    s.form = ItemForm::Fp8Scales;
    s.bytes = m->rows * 2;
    s.count = m->rows;
    s.dtype = Dtype::BF16;
    s.src = PackSpan{sec->span.path, sec->span.offset + m->scales, s.bytes};
    return put(g, std::move(s));
}

namespace {

// the op reads the tensor in `form` without rounding it: bf16 from a bf16 source, f16 from an f16 one, f32 from any of them; no other form is a dense one
bool dense_form_reads(ItemForm form, int kind) {
    const bool bf_src = kind == 1 || kind == 4, f16_src = kind == 3 || kind == 5, f32_src = kind == 2;
    return !((form == ItemForm::Bf16 && !bf_src) || (form == ItemForm::F16 && !f16_src) || (form == ItemForm::F32 && !(bf_src || f16_src || f32_src)) ||
             (form != ItemForm::Bf16 && form != ItemForm::F16 && form != ItemForm::F32));
}

}  // namespace

Outcome LayerBundles::add_dense(int g, const std::string& name, ItemForm form, int64_t want_elements) {
    const DenseEntry* e = pack_.dense_entry(name);
    if (e == nullptr) return {false, "the pack's dense pool has no tensor " + name};
    if (want_elements > 0 && e->elements() != (uint64_t) want_elements)
        return {false, "dense tensor " + name + " has " + num(e->elements()) + " elements, the model's shape needs " + num((uint64_t) want_elements)};
    if (!dense_form_reads(form, e->kind))
        return {false, "dense tensor " + name + " is held as " + form_name(e->kind) + "; the op reads " + (form == ItemForm::Bf16 ? "bf16" : form == ItemForm::F16 ? "f16" : "f32") +
                           ", which would round it"};
    BundleItem it;
    it.name = name;
    it.form = form;
    it.kind = e->kind;
    it.count = e->elements();
    it.dtype = form == ItemForm::Bf16 ? Dtype::BF16 : form == ItemForm::F16 ? Dtype::F16 : Dtype::F32;
    it.bytes = it.count * (form == ItemForm::F32 ? 4 : 2);
    it.src = e->span;
    return put(g, std::move(it));
}

Outcome LayerBundles::add_source(int g, const std::string& name, uint64_t want_elements) {
    const SourceTensor* t = pack_.tensor(name);
    if (t == nullptr) return {false, "the pack's source tensors have no " + name};
    uint64_t elems = 1;
    for (uint64_t d : t->shape) elems *= d;
    if (want_elements != 0 && elems != want_elements) return {false, "tensor " + name + " has " + num(elems) + " elements, the model's shape needs " + num(want_elements)};
    BundleItem it;
    it.name = name;
    it.form = ItemForm::Raw;
    it.bytes = t->bytes;
    it.count = elems;
    it.dtype = t->type_id == kTypeQ8 ? Dtype::Q8_0 : t->type_id == kTypeF16 ? Dtype::F16 : t->type_id == kTypeBf16 ? Dtype::BF16 : t->type_id == kTypeF32 ? Dtype::F32 : Dtype::U8;
    it.src = t->span;
    return put(g, std::move(it));
}

Outcome LayerBundles::add_head(int g) {
    const PackSection* sec = pack_.section("head_i8");
    if (!pack_.has_head_i8 || sec == nullptr) return {false, "the pack has no head_i8 section"};
    const uint64_t codes = pack_.head_i8.in * pack_.head_i8.out;
    if (pack_.head_i8.scales != codes) return {false, "head_i8: its scales start at " + num(pack_.head_i8.scales) + ", not right after its codes (" + num(codes) + ")"};
    BundleItem it;
    it.name = "head_i8";
    it.form = ItemForm::I8Plane;
    it.bytes = codes + 4 * pack_.head_i8.out;
    it.count = it.bytes;
    it.dtype = Dtype::U8;
    it.src = PackSpan{sec->span.path, sec->span.offset, it.bytes};
    return put(g, std::move(it));
}

const BundleItem* LayerBundles::find(int g, const std::string& name) const {
    if (g < 0 || (size_t) g >= items_.size()) return nullptr;
    for (const BundleItem& i : items_[(size_t) g])
        if (i.name == name) return &i;
    return nullptr;
}
std::vector<uint64_t> LayerBundles::group_bytes() const { return size_; }
uint64_t LayerBundles::bytes(int g) const { return size_[(size_t) g]; }

Span LayerBundles::span(int g, const std::string& name, const Buffer& buf) const {
    Span s;
    const BundleItem* i = find(g, name);
    if (i == nullptr) return s;
    const uint64_t unit = i->dtype == Dtype::F32 ? 4 : (i->dtype == Dtype::F16 || i->dtype == Dtype::BF16) ? 2 : i->dtype == Dtype::Q8_0 ? 1 : 1;
    s.buf = buf;
    s.dtype = i->dtype;
    s.count = i->count;
    s.offset = i->dtype == Dtype::Q8_0 ? i->offset / kQ8BlockBytes * kQ8BlockElems : i->offset / unit;   // Q8_0: an offset counts elements (a multiple of 32): bundle offsets keep that when the rows are whole blocks
    return s;
}

Outcome LayerBundles::fill(int g, uint8_t* dst, uint64_t bytes) {
    if (g < 0 || (size_t) g >= items_.size() || bytes < size_[(size_t) g]) return {false, "bundle group " + std::to_string(g) + " is " + num(size_[(size_t) g]) + " B, asked for " + num(bytes)};
    std::string err;
    for (const BundleItem& it : items_[(size_t) g]) {
        uint8_t* out = dst + it.offset;
        if (it.form == ItemForm::I8Plane || it.form == ItemForm::Fp8Codes || it.form == ItemForm::Fp8Scales || it.form == ItemForm::Raw) {
            if (!read_at(it.src, 0, out, it.bytes, err)) return {false, it.name + ": " + err};
            continue;
        }
        std::vector<uint8_t> raw((size_t) it.src.bytes);
        if (!read_at(it.src, 0, raw.data(), it.src.bytes, err)) return {false, it.name + ": " + err};
        const uint64_t n = it.count;
        for (uint64_t i = 0; i < n; ++i) {
            switch (it.form) {
            case ItemForm::F32: {
                float f;
                if (it.kind == 4) { const uint32_t u = (uint32_t) (raw[2 * i] | (raw[2 * i + 1] << 8)) << 16; std::memcpy(&f, &u, 4); }
                else if (it.kind == 5) f = f16_to_f32((uint16_t) (raw[2 * i] | (raw[2 * i + 1] << 8)));
                else std::memcpy(&f, &raw[4 * i], 4);   // promoted bf16, f32, promoted f16: the value as f32
                std::memcpy(out + 4 * i, &f, 4);
                break;
            }
            case ItemForm::Bf16: {
                uint16_t h;
                if (it.kind == 4) std::memcpy(&h, &raw[2 * i], 2);
                else { uint32_t u; std::memcpy(&u, &raw[4 * i], 4); h = (uint16_t) (u >> 16); }   // a promoted bf16's high half is the value
                std::memcpy(out + 2 * i, &h, 2);
                break;
            }
            default: {   // F16
                uint16_t h;
                if (it.kind == 5) std::memcpy(&h, &raw[2 * i], 2);
                else { float f; std::memcpy(&f, &raw[4 * i], 4); h = f32_to_f16_exact(f); }
                std::memcpy(out + 2 * i, &h, 2);
                break;
            }
            }
        }
    }
    return {};
}

}  // namespace basalt::offload
