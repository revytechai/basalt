// src/models/qwen4a3b/vulkan_model_cells.cpp - a sequence's cells to and from the host, for a conversation parked out of the device (OpModel::read_cells and write_cells).
//
// A part of an attention layer is a stream of bytes in the sequence's own order: the K (or V) values page by page, the scales page by page, or the pooled keys. The K and V pages
// and their scales go through the sequence's page table (Seq::pages: logical page p is physical page pages[p] of the layer's pool); the pool is one buffer or banks of whole
// pages (the banks cut K and V alone, by the pool's page; the scales are one span for the whole pool). The pooled keys are the sequence's own, not paged.
#include "vulkan_model_core.hpp"

#include "vulkan_cell_map.hpp"

#include <algorithm>

namespace basalt::models::qwen4a3b {

namespace {

using CellPart = backend::OpModel::CellPart;

/// Where the bytes of a part are: a span, the byte offset in it, and how many bytes follow there in one run.
struct Place {
    Span span;
    uint64_t at = 0, room = 0;
};

struct PartShape {
    bool paged = false;      // goes through the page table
    uint64_t width = 0;      // bytes of a value: f32 keys, int8 codes, halves
    uint64_t page_bytes = 0; // bytes of a page of this part (paged parts)
    uint64_t total = 0;      // bytes of the part
};

PartShape shape_of(const Core& m, const QsaState& d, CellPart part) {
    const Geo& G = *m.g;
    PartShape p;
    const bool scales = part == CellPart::KScale || part == CellPart::VScale;
    p.width = part == CellPart::Index ? 4 : !scales && m.opt.kv_int8 ? 1 : 2;
    p.paged = part != CellPart::Index;
    const uint64_t values = (uint64_t) G.NKV * G.PAGE * G.HD;   // of K a page, and as many of V
    p.page_bytes = scales ? values / 64 * 2 : values * p.width;
    if (part == CellPart::Index) p.total = d.pooled.count * p.width;
    else p.total = (uint64_t) m.seq.pages.size() * p.page_bytes;
    return p;
}

// the place of byte `at` of a paged part
bool paged_place(const Seq& s, const QsaState& d, CellPart part, const PartShape& sh, uint64_t at, Place& out) {
    const bool scales = part == CellPart::KScale || part == CellPart::VScale;
    const bool banked = !scales && !d.banks.k.empty();
    CellRun run;
    if (!locate_cells(s.pages, banked ? (uint64_t) d.banks.pages_per_bank : 0, sh.page_bytes, at, run)) return false;
    out.room = run.room;
    out.at = run.at;
    if (scales) out.span = part == CellPart::KScale ? d.kscale : d.vscale;   // one span for the whole pool, whatever banks cut the codes
    else if (banked) out.span = part == CellPart::K ? d.banks.k[run.bank] : d.banks.v[run.bank];
    else out.span = part == CellPart::K ? d.kpool : d.vpool;
    return true;
}

bool find_place(const Seq& s, const QsaState& d, CellPart part, const PartShape& sh, uint64_t at, Place& out) {
    if (at >= sh.total) return false;
    if (sh.paged) return paged_place(s, d, part, sh, at, out);
    out.span = d.pooled;
    out.at = at;
    out.room = sh.total - at;
    return true;
}

// the layer-th attention layer's cells, or null
const QsaState* attention_layer(const Core& m, const Seq& s, int layer) {
    if (!m.opened) return nullptr;
    for (int l = 0, n = 0; l < m.g->L; ++l)
        if (m.g->qsa(l) && n++ == layer) return &s.qsa[(size_t) l];
    return nullptr;
}

}  // namespace

// `bytes` at `offset` of a part of the `layer`-th attention layer, to the host (`to`) or from it, run by run where the page table and the banks cut it.
bool Core::cells(Seq& s, int layer, CellPart part, uint64_t offset, uint8_t* to, const uint8_t* from, uint64_t bytes, std::string& err) {
    const QsaState* d = attention_layer(*this, s, layer);
    if (d == nullptr) { err = "there is no attention layer " + std::to_string(layer); return false; }
    const bool scales = part == CellPart::KScale || part == CellPart::VScale;
    if (scales && !opt.kv_int8) { err = "fp16 cells have no scales"; return false; }
    const PartShape sh = shape_of(*this, *d, part);
    while (bytes > 0) {
        Place p;
        if (!find_place(s, *d, part, sh, offset, p)) break;
        const uint64_t n = std::min(bytes, p.room);
        const uint64_t at = p.span.offset * sh.width + p.at;
        const Outcome o = to != nullptr ? dev->download(p.span.buf, at, to, n, dev->queue()) : dev->upload(p.span.buf, at, from, n, dev->queue());
        if (!o.ok) { err = "the cells of attention layer " + std::to_string(layer) + ": " + o.why; return false; }
        if (to != nullptr) to += n;
        else from += n;
        offset += n;
        bytes -= n;
    }
    if (bytes > 0) { err = "the cells of attention layer " + std::to_string(layer) + " end " + std::to_string(bytes) + " bytes before the piece asked for"; return false; }
    return true;
}

}  // namespace basalt::models::qwen4a3b
