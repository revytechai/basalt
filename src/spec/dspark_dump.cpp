// dspark_dump.cpp - runs the DSpark CPU reference on real weights and writes its block hidden states, base logits,
// drafts and confidences, for comparison with an independent reference.
//   dspark_dump DRAFTER_DIR EMBED.f32 OUTPUT.bf16 TAPS.f32 CTX ANCHOR OUT_PREFIX [sample_from_anchor] [causal 0|1]
#include "spec/dspark_forward.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

static constexpr const char* kTag = "dspark_dump";

// the whole file as T; empty with the reason logged when it does not open or does not read in full
template <class T>
static std::vector<T> load(const char* p, bool& ok) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        basalt::log::error(kTag, "%s: cannot open", p);
        ok = false;
        return {};
    }
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    if (!f) {
        basalt::log::error(kTag, "%s: cannot read it in full", p);
        ok = false;
        return {};
    }
    return v;
}
template <class T>
static void save(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
}

int main(int argc, char** argv) {
    if (argc < 8) { basalt::log::error(kTag, "usage: dspark_dump DRAFTER_DIR EMBED_F32 OUTPUT_BF16 TAPS_F32 CTX ANCHOR OUT_PREFIX [sample_from_anchor 0|1] [causal 0|1]"); return 2; }
    basalt::spec::DSparkDrafter d;
    std::string err;
    if (!basalt::spec::load_dspark_drafter(argv[1], d, err)) { basalt::log::error(kTag, "%s", err.c_str()); return 1; }
    if (argc > 8) d.shape.sample_from_anchor = std::atoi(argv[8]) != 0;
    if (argc > 9) d.shape.causal = std::atoi(argv[9]) != 0;
    std::string why;
    const auto embed_file = basalt::platform::MappedFile::open_ro(argv[2], &why);
    if (!embed_file) { basalt::log::error(kTag, "%s: cannot map the shared weights: %s", argv[2], why.c_str()); return 1; }
    const auto head_file = basalt::platform::MappedFile::open_ro(argv[3], &why);
    if (!head_file) { basalt::log::error(kTag, "%s: cannot map the shared weights: %s", argv[3], why.c_str()); return 1; }
    const size_t ne = (size_t) embed_file->size(), nh = (size_t) head_file->size();
    const void* embed = embed_file->data();
    const void* head = head_file->data();
    bool read_ok = true;
    auto taps = load<float>(argv[4], read_ok);
    if (!read_ok) return 1;
    int ctx = std::atoi(argv[5]), anchor = std::atoi(argv[6]);
    const size_t vh = (size_t) d.cfg.vocab * (size_t) d.cfg.hidden;
    if (ne != vh * 4) { basalt::log::error(kTag, "%s: %zu bytes, expected %zu (F32 embedding)", argv[2], ne, vh * 4); return 1; }
    if (nh != vh * 2) { basalt::log::error(kTag, "%s: %zu bytes, expected %zu (BF16 output head)", argv[3], nh, vh * 2); return 1; }
    if (ctx <= 0 || taps.size() != (size_t) ctx * d.cfg.decl.tap_layers.size() * (size_t) d.cfg.hidden) {
        basalt::log::error(kTag, "%s: %zu floats, expected CTX x tap layers x hidden", argv[4], taps.size());
        return 1;
    }
    basalt::spec::SharedHead sh{embed, false, head, true, d.cfg.vocab, d.cfg.hidden};
    auto dr = basalt::spec::DSparkCpuDrafter::load(d, sh, err);
    if (!dr) { basalt::log::error(kTag, "%s", err.c_str()); return 1; }
    if (!dr->commit(taps.data(), ctx, 0, err)) { basalt::log::error(kTag, "%s", err.c_str()); return 1; }
    basalt::spec::DraftBlock b;
    if (!dr->draft(anchor, ctx, b, err)) { basalt::log::error(kTag, "%s", err.c_str()); return 1; }
    std::string pre = argv[7];
    save(pre + ".hidden.f32", dr->last_hidden());
    save(pre + ".base.f32", dr->last_base_logits());
    save(pre + ".tokens.i32", b.tokens);
    save(pre + ".conf.f32", b.confidence);
    std::printf("rows %d drafts:", dr->block_rows());
    for (int t : b.tokens) std::printf(" %d", t);
    std::printf("\nconfidence:");
    for (float c : b.confidence) std::printf(" %.4f", c);
    std::printf("\n");
    return 0;
}
