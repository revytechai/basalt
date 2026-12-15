// dspark_dump.cpp - runs the DSpark CPU reference on real weights and writes its block hidden states, base logits,
// drafts and confidences, for comparison with an independent reference.
//   dspark_dump DRAFTER_DIR EMBED.f32 OUTPUT.bf16 TAPS.f32 CTX ANCHOR OUT_PREFIX [sample_from_anchor] [causal 0|1]
#include "spec/dspark_forward.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

template <class T>
static std::vector<T> load(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}
template <class T>
static void save(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
}

static const void* map_ro(const char* p, size_t& n) {
    int fd = open(p, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) return nullptr;
    n = (size_t) st.st_size;
    void* m = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    return m == MAP_FAILED ? nullptr : m;
}

int main(int argc, char** argv) {
    if (argc < 8) { std::fprintf(stderr, "usage: dspark_dump DRAFTER_DIR EMBED_F32 OUTPUT_BF16 TAPS_F32 CTX ANCHOR OUT_PREFIX [sample_from_anchor 0|1] [causal 0|1]\n"); return 2; }
    basalt::spec::DSparkDrafter d;
    std::string err;
    if (!basalt::spec::load_dspark_drafter(argv[1], d, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (argc > 8) d.shape.sample_from_anchor = std::atoi(argv[8]) != 0;
    if (argc > 9) d.shape.causal = std::atoi(argv[9]) != 0;
    size_t ne = 0, nh = 0;
    const void* embed = map_ro(argv[2], ne);
    const void* head = map_ro(argv[3], nh);
    if (!embed || !head) { std::fprintf(stderr, "cannot map the shared weights\n"); return 1; }
    auto taps = load<float>(argv[4]);
    int ctx = std::atoi(argv[5]), anchor = std::atoi(argv[6]);
    const size_t vh = (size_t) d.cfg.vocab * (size_t) d.cfg.hidden;
    if (ne != vh * 4) { std::fprintf(stderr, "%s: %zu bytes, expected %zu (F32 embedding)\n", argv[2], ne, vh * 4); return 1; }
    if (nh != vh * 2) { std::fprintf(stderr, "%s: %zu bytes, expected %zu (BF16 output head)\n", argv[3], nh, vh * 2); return 1; }
    if (ctx <= 0 || taps.size() != (size_t) ctx * d.cfg.decl.tap_layers.size() * (size_t) d.cfg.hidden) {
        std::fprintf(stderr, "%s: %zu floats, expected CTX x tap layers x hidden\n", argv[4], taps.size());
        return 1;
    }
    basalt::spec::SharedHead sh{embed, false, head, true, d.cfg.vocab, d.cfg.hidden};
    auto dr = basalt::spec::DSparkCpuDrafter::load(d, sh, err);
    if (!dr) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (!dr->commit(taps.data(), ctx, 0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    basalt::spec::DraftBlock b;
    if (!dr->draft(anchor, ctx, b, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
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
