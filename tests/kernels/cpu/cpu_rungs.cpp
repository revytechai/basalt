// tests/kernels/cpu/cpu_rungs.cpp - which rungs of the x86-64 CPU expert kernels this machine runs, printed, so a run on a plain AVX2
// machine says what it did (the dispatch is by these probes: cpu_avx2_ok, cpu_avxvnni_ok, cpu_avx512_ok, ...); and the rungs nest
// the way the kernels assume: a higher rung implies AVX2, the floor of every expert kernel. Exit 77 (skip) on a machine with no AVX2:
// the expert kernels refuse to run there, which is the right answer and not a failure of this check.
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstdio>

using namespace basalt::kernels::cpu;

int main() {
    const bool avx1 = cpu_avx1_ok(), avx2 = cpu_avx2_ok(), vnni = cpu_avxvnni_ok(), vnni8 = cpu_avxvnni_int8_ok();
    const bool a512 = cpu_avx512_ok(), a512nv = cpu_avx512_novbmi_ok();
    std::printf("cpu: %s\n", cpu_name().c_str());
    std::printf("rungs: avx1 %d, avx2 %d, avx-vnni %d, avx-vnni-int8 %d, avx512 %d, avx512 without vbmi %d; expert kernels %s\n", avx1, avx2,
                vnni, vnni8, a512, a512nv, cpu_kernels_ok() ? "run" : "do not run here");
    int bad = 0;
    if (avx2 && !avx1) { std::printf("FAIL: avx2 without avx1\n"); ++bad; }
    if ((vnni || vnni8 || a512 || a512nv) && !avx2) { std::printf("FAIL: a rung above avx2 on a CPU without avx2\n"); ++bad; }
    if (bad) return 1;
    if (!avx2) {
        std::printf("SKIP: no AVX2: the expert kernels do not run on this CPU\n");
        return 77;
    }
    std::printf("cpu_rungs: ok\n");
    return 0;
}
