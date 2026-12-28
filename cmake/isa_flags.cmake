# cmake/isa_flags.cmake - the vector-extension flags of the x86 CPU kernels, one list per instruction set rung.
# Included from the top-level CMakeLists.txt before the first target that uses them (the host-only build's kernels_cpu_host
# and the engine build's kernels_cpu, cmake/cpu_prefill_libs.cmake); the values are what the root file held.

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  # /arch:AVX512 also permits conflict detection instructions in the dispatched objects.
  set_property(SOURCE src/kernels/cpu/expert_layout.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_REQUIRE_AVX512CD)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx512_novbmi_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx2_bmi2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1;-D__AVXVNNIINT8__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx512_novbmi_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mno-avx512vbmi;-mf16c;-mfma")
  # A per-feature -mavx2 does not disable AVX-512 inherited from a global -march=native. Keep every lower-ISA
  # file below EVEX: the compiler may otherwise use AVX-512 forms anywhere in the file, including its fallback code.
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c;-mno-avx512f")
  set(_isa_avx2_bmi2_flags "-mavx2;-mfma;-mf16c;-mbmi2;-mno-avx512f")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2;-mno-avx512f")
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx;-mno-avx512f")
endif()
