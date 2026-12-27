// exact_exp.glsl - exp(x) to within 1 ulp on ANY conforming driver. Vulkan allows exp a few ulp, and NVIDIA compiles it to an ex2 of x * log2(e), whose argument rounding alone
// is |x| ulp of relative error in the result; an activation that rounds the SwiGLU's output to integer codes (STQ's 15-bit prep) then flips a code where the CPU's expf does
// not, and a layer output moves by 5e-6 (layer_moe_vulkan_stq_test on the GB10). So this computes it by the argument reduction x = k ln2 + r, |r| <= ln2 / 2 (ln2 in two
// parts), the series to r^7 (truncation 5e-9 of the result), and the scale 2^k as an exponent.
//
// THE REDUCTION IS WRITTEN WITH `precise` MULTIPLIES AND SUBTRACTIONS, NOT fma(), AND THAT IS ON PURPOSE. The first form was two fma() steps, r = fma(-k, ln2_hi, x), then
// r = fma(-k, ln2_lo, r), with `precise` on the locals. `precise` becomes NoContraction on the instruction, and glslang cannot put it on an fma(): that is an extended instruction (OpExtInst Fma),
// so the two steps were the one place no qualifier reached. A driver that reassociates may merge them into x - k * (ln2_hi + ln2_lo) with the constants added back into one f32 and the product
// rounded: an absolute error of up to 1e-6 in r near |x| = 20, which is 9.4 ulp of the result. Mesa 25.2.8 with LLVM 20.1.2 (lavapipe on a GB10 host) does exactly that, and
// vulkan_stq_parity_swiglu measured 1.12e-06 = 9.37 ulp there (LLVM 19.1.7 measures 1.62e-07 = 1.36 ulp on the same SPIR-V). The steps below are plain `precise` operations, which a
// driver may neither fuse nor reassociate, and each is exact, so no rounding is left for a driver to move:
//   * kh = k * ln2_hi is exact in f32. Valid for -87 <= x <= 88, where k = roundEven(x * log2 e) lies in [-126, 127], so |k| <= 127 has at most 7 significant bits; ln2_hi =
//     0.693145751953125 = 22713 / 32768 has 15; the product has at most 22 of f32's 24.
//   * r1 = x - kh is exact: kh is within a factor of two of x (x lies in [(k - 1/2) ln2, (k + 1/2) ln2], and for |k| >= 1 that is between 1/2 and 3/2 of k ln2, which kh is
//     0.9999979 of), so the difference is exact (Sterbenz); for k = 0, kh = 0 and r1 = x.
//   * kl = k * ln2_lo (ln2_lo = ln2 - ln2_hi = 1.4286067653301868e-6) is rounded, |kl| <= 1.8e-4, so its rounding is at most 1e-11 absolute; r = r1 - kl adds one rounding of r. Together
//     they move r by about 1e-11, a thousandth of an ulp of a result.
// vulkan_stq_parity swiglu runs the sweep of g in [-20, 20], both sides of every point where k changes and the two ends of the range (g = -88 is k = 127, g = 87 is k = -126), and a
// test-only variant of this file (-DBASALT_EXP_FOLD: BenchStqSwigluFold) that does the merged evaluation by construction and must fail the sweep's limit on every driver.
// Every local is `precise` (vulkan_exact_exp_precise_test).
//
// Valid for -87 <= x <= 88: outside it the hardware's exp (a denormal, zero or infinity result is the driver's to say).
float exp_acc(float x) {
    if (!(x >= -87.0 && x <= 88.0)) return exp(x);
    precise float k = roundEven(x * 1.44269504088896341);
#ifdef BASALT_EXP_FOLD
    // the test variant: the reduction as a driver that merged the two parts of ln2 evaluates it (one f32 constant, the product rounded)
    precise float kfold = k * 0.6931471805599453;
    precise float r = x - kfold;
#else
    precise float kh = k * 0.693145751953125;               // ln2 high part: 15 significant bits, so the product is exact (see above)
    precise float r1 = x - kh;                              // exact
    precise float kl = k * 1.4286067653301868e-6;           // ln2 - high part
    precise float r = r1 - kl;
#endif
    precise float q = fma(r, 1.98412698e-4, 1.38888889e-3);   // 1/5040 and 1/720
    q = fma(r, q, 8.33333333e-3);                          // 1/120
    q = fma(r, q, 4.16666667e-2);                          // 1/24
    q = fma(r, q, 1.66666667e-1);                          // 1/6
    q = fma(r, q, 0.5);
    precise float t = fma(r * r, q, r);                    // e^r - 1
    precise float e = 1.0 + t;
    return e * uintBitsToFloat(uint(int(k) + 127) << 23u);
}
