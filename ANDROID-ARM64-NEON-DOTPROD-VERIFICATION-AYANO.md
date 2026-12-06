# Ayano Android ARM64 NEON + DotProd verification notes

## Source assessment

- The uploaded source identifies Ayano 0.11.0.
- The original NNUE implementation had an AVX2 path and a portable scalar fallback, but no ARM NEON path.
- The ordinary linear head uses signed `int16_t` output weights.
- The experimental deep head uses signed `int8_t` weights in its first layer.
- Pairwise input activations are `(a*b) >> 9`, where `a,b` are clamped to 0..255.
- The maximum is `(255*255)>>9 = 127`; therefore the activation is representable as positive signed int8 and can be passed to `SDOT` without a zero-point correction.
- The archive does not contain `nets/default.nnue`; absent a compatible external `EvalFile`, the engine uses its classical evaluation.

## Implemented paths

- ARM64 baseline: AArch64 NEON accumulator update, SCReLU output, pairwise activations, baseline signed-byte vector multiply fallback, and NEON floating-point deep layers.
- ARM64 DotProd: the same NEON kernels plus a dedicated `vdotq_s32`/`SDOT` int8 first-layer kernel.
- The x86 AVX2 implementation and portable scalar implementation remain present.
- DotProd builds check Linux `AT_HWCAP` bit 20 (`HWCAP_ASIMDDP`) at startup before allowing the engine to run.

## Local verification performed

- CMake Release portable host build completed.
- Complete host unit test suite passed: 1/1 test target.
- CMake Release AVX2 host build completed.
- Complete AVX2 host unit test suite passed: 1/1 test target.
- The exact added AArch64 NEON kernel branch was compiled in an isolated Clang translation unit for both `armv8-a+simd` and `armv8.2-a+dotprod`.
- The baseline object contains NEON `SMULL`/`UMULL` instructions and zero `SDOT`; the DotProd object contains real `SDOT` instructions.
- A 500-case randomized mapping check compared the scalar int8 first-layer accumulation with both the baseline pairwise-NEON mapping and the four-lane SDOT mapping; all cases matched.
- The Linux/AArch64 HWCAP runtime-check header path passed a separate C++ syntax check.

## Not yet verified

- The full modified Ayano source has not yet been cross-compiled with Android NDK r27c in this environment.
- Android ELF format, Bionic dependencies, 16 KiB segment alignment, and the final executable's `SDOT` presence are checked by the GitHub Actions workflow and remain pending until that workflow succeeds.
- No DroidFish runtime test has been performed.
- The workflow will label artifacts `no-embedded-net` unless `nets/default.nnue` is added to the source tree before the run.

## Workflow

Path: `.github/workflows/android.yml`

Manual trigger builds:

- `ayano-0.11.0-android-arm64-neon-...`
- `ayano-0.11.0-android-arm64-dotprod-...`

The suffix identifies whether a default network was embedded. Only use the DotProd executable on devices exposing ARM `FEAT_DotProd`.
