# Ayano Android ARM64 NEON + DotProd verification notes

## Source assessment

- The uploaded source identifies Ayano 0.11.0.
- The original NNUE implementation had an AVX2 path and a portable scalar fallback, but no ARM NEON path.
- The ordinary linear head uses signed `int16_t` output weights.
- The experimental deep head uses signed `int8_t` weights in its first layer.
- Pairwise input activations are `(a*b) >> 9`, where `a,b` are clamped to 0..255.
- The maximum is `(255*255)>>9 = 127`; therefore the activation is representable as positive signed int8 and can be passed to `SDOT` without a zero-point correction.
- The uploaded source ZIP does not include `nets/default.nnue`. The Actions log for run #1 shows that the checked-out repository did have the file at build time, because CMake entered the NNUE embedding step. Run #2 also shows the custom command completed. The workflow detects the actual checkout state and names the artifacts accordingly.

## Implemented paths

- ARM64 baseline: AArch64 NEON accumulator update, SCReLU output, pairwise activations, baseline signed-byte vector multiply fallback, and NEON floating-point deep layers.
- ARM64 DotProd: the same NEON kernels plus a dedicated `vdotq_s32`/`SDOT` int8 first-layer kernel.
- The x86 AVX2 implementation and portable scalar implementation remain present.
- DotProd builds check Linux `AT_HWCAP` bit 20 (`HWCAP_ASIMDDP`) at startup before allowing the engine to run.

## Fix for GitHub Actions run #1: host-native NNUE embedding helper

The first Android workflow run failed during CMake's `Integrando la red NNUE` custom command:

```text
/bin/sh: 1: embed_net: not found
```

There were two problems with the original cross-build design:

1. The custom command invoked the helper by the bare name `embed_net`, which was not on the runner's `PATH`.
2. More importantly, `add_executable(embed_net ...)` inside an Android CMake cross-build would produce an AArch64 executable. The x86_64 runner cannot execute that helper.

The correction:

- Native CMake builds invoke their helper using `$<TARGET_FILE:embed_net>` and `VERBATIM`.
- Android cross-builds require `AYANO_EMBED_NET_TOOL` to point to a host-native executable.
- The workflow compiles `tools/embed_net.cpp` with the runner's `c++` before configuring the Android variants, then passes that executable to both CMake configurations.

The next Actions run confirmed this part works: the log advanced through the `Integrando la red NNUE` step and began compiling Android engine objects.

## Fix for GitHub Actions run #2: x86-only prefetch intrinsic

The second run failed while compiling `src/search/tt.cpp` for AArch64:

```text
xmmintrin.h: error: This header is only meant to be used on x86 and x64 architecture
```

The original file included `<xmmintrin.h>` unconditionally for every non-MSVC compiler and called `_mm_prefetch()`. That is an x86 SSE intrinsic and cannot be included by Android AArch64 Clang.

The correction in `src/search/tt.cpp`:

- Keeps `<intrin.h>` and `_mm_prefetch()` for MSVC x86/x64.
- Removes the unconditional `<xmmintrin.h>` include.
- Uses `__builtin_prefetch(address, 0, 3)` for GCC/Clang. Clang's AArch64 backend emits `PRFM PLDL1KEEP` for this builtin.
- Retains a no-op fallback for other compiler/architecture combinations without a supported prefetch intrinsic.

The transposition-table lookup, key/data packing, replacement policy, memory ordering, and search behavior are unchanged. Only the prefetch intrinsic selection differs by compiler/architecture.

## Local verification for run #2 fix

- Portable host Release build: passed.
- Portable host unit executable: 117 tests, 0 failures.
- Existing x86 AVX2 host Release build: passed.
- Existing x86 AVX2 host unit executable: 117 tests, 0 failures.
- Isolated Clang AArch64 code-generation probe for `__builtin_prefetch`: emitted `prfm pldl1keep, [x0]`.
- Source check confirms `src/search/tt.cpp` no longer includes `<xmmintrin.h>`.
- Workflow path and contents are unchanged from the host-helper fix; all CMake configurations pass the absolute host-native `AYANO_EMBED_NET_TOOL` path.
- The supplied run #2 log confirms NNUE embedding completed and Android compilation reached `src/search/tt.cpp` before this failure.

## Not yet verified

- The complete Android NDK r27c NEON build has not yet succeeded after the prefetch fix.
- The DotProd Android build has not yet reached compilation in the supplied run #2 log.
- Android ELF format, Bionic dependencies, 16 KiB segment alignment, and final executable instruction checks remain pending until GitHub Actions succeeds.
- No DroidFish runtime test has been performed.

## Workflow

Path: `.github/workflows/android.yml`

Manual trigger builds separate:

- `ayano-0.11.0-android-arm64-neon-...`
- `ayano-0.11.0-android-arm64-dotprod-...`

The suffix identifies whether the network was embedded. Only use the DotProd executable on devices exposing ARM `FEAT_DotProd`.
