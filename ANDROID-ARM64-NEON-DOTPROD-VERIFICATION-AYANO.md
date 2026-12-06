# Ayano Android ARM64 NEON + DotProd verification notes

## Source assessment

- The uploaded source identifies Ayano 0.11.0.
- The original NNUE implementation had an AVX2 path and a portable scalar fallback, but no ARM NEON path.
- The ordinary linear head uses signed `int16_t` output weights.
- The experimental deep head uses signed `int8_t` weights in its first layer.
- Pairwise input activations are `(a*b) >> 9`, where `a,b` are clamped to 0..255.
- The maximum is `(255*255)>>9 = 127`; therefore the activation is representable as positive signed int8 and can be passed to `SDOT` without a zero-point correction.
- The uploaded source ZIP does not include `nets/default.nnue`. The GitHub Actions log for run #1 shows that the checked-out repository did have the file at build time, because CMake entered the NNUE embedding custom command. The workflow detects the actual checkout state and names the artifacts accordingly.

## Implemented paths

- ARM64 baseline: AArch64 NEON accumulator update, SCReLU output, pairwise activations, baseline signed-byte vector multiply fallback, and NEON floating-point deep layers.
- ARM64 DotProd: the same NEON kernels plus a dedicated `vdotq_s32`/`SDOT` int8 first-layer kernel.
- The x86 AVX2 implementation and portable scalar implementation remain present.
- DotProd builds check Linux `AT_HWCAP` bit 20 (`HWCAP_ASIMDDP`) at startup before allowing the engine to run.

## Fix for GitHub Actions run #1

The reported failure occurred during CMake's `Integrando la red NNUE` custom command, before the Ayano engine objects were compiled:

```text
[1/42] Building CXX object CMakeFiles/embed_net.dir/tools/embed_net.cpp.o
[2/42] Linking CXX executable embed_net
[3/42] Integrando la red NNUE
/bin/sh: 1: embed_net: not found
```

There were two problems with the original cross-build design:

1. The custom command invoked the helper by the bare name `embed_net`, which is not on the runner's `PATH`.
2. More importantly, `add_executable(embed_net ...)` inside an Android CMake cross-build would produce an AArch64 executable. The x86_64 runner cannot execute that helper.

The correction is two-part:

- Native CMake builds invoke their helper using `$<TARGET_FILE:embed_net>` and `VERBATIM`.
- Android cross-builds require `AYANO_EMBED_NET_TOOL` to point to a host-native executable. The workflow compiles `tools/embed_net.cpp` with the runner's `c++` before configuring the Android variants, then passes that executable to both CMake configurations.

This keeps NNUE embedding enabled when `nets/default.nnue` is present and does not remove, replace, or alter the network file.

## Local verification performed for this fix

- Portable host Release build completed previously.
- Portable host unit tests passed: 1/1 test target.
- Rebuilt the host NNUE embedding helper with the host C++ compiler.
- Tested CMake's native helper path with a disposable four-byte fixture file; the helper generated `embedded_net.cpp` and the generated object compiled. The fixture was removed afterward and is not a chess network.
- Configured a cross-compiling CMake test with a host-native helper path. The generated Ninja command invoked the absolute host helper path and did not define a cross-built `embed_net` target.
- Ran the generated custom command and compiled the generated embedding object successfully in that cross-compiling configuration.
- Existing SIMD verification from the initial port: isolated AArch64 Clang compilation for baseline NEON and DotProd; baseline contains NEON widening multiply and no `SDOT`; DotProd contains real `SDOT`; 500 randomized scalar-vs-vector accumulation mapping cases matched.

## Not yet verified

- The full modified Ayano source has not yet completed an Android NDK r27c cross-build after this CMake fix.
- Android ELF format, Bionic dependencies, 16 KiB segment alignment, and final executable instruction checks remain pending until GitHub Actions succeeds.
- No DroidFish runtime test has been performed.

## Workflow

Path: `.github/workflows/android.yml`

Manual trigger builds:

- `ayano-0.11.0-android-arm64-neon-...`
- `ayano-0.11.0-android-arm64-dotprod-...`

The suffix identifies whether the network was embedded. Only use the DotProd executable on devices exposing ARM `FEAT_DotProd`.
