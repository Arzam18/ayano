# How the network is trained

The embedded network, `nets/default.nnue`, was trained on a GPU with
[bullet](https://github.com/jw1912/bullet) and public data from
[Leela Chess Zero](https://lczero.org), the part of its T80 test run from January 2024. The data is
published by linrock, already converted to the binpack format and filtered (version `min-v2.v6`). In
the measurements this network is called c1. Here is what you need to reproduce it.

The 0.10.0 network, b1, came from the same recipe with the T91 cycle data that xu-shawn packaged and
Adam Twiss filtered. With the 0.11 search and at an equal number of nodes, c1 beats it by
+25.7 ± 12.4 Elo (1772 games).

| File | What it is |
|---|---|
| `ayano.rs` | The trainer, a program for bullet |
| `convert_net.py` | Converts bullet's output to Ayano's format and checks that both evaluate the same |
| `calibrate_scale.py` | Computes the scale of a new network |
| `calibration.fen` | 712 positions, some repeated, from the engine's first games on Lichess |
| `ayano_deep.rs`, `convert_deep_net.py` | The same for a network with a deep head, experimental: see [Deep head](#deep-head-experimental) |
| `LICENSE.bullet` | bullet's MIT license; `ayano.rs` and `ayano_deep.rs` start from its examples |

## Requirements

- An NVIDIA GPU with CUDA. A 12 GB RTX 3060 with CUDA 13.5 was used.
- Stable Rust. On Windows, also Visual Studio Build Tools.
- Python with `numpy` and `python-chess`, and something that decompresses zstd: `zstd` or
  Python 3.14, which includes it in `compression.zstd`.
- 17 GB of disk while the data is decompressed, 9.2 GB afterwards.

All of this has only been tested on Windows.

## Steps

The commands start from a working folder with `ayano` (this repository), `bullet` and `data/t80`,
and use bash syntax.

1. **Get bullet** and check out the version that was used:

   ```bash
   git clone https://github.com/jw1912/bullet
   git -C bullet checkout 5d70177
   cp ayano/training/ayano.rs bullet/examples/
   ```

   Declare the example in `bullet/crates/bullet_lib/Cargo.toml`:

   ```toml
   [[example]]
   name = "ayano"
   path = "../../examples/ayano.rs"
   ```

2. **Download the data.** It is the file `test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst` from
   [`linrock/test80-2024`](https://huggingface.co/datasets/linrock/test80-2024), 7.7 GB. Its page
   publishes the SHA-256 checksum of each file. Decompressed, it takes 9.2 GB and goes in
   `data/t80`:

   ```bash
   zstd -d test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst -o data/t80/test80-2024-01-jan-2tb7p.min-v2.v6.binpack
   ```

3. **Build and train.** `AYANO_DATA` is the data folder: the trainer reads all the `.binpack` files
   in it. The `c1` network took 7 h 6 min, with test games running on the CPU at the same time:

   ```bash
   (cd bullet && cargo build --release -p bullet_lib --example ayano --features cuda)
   AYANO_NET=c1 AYANO_SB=320 AYANO_DATA=data/t80 bullet/target/release/examples/ayano
   ```

   It saves a copy every 10 superbatches in `checkpoints`. The final result ends up in
   `checkpoints/c1-320/quantised.bin`.

4. **Build the engine.** On Windows, `scripts\build.cmd` produces `build\release\ayano.exe`. On
   Linux, `make` produces `ayano` in the repository folder.

5. **Convert the network and calibrate its scale.** The scale makes the evaluations measure like
   those of the previous network, because the search's pruning margins were tuned with networks on
   that scale. Here `engine` is the executable you have just built, with the previous network
   embedded:

   ```bash
   python ayano/training/convert_net.py checkpoints/c1-320/quantised.bin c1-155.nnue 155 engine
   python ayano/training/calibrate_scale.py engine engine c1-155.nnue 155
   python ayano/training/convert_net.py checkpoints/c1-320/quantised.bin c1.nnue 144 engine
   ```

   Against b1, `c1` gave 141 by slope and 144 by deviation, and 144 was chosen, which matches the
   spread of the evaluations. With b1 against 0.9.1 the values were 145 and 163, and 155 was
   chosen. Whether another value performs better has not been measured with games. The two engines
   must evaluate the same except for the network: `eval` returns the evaluation the search uses,
   with all its adjustments.

   With an engine as the last argument, `convert_net.py` compares the engine's evaluations with
   those of an independent Python version and stops if they do not match.

6. **Measure the network before adopting it**, against the current one and against external
   opponents, with `match`. If it wins, copy it to `nets/default.nnue` and rebuild. A match only
   against the previous network can exaggerate the gain.

## Which positions are used

When reading, `ayano.rs` skips the positions from the first 16 plies, those in check, and those
whose move is a capture, a promotion, castling or an en passant capture. It also skips those with
an evaluation above 10,000, which includes the ones marked by the data filter.

| Parameter | Value |
|---|---|
| Architecture | `(768x8hm -> 1024)x2 -> 8` |
| Batch | 16,384 positions, 6104 batches per superbatch |
| Superbatches | 320, about 32 billion positions seen |
| Game result weight | From 0.2 to 0.4 |
| Learning rate | From 0.001 to 0.0000024, with cosine decay |
| Training scale | 400 |

Changing the network size requires changing `HIDDEN` in `ayano.rs`, the constants in
`convert_net.py` and `AYANO_HIDDEN` at build time. The king bucket layout must match in `ayano.rs`,
`convert_net.py` and `src/nnue/network.h`.

## Deep head (experimental)

With `EvalFile`, the engine also reads networks with a deeper head: the hidden layer multiplies its
neurons in pairs and, in each output bucket, layers of 16, 32 and 1 neurons follow (ENQ3 format).
The first one, d1, lost to c1 at equal time, so it is not the embedded one: see
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#deep-head-experimental).

It is trained like the linear one, with `ayano_deep.rs` also declared in `Cargo.toml`
(`name = "ayano_deep"`, `path = "../../examples/ayano_deep.rs"`). d1 used the January and the
February 2024 data; the February file is `test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst`, 6.9 GB
(8.3 GB decompressed). Both go in a separate folder, `data/t80-jan-feb`, so that the c1 recipe
keeps reading only January:

```bash
(cd bullet && cargo build --release -p bullet_lib --example ayano_deep --features cuda)
AYANO_NET=d1 AYANO_SB=320 AYANO_DATA=data/t80-jan-feb bullet/target/release/examples/ayano_deep
python ayano/training/convert_deep_net.py checkpoints/d1-320/quantised.bin d1-400.nnue 400 engine
python ayano/training/calibrate_scale.py engine engine d1-400.nnue 400
python ayano/training/convert_deep_net.py checkpoints/d1-320/quantised.bin d1.nnue 152 engine
```

`convert_deep_net.py` reorders the neurons by activity, measured on `calibration.fen`, so that the
engine skips more groups of zero inputs; the network evaluates exactly the same. With an engine as
the last argument, it compares the engine's evaluations with those of a Python version, like
`convert_net.py`.

## Data license

Leela Chess Zero publishes its training data under the Open Database License and the data's
contents under the Database Contents License. The `linrock/test80-2024` page does not state a
license.

Contains information from
[Leela Chess Zero training data, test80 2024, filtered (min-v2.v6)](https://huggingface.co/datasets/linrock/test80-2024),
which is made available here under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
