# Ayano

A UCI chess engine written from scratch in C++20.

Ayano combines bitboards, a modern alpha-beta search with aggressive pruning and an NNUE network of
its own, trained on public Leela Chess Zero data. Like Stockfish, it is a console program with no
board: a chess GUI drives it through the UCI protocol.

**It was written by an AI.** Claude, by Anthropic, programmed the engine, trained its networks and
measured its strength. Jonathan Garcia proposed the project and decided what to measure and publish.
The details are in [How it was made](#how-it-was-made).

**It is a preliminary version.** All its strength figures come from a single machine. It will become
1.0 once it has an external measurement and has been tested on other machines. Version 0.8.0 was
first published as 1.0, and its files keep that name.

## Features

- **NNUE evaluation** — `(768x8hm -> 1024)x2 -> 8`: 768 piece-square inputs per perspective,
  mirrored so that the king always stands on the queen side, in 8 king buckets; a 1024-neuron SCReLU
  hidden layer per perspective; and one output, chosen from 8 buckets by the pieces left on the
  board. Updates are incremental and lazy, with a per-thread refresh cache for when the king changes
  bucket or side, in 16-bit integers with AVX2, NEON or a portable fallback. The network is embedded
  in the executable.
- **Search** — principal variation search with iterative deepening, aspiration windows and
  quiescence search. Razoring, reverse futility pruning, null-move pruning with verification,
  internal iterative reductions and ProbCut; in the move loop, late-move pruning, futility, SEE and
  history pruning, and late-move reductions. Singular extensions with double, triple and negative
  variants, depth corrected in hindsight when the parent's reduction proves too large or too small,
  and detection of repetitions that can be forced in one move, with cuckoo tables.
- **Move ordering and history** — a staged move picker over pseudo-legal moves (hash move, good
  captures, refutations, then the rest) that checks legality only right before a move is played.
  Butterfly history split by whether the origin and destination squares are attacked, capture
  history, continuation history at 1, 2, 4 and 6 plies, pawn-structure history, killers and counter
  moves. Pawn, minor-piece, non-pawn and last-two-moves correction history adjusts the static
  evaluation; when it moves the evaluation a lot, reverse futility asks for a larger margin and
  reductions shrink.
- **Threads and transposition table** — Lazy SMP: every thread runs the same search and they share
  only a lockless transposition table, whose entries are checked with an XOR of key and data. At the
  end, the threads vote for the best move.
- **Time management** — a target per move that adjusts to the stability of the best move, and a hard
  limit that always keeps 30% of the clock and a fixed margin. Without increment, it also keeps a
  reserve for the end of the game. In Cute Chess, 0.11.0 did not lose on time in 48 games at 5 s or
  in 32 at 2 s per side without increment.
- **Play and analysis** — MultiPV, Skill Level from 0 to 20, pondering, a classical evaluation as a
  fallback, and networks loaded at runtime with `EvalFile`.
- **Tools and tests of its own** — a match runner with SPRT that stops on any crash, hang or illegal
  move, an SPSA tuner, a self-play data generator, a CPU trainer and a test-suite solver. Unit and
  property tests, also under AddressSanitizer, and perft exact on a suite of about 800 million
  nodes. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

The design, the search, the network and how each part is verified are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strength

Measured against engines from the [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) list of
31 October 2026, Ayano 0.11.0 plays at about **3666 Elo** (3636 to 3694). On that scale it cannot be
told apart from 0.10.0, at 3659 (3627 to 3689), although it beats it head to head by +44 ± 15 Elo.

CCRL has tested it too: on its [40/15 list](https://computerchess.org.uk/ccrl/4040/) of
18 December 2026, Ayano 0.11.0 is rated **3547 ± 22** after 393 games, in 69th place. That list uses
another scale, so the two figures cannot be compared directly.

The other figures are our own measurements, not CCRL ratings, all on an AMD Ryzen 5 5600 (6 cores,
12 threads). Elo figures carry their 95% error margin.

<details>
<summary>Games against engines from the CCRL list</summary>

100 games against each opponent at 120 s + 1 s, with one thread and 64 MB of hash per engine:

| Version | Opponent and its rating | Result | Difference | Implied rating |
|---|---|---|---|---|
| 0.11.0 | Clover 9.1, 3726 | +9 =60 −31 | −78 ± 43 | 3648 |
| 0.11.0 | Motor 0.9.0, 3694 | +15 =67 −18 | −10 ± 39 | 3684 |
| 0.10.0 | Clover 9.1, 3726 | +13 =56 −31 | −63 ± 45 | 3663 |
| 0.10.0 | Motor 0.9.0, 3694 | +14 =61 −25 | −38 ± 43 | 3656 |
| 0.9.1 | Carp 3.0.1, 3525 | +22 =45 −33 | −38 ± 51 | 3487 |
| 0.9.1 | Frozenight 6.0.0, 3361 | +52 =42 −6 | +173 ± 53 | 3534 |
| 0.9.1 | Mantissa 3.7.2, 3311 | +57 =33 −10 | +177 ± 60 | 3488 |

0.11.0 and 0.10.0 only played two opponents, both stronger than them, with the same openings, and
almost all of the 0.9.1 games were played while the machine was busy training. CCRL uses other
machines and another pool of opponents. For reference, Stockfish 19 with 8 threads is at 3803 on
that list.

0.9.1 comes out at about 3502 (3473 to 3535), so from 0.9.1 to 0.10.0 the gain is about +157 Elo.
From 0.10.0 to 0.11.0 it is +7, between −35 and +50: with 200 games per version, the margin of the
difference is about ±43. Head to head, at 5 s + 0.05 s, 0.11.0 wins by +44 ± 15 Elo, but a
difference between versions of the same engine does not carry over as is to this scale.

Earlier figures, such as 3275 for 0.9.0, use the `UCI_Elo` scale of limited Stockfish and cannot be
compared with these: the same network and search give 3502 here. More detail in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#strength-on-the-ccrl-blitz-scale).

</details>

<details>
<summary>Version against version</summary>

These figures compare versions of the engine itself, so they need not hold against other opponents.
Games at 5 s per side plus 0.05 s per move:

| Match | Games | Result |
|---|---|---|
| Ayano 0.11.0 vs 0.10.0 | 1000 | **+44 ± 15 Elo** |
| Ayano 0.10.0 vs 0.9.1 | 200 | **+189 ± 42 Elo** |
| Ayano 0.9.1 vs 0.9.0 | 200 | −12 ± 28 Elo, no measurable difference |
| Ayano 0.9.0 vs 0.8.0 | 1000 | **+113 ± 17 Elo** |
| gen3 network vs the classical evaluation, with its earlier tables | 160 | **+364 ± 71 Elo** |
| gen3 network vs gen2 network | 1000 | **+39 ± 16 Elo** |
| 4 threads vs 1 thread | 100 | **+151 ± 53 Elo** |

The last three rows predate gen4.

</details>

<details>
<summary>Speed, depth and test suites</summary>

| Measurement | Result |
|---|---|
| Speed with the network | 1.8 million nodes per second per thread, 5% less than 0.10.0 |
| Depth completed from the starting position | 26 in 5 seconds |
| Bratko-Kopec, 2 s and 2 threads | 21 of 24, in two runs |
| Perft | Exact on the whole suite, about 800 million nodes |

The 0.11 search does more work per node, so it is somewhat slower. The strength figures already
include that cost.

</details>

<details>
<summary>Testing in Cute Chess</summary>

0.9.1 came out of testing 0.9.0 in Cute Chess 1.5.1, the first external GUI it played in. It made no
illegal move and never hung, but it showed problems that earlier tests had missed:

| Test | 0.9.0 | 0.9.1 | 0.10.0 | 0.11.0 |
|---|---|---|---|---|
| Ran out of time at 5 s per side, no increment | 10 of 48 games | 0 of 48 | 0 of 48 | 0 of 48 |
| Ran out of time at 2 s per side, no increment | 9 of 32 | 0 of 32 | 0 of 32 | 0 of 32 |
| Illegal-move warnings in analysis lines | 202 in 338 games | 0 in 726 | 0 in 370 | 0 in 370 |

With the default options, from 0.9.1 on they did not run out of time with increment or with a
move-count control either. 0.9.1 did once in 48 games with `MultiPV` 3 at 3 s + 0.03 s. 0.10.0 and
0.11.0 did not in 38 games each, but that edge case has not been fixed. More detail in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#testing-in-cute-chess).

</details>

## Download

Windows and Linux executables are on the
[latest release](https://github.com/CloseNoJona/ayano/releases/latest), with SHA-256 checksums. The
network is built in, and they need nothing else. Pick one by CPU:

| File | CPU |
|---|---|
| `bmi2` | Most: Intel from 2013 on and AMD Ryzen 5000 or later |
| `avx2` | AMD Ryzen 1000 to 3000, where PEXT is slow |
| `portable` | Any x86-64 CPU, without AVX2. On Windows it searches about 7 times fewer nodes per second |

If the CPU does not support the chosen build, the engine warns at startup, or exits without a
message if the CPU lacks AVX as well. In both cases, use `portable`. The Windows executables are not
signed, so SmartScreen may warn when you open them.

To play against it, install a free GUI such as [Cute Chess](https://cutechess.com) or
[Arena](http://www.playwitharena.de), add the executable as a UCI engine and pick its strength with
**Skill Level**: 20 is the maximum and 0 the weakest. It has been tested in Cute Chess 1.5.1, but not
yet in Arena or other GUIs. It does not support Chess960.

## Building from source

On Windows you need Visual Studio Build Tools with the C++ tools:

```bat
scripts\build.cmd
```

The executable ends up in `build\release\ayano.exe`. If you have a `build` folder from a version
before 0.10.0, delete it first: it keeps the old network size and would build without an embedded
network.

| Build | Command | For |
|---|---|---|
| Normal | `scripts\build.cmd` | CPUs with AVX2 and BMI2 |
| AVX2 without PEXT | `scripts\build.cmd avx2` | AMD Ryzen 1000 to 3000, where PEXT is slow |
| Portable | `scripts\build.cmd portable` | CPUs without AVX2 |
| Faster | `scripts\build_pgo.cmd` | About 9% faster thanks to a real profile, in `build\pgo` |

On Linux, g++ and make are enough. The executable ends up in `ayano`:

```sh
make -j4
```

It accepts `ARCH=avx2` and `ARCH=portable`, the same builds as in the table, and `STATIC=1` for a
binary that works on other distributions. `make test` builds and runs the tests. It has been tested
with g++ 15 on WSL.

On 64-bit ARM Linux the command is the same, because `make` detects the processor. For Android 7 or
later, build on an x86-64 Linux PC with the [NDK](https://developer.android.com/ndk/downloads):

```sh
make -j4 ARCH=arm64 HOSTCXX=g++ EXE=ayano-android \
  CXX=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++ \
  LDFLAGS="-static-libstdc++ -Wl,-z,max-page-size=16384"
```

Each change is tested on GitHub's ARM64 machines, but not yet on a phone.

Tests, tools and network training are covered in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## UCI options

| Option | Type | Default | Description |
|---|---|---|---|
| `Hash` | spin, 1–65536 | 64 | Transposition table size, in MB |
| `Threads` | spin, 1–256 | 1 | Search threads |
| `MultiPV` | spin, 1–256 | 1 | Number of lines to analyze |
| `Skill Level` | spin, 0–20 | 20 | Playing strength |
| `Move Overhead` | spin, 0–5000 | 10 | Margin per move in ms, to absorb GUI delays |
| `Ponder` | check | false | Lets the GUI have the engine think on the opponent's time |
| `Use NNUE` | check | true | Uses the neural network; otherwise, the classical evaluation |
| `EvalFile` | string | | Loads a network from a file and clears the hash table |
| `Clear Hash` | button | | Clears the transposition table |

Without increment, `Move Overhead` also sets how much clock is kept for the end of the game.

Besides the UCI commands, it understands these:

| Command | What it does |
|---|---|
| `d` | Shows the board |
| `eval` | Static evaluation of the position |
| `perft <n>` | Counts the nodes down to depth `n` |
| `bench [n]` | Speed test on fixed positions |
| `wait` | Waits for `go` to finish, useful in scripts |

## <a id="cómo-se-hizo"></a>How it was made

Claude, by Anthropic, designed and programmed the engine with Claude Code, trained the networks,
measured its strength and wrote this documentation. Jonathan Garcia proposed the project, provided
the hardware and decided what to measure and publish.

The techniques are documented on the [Chess Programming Wiki](https://www.chessprogramming.org) and
in the open-source engine community. Up to 0.10.0, the engine was written without opening the code
of other engines. For the 0.10.0 network, third-party documentation was read: the READMEs of Coda and
other engines, Tcheran's `NET.md`, and the documentation, examples and part of the code of the bullet
trainer.

For 0.11, at Jonathan Garcia's suggestion, a Claude subagent read the search code of Reckless,
PlentyChess, Obsidian, Alexandria, Stormphrax, Viridithas, Caissa and Berserk, counted how many of
six other engines used each idea, and described the ideas in words. The new code was written from
those descriptions, without copying. Each idea was measured with games, its numbers were tuned here,
and its origin is cited in the code and in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#ideas-from-other-engines).

Up to 0.9.1, the networks learned only from the engine's own games. Those of 0.10.0 and 0.11 were
trained on Leela Chess Zero games, as described in [Credits](#credits).

<details>
<summary>Comparing the code with other engines</summary>

An AI can reproduce from memory what it saw in training, so the code was compared with
[scripts/similarity.py](scripts/similarity.py) against that of 15 engines: Stockfish 19, Alexandria,
Berserk, Caissa, Clover, Ethereal, Halogen, Koivisto, Obsidian, PlentyChess, Reckless, Seer,
Stormphrax, Viridithas and Weiss.

About 0.5% of the tokens match, in fragments of a few lines: basic definitions, such as the list of
squares, and common formulas, such as the aspiration window update. Among the number sequences, the
matches are those dictated by their purpose, such as the knight and king offsets, the published perft
values and the constants of SplitMix64, a public-domain generator. One design table matches as well:
the network's 8 king buckets are identical to Halogen's. They were written by reducing those of the
bullet example, without opening Halogen. The 0.11 ideas added no matches: the only new one is the
sequence 0, 4, 1, 5, 2, 6, 3, 7, the order of a pairwise sum. The tool looks for identical
sequences, so it would not detect copied logic that was rewritten. With Reckless and Viridithas,
which are written in Rust, only comparing the numbers is meaningful.

</details>

The name comes from Kiyotaka Ayanokoji, from *Classroom of the Elite*: he thinks many moves ahead and
was raised in isolation in the White Room, just like the first networks, which learned only from
their own games. During development the engine was called Enroque, Spanish for castling.

## Credits

Ayano builds on the work of many people, and we are grateful to all of them:

- **[bullet](https://github.com/jw1912/bullet)**, Jamie Whiting's NNUE trainer, trained the current
  networks. The trainer in [training](training) starts from its examples, under its MIT license.
- **[Leela Chess Zero](https://lczero.org)** played the games the current networks learned from.
  The T80 data of the embedded network comes from linrock, already converted and filtered; for the
  0.10.0 network, xu-shawn packaged the T91 data and Adam Twiss filtered it. The data was converted
  and filtered with Stockfish tools, but no Stockfish code or games are part of Ayano.
- **The [Chess Programming Wiki](https://www.chessprogramming.org)** documents many of the techniques
  the engine uses. The first training games were played with Ronald Friederich's PeSTO piece-square
  tables, published there. They are no longer in the code: `tune_pst` tuned the current ones from
  scratch with the engine's own games.
- **The engines we learned from**: the eight whose search was read for 0.11, listed in
  [How it was made](#how-it-was-made), and the six more that were checked for how many used each
  idea. Each idea is credited in the code, and
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#ideas-from-other-engines) names the engines behind
  it. For the 0.10.0 network, the READMEs of Coda and other engines and Tcheran's
  `NET.md` were read. The detection of repetitions that can be forced follows Marcel van
  Kervinck's cuckoo-table algorithm.
- **The opponents**: Mantissa, Frozenight, Carp and Motor were used only as opponents. Stockfish and
  Clover were opponents too and took part in the code comparison, and Stockfish analyzed the
  engine's games on Lichess.

## License

GPL-3.0 or later. See [LICENSE](LICENSE).

The embedded network was trained on data that requires this notice:

Contains information from
[Leela Chess Zero training data, test80 2024, filtered (min-v2.v6)](https://huggingface.co/datasets/linrock/test80-2024),
which is made available here under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
