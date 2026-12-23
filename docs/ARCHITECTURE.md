# Architecture of Ayano

Ayano is a UCI engine written from scratch in C++20. It uses the same techniques as modern top
engines: bitboards, alpha-beta search with aggressive pruning, and evaluation with an NNUE network.
The techniques are publicly described, especially on the
[Chess Programming Wiki](https://www.chessprogramming.org). The code was written by an AI: the
[README](../README.md#how-it-was-made) explains how it was made.

## Code map

| Folder | Contents |
|---|---|
| `src/core` | Types, bitboards, attack tables (PEXT or magics), Zobrist keys |
| `src/board` | Immutable position, FEN, move generation, SEE, perft |
| `src/eval` | Classical evaluation, used as a fallback and to bootstrap training |
| `src/nnue` | Neural network: AVX2 and NEON inference, accumulators, data format |
| `src/train` | CPU network trainer, used up to gen4 |
| `src/search` | Search, threads, transposition table, histories, time |
| `src/uci` | UCI protocol and benchmark |
| `tools` | `datagen`, `train`, `match`, `solve`, `netcheck`, `tune_pst`, `embed_net` |
| `scripts` | Building, self-play cycle, parameter tuning, code comparison |
| `training` | Recipe for the current network: trainer for bullet, conversion and calibration |
| `nets` | The network embedded in the executable |
| `tests` | Unit and property tests |

## Design decisions

### Immutable position (copy-make)

Making a move creates a new position; the original never changes. The search writes each position
on its stack, so there is no need to undo moves. Copying about 200 bytes per node costs little and
removes a whole class of state bugs. It also makes it trivial for each thread to work on its own.

### Pseudo-legal moves and staged generation

The generator produces pseudo-legal moves in stages: captures first, then quiet moves. `MovePicker`
yields the hash move, the good captures, the refutations and finally the rest. If an early move
produces a cutoff, the rest are not even generated. Legality is checked right before a move is
played, using the pins that each position has already computed.

### Lockless transposition table

Each entry is two atomic 64-bit integers: the data and `key XOR data`. If two threads write at once
and a read mixes halves, the check fails and the entry is ignored. The `relaxed` operations compile
to ordinary instructions, so there is no cost, and there is no data race either as far as the
standard is concerned.

### Lazy SMP

All threads run the same iterative search and share only the transposition table. When they finish,
they vote for the best move by depth and score. With a real clock, 4 threads beat 1 thread by
+151 ± 53 Elo.

On Linux and Android each search thread asks for an 8 MB stack. By default musl gives 128 KB and
Android a bit less than 1 MB. With a limit of 128 KB, the engine crashed in endgames.

### Time management on a low clock

Each move has a target, which adjusts to how stable the best move is, and a hard limit that the
search checks every 1024 nodes. Even so, the system can delay a thread: an overrun of 16 ms past the
limit was measured, almost one Windows timer tick (15.6 ms), with only 86 ms on the clock. That is
why the hard limit always keeps 30% of the clock and a fixed margin. Losing a game on time costs
much more than thinking a little less.

| Minimum clock margin at each time control | Before | After |
|---|---|---|
| 1 s + 0.01 s | 13 ms | 29 ms |
| 5 s + 0.05 s | 10 ms | 47 ms |

The change costs no strength: +5 ± 15 Elo against the previous version at 1 s + 0.01 s, where it
acts the most. Before it, one game out of 200 ended with an anomaly whose cause was not recorded; it
did not happen again in the next 3800, and `match` now records the full context of each one.

Without increment, something more is needed. Handing out a fraction of the clock move after move
brings it close to zero, and every move costs a few milliseconds even without thinking, because of
GUI and system delays. So, if the increment does not cover `Move Overhead`, the difference
multiplied by 50 moves is kept in reserve: 500 ms with the default values. The reserve does not go
beyond 500 ms or half the clock, whichever is greater, so that a large margin does not leave the
whole game without thinking time. With an increment that covers `Move Overhead`, or with a
set number of moves per time control, there is no reserve.

With less than 100 ms for the move, the engine only sends the final result. In a simple position it
completes dozens of iterations in a few milliseconds, and the GUI can take longer to read those
lines than the engine takes to write them: that delay is deducted from the engine's clock. In a
detailed Cute Chess log, with `MultiPV` 3, reading lagged about 60 ms behind the engine.

## Search

Every node follows the same path, split into small functions in `src/search/search.cpp`:

1. **Entry** (`enter_node`): draws by repetition, the 50-move rule, insufficient material, mate
   distance pruning. It also recognizes a repetition that can be forced with a single move, before
   that move is played (`has_upcoming_repetition`).
2. **Hash table** (`probe_tt`): an immediate cutoff if the entry is deep enough.
3. **Static evaluation** (`compute_static_eval`): network or classical evaluation, adjusted with the
   correction history. If the parent reduced this node and the evaluation says the reduction was too
   large or too small, the depth is corrected by one ply (`adjust_depth_in_hindsight`).
4. **Early pruning** (`forward_prune`, `probcut`): razoring, reverse futility, null move with
   verification, internal reduction and ProbCut.
5. **Move loop** (`move_loop`): move-count, futility, SEE and history pruning; singular, double,
   triple and negative extensions; late-move reductions (LMR) with re-search; null window (PVS).
6. **Exit** (`finish_node`): updates the histories, the hash table and the correction history.
   Outside the principal variation, a cutoff score is pulled toward beta before it is stored.

Quiescence search (`qsearch`) resolves pending captures so that the evaluation is applied only to
quiet positions.

Histories: butterfly (from-to) split by whether the origin and destination squares are attacked,
captures, continuation at 1, 2, 4 and 6 plies, pawn structure, killer moves, counter moves, and
evaluation correction by pawns, minor pieces, non-pawn pieces and the last two moves.

When the correction moves the evaluation a lot, the search trusts the evaluation less: reverse
futility asks for a larger margin and reductions shrink.

### Ideas from other engines

For 0.11, a subagent read the search code of Reckless, PlentyChess, Obsidian, Alexandria,
Stormphrax, Viridithas, Caissa and Berserk, counted how many of six other engines used each idea,
and described the ideas in words. The code was written from those descriptions, without copying
theirs, and the numbers were tuned here. Each batch was measured at 40,000 nodes per move against
the search without it, with the previously accepted batches already included, and an SPRT with
hypotheses of 0 and 5 Elo:

| Batch | Ideas | Games | Elo | Decision |
|---|---|---|---|---|
| 1 | Correction by the last two moves and depth corrected in hindsight | 6000 | +6.6 ± 6.6 | Accepted |
| 2 | History update with one extra ply of depth after a clear cutoff, cutoffs pulled toward beta, evasions in quiescence and caution with large corrections | 8000 | +4.0 ± 5.8 | Accepted |
| A | History split by attacked squares and repetitions that can be forced | 1657 | **+25.8 ± 12.4** | Accepted |
| B | Five tweaks to the hash table, the null move, internal reduction, extensions and aspiration | 1844 | −19.8 ± 12.1 | Rejected |
| C | Hash table replacement and singular margin | 3560 | +2.3 ± 8.4 | Discarded |
| Scaling | Evaluation scaled by material | 7492 | −2.7 ± 5.8 | Rejected |

Batches 1 and 2 did not reach the SPRT threshold, but they were leaning positive and were accepted
provisionally: the complete version was measured afterwards against 0.10.0. C did not reach it
either, and it was discarded because it proved nothing and complicated the code. Material scaling,
which 10 of the 14 use, ended the SPRT on the 0 side: here it brings no gain. Batches B and C and
the scaling were removed. Adding up the results exaggerates the gain: measured together, with the
parameters of the new tuning and the 0.10.0 network on both sides, they beat 0.10.0 by
+33.7 ± 9.4 Elo in 3000 games, against about +48 from the sum. The final version, with a clock, is
in [Strength of 0.11](#strength-of-011).

Where each idea comes from. "The 14" are the engines that were studied, not counting Stockfish:

- **Correction by the last two moves** (`stats.cpp`): 11 of the 14, among them Obsidian, Reckless,
  PlentyChess, Alexandria, Stormphrax, Viridithas and Berserk.
- **Depth corrected in hindsight** (`adjust_depth_in_hindsight`): Reckless, Stormphrax, Viridithas,
  Berserk, Alexandria and PlentyChess.
- **History update with one extra ply of depth after a clear cutoff** (`update_cutoff_stats`):
  seven of the eight that were read in depth.
- **Cutoff pulled toward beta when the node exits** (`finish_node`): Stormphrax, Viridithas,
  Caissa, PlentyChess and Halogen.
- **In quiescence, no more quiet evasions after one that does not lose, and cutoff pulled toward
  beta** (`qsearch.cpp`): Obsidian, PlentyChess and Alexandria.
- **Caution with large corrections**, in reverse futility and in reductions: Obsidian, Stormphrax,
  Viridithas and PlentyChess.
- **History split by attacked squares** (`history.h`): 8 of the 14, among them Reckless,
  PlentyChess, Stormphrax, Viridithas, Berserk, Caissa, Clover and Halogen.
- **Repetitions that can be forced** (`cuckoo.cpp`, `has_upcoming_repetition`): 12 of the 14. The
  algorithm is Marcel van Kervinck's: a cuckoo table with the 3668 reversible piece moves.
- **Material scaling** (`Worker::evaluate`): 10 of the 14, among them Obsidian, Alexandria and
  Reckless.
- **Batch B:** hash table cutoffs depending on the node type (Obsidian, Alexandria, Stormphrax,
  Berserk, Reckless and Ethereal) and four points where, as the study pointed out, Ayano differed
  from several engines: null move only at cut nodes, internal reduction also with shallow entries,
  no check extension in the principal variation, and a three-ply cap on aspiration fail-highs.
- **Batch C:** replacing an entry from an earlier search even if it is deeper (Reckless and
  Stormphrax), and a double singular margin at nodes that were in the principal variation.

### Parameter tuning

The search's numbers are in `src/search/params.h`. Those with room to move, 35 at first and 39 in
0.11, were tuned with SPSA ([scripts/spsa.py](../scripts/spsa.py)): in each iteration, two copies of
the engine play with the parameters shifted in opposite directions, and the values move toward the
one that wins. The run was 2500 iterations of 8 games at 30,000 nodes per move, with the gen3
network.

SPSA moves the parameters even when there is nothing to gain, so only what was measured afterwards
counts, in separate matches with other openings. The network is gen3 on both sides:

| Nodes per move | Games | Result | Elo |
|---|---|---|---|
| 30,000, as in the tuning | 1000 | +351 =367 −282 | +24 ± 17 |
| 200,000 | 600 | +181 =303 −116 | +38 ± 20 |

The largest changes prune quiet moves more (`kFutilityBase` drops from 95 to 73), captures less
(`kCaptureFutilityPerDepth` rises from 190 to 232), and in the histories penalize more the moves that
did not cause a cutoff (`kHistoryMalusScale` rises from 200 to 252). None reached its bounds.

For 0.11 it was repeated with the b1 network and the 0.10.0 search: another 2500 iterations of 8
games at 30,000 nodes, in 4 h 37 min. Against the previous values, at 40,000 nodes, the new ones win
by +1321 =1859 −1171, **+12.0 ± 7.8 Elo** in 4351 games. 34 values changed, almost all by less than
10%. The largest: `kHistoryMalusMax` drops from 1255 to 790, `kFutilityBase` from 73 to 62,
`kRfpMargin` from 74 to 64 and `kLmrBase` from 76 to 68, and `kHistoryBonusMax` rises from 1746 to
1992.

At the end of 0.11 it was repeated on the final code, with the new ideas and the c1 network: 2000
iterations of 8 games at 30,000 nodes with 39 parameters, in 3 h 6 min. Against the values from the
previous round, at 40,000 nodes, the new ones win by +1882 =2896 −1725, **+8.4 ± 6.3 Elo** in 6503
games. 34 values changed, almost all by less than 10%. The largest:
`kCorrectionContinuationWeight` drops from 64 to 50, `kHistoryMalusOffset` from 84 to 69 and
`kHistoryBoostMargin` from 90 to 77, and `kCaptureFutilityBase` rises from 208 to 232.

Each new network is calibrated so that its evaluations measure like those of the previous one,
because the pruning margins were tuned with those: see [NNUE network](#nnue-network).

## NNUE network

```
768 inputs per perspective (piece x square, mirrored), in 8 buckets by its own king
   -> hidden layer of 1024 neurons with SCReLU, one per perspective
   -> 2048 values -> 1 output, chosen from 8 buckets by the pieces left
```

* **Two perspectives:** the network sees the board from each side, always with its own side at the
  bottom. The first half of the output corresponds to the side to move.
* **Horizontal mirroring:** if a perspective's king is on files e-h, its board is mirrored. The
  network only learns positions with the king on the queenside, and needs less data to generalize.
* **King buckets:** each perspective uses different weights depending on where its king is. There
  are eight, and they are finer where the king spends most of the game: one for each square of the
  first rank, two on the second, one for the third and fourth ranks, and another for the rest. In
  training, a set of weights common to all buckets shares out what does not depend on the king;
  when the network is saved, it is added to each bucket, so the engine does not see it.
* **Incremental updates:** a move changes two to four inputs, so the hidden layer is updated by
  adding and subtracting rows. The computation is lazy: it is only done for nodes that are actually
  evaluated, starting from the nearest ancestor already computed.
* **Refresh cache:** if the king changes bucket or flank, all the inputs of that perspective change.
  Each thread keeps the last sum seen for each perspective, bucket and flank, with its pieces, and
  only corrects the ones that differ.
* **Quantization:** 16-bit integers with scales 255 and 64. The product `x * w` fits in 16 bits,
  which allows computing `x² * w` with `_mm256_madd_epi16`. On ARM64, NEON squares `x` first:
  `x² - 2^15` fits in a signed 16-bit integer, and the missing part, 2^15 times the sum of the
  weights, is added at the end. The final sum is done in 64 bits, because with extreme weights,
  which the format allows, it does not fit in 32.
* **Per-network scale:** each network file stores the centipawns per output unit. The search's
  pruning margins were tuned with gen3, so each new network is calibrated so that its evaluations
  measure similarly. The current one, c1, uses 144: against b1, on 702 positions, the slope gives
  141, the deviation gives 144 and the correlation is 0.980. b1 used 155 (145 and 163 against gen4,
  with a correlation of 0.915). Whether another value performs better has not been measured with
  games.

Loading another network with `EvalFile` clears the hash table and the corrections, because what was
learned with one network does not apply to another. The engine also loads networks with a deeper
head: see [Deep head](#deep-head-experimental).

## How the network is trained

The current network is trained on a GPU with Leela Chess Zero data. Up to 0.9.1, the networks, gen0
to gen4, learned only from the engine's own games. The switch to external data came because 10
games on Lichess, analyzed with Stockfish, pointed to the evaluation's judgment as the limit, and
this machine generates about 115 million positions a day, far from the 3 billion in that data.

### Current network, with Leela data

The full recipe is in [training/README.md](../training/README.md).

- **Data for c1, the current network:** Leela Chess Zero's T80 test run, January 2024, in
  [`linrock/test80-2024`](https://huggingface.co/datasets/linrock/test80-2024), already converted to
  binpack and filtered (`min-v2.v6`): a 9.2 GB file.
- **Data for b1, the 0.10.0 network:** Leela Chess Zero's T91 cycle, from January to May 2026.
  xu-shawn packaged it in binpack format, and Adam Twiss minimized and filtered it with linrock's
  Stockfish fork, in
  [`adamtwiss/t91-binpacks-filtered`](https://huggingface.co/datasets/adamtwiss/t91-binpacks-filtered):
  4.44 billion positions, 3.08 billion of them trainable. Its author warns that, in their tests, this
  data gave networks about 100 Elo weaker than the same amount of T80 data. Here, with the same
  recipe, c1 beat b1 by about 26 Elo.
- **Trainer:** [bullet](https://github.com/jw1912/bullet), on a 12 GB NVIDIA RTX 3060. The 320
  superbatches took 6 h 40 min for b1 and 7 h 6 min for c1, at 1.2 or 1.3 million positions per
  second.
- **Target:** a blend of the data's evaluation and the game result, with a result weight that rises
  from 0.2 to 0.4. No other blend has been tried with this data.

| Network | Data | Superbatches | Result |
|---|---|---|---|
| a1 | T91, three months | 40 | Against 0.9.1 at 5 s + 0.05 s: +102 =69 −29, +133 ± 40 |
| b1 | T91, five months | 320 | Against 0.9.1 at 5 s + 0.05 s: +116 =67 −17, +189 ± 42 |
| c1, the current one | T80, January 2024 | 320 | Against b1 at 40,000 nodes: +584 =735 −453, +25.7 ± 12.4 |

Head to head at 5 s + 0.05 s, b1 beats a1 by +60 =116 −24, +63 ± 31 Elo, in two batches of 120 and
80 games because of a power cut. Neither was built with PGO for these matches. c1 and b1 played each
other with the 0.11 search and the same parameters, at an equal number of nodes: they have the same
architecture and the same speed.

In the first generations, with far fewer positions, 1024 neurons did not beat 512. Now, the
combination of architecture and data beats 0.9.1 despite searching 16% fewer nodes per second.
Architecture and data were not measured separately.

### Deep head (experimental)

The engine also reads networks with a deeper head, in the ENQ3 format. The hidden layer is
multiplied in pairs, neuron i by neuron i + 512, both clipped, and in each output bucket layers of
16, 32 and 1 neurons follow. The first uses 8-bit weights and only goes through the groups of 4
inputs that have some nonzero value; the other two are in floating point, without implicit FMA, so
that they give the same result on every CPU. On ARM64 this head runs on the portable code: only the
linear head, which the embedded network uses, has a NEON version. It follows the idea of bullet's
`4_multi_layer` example. In Tcheran, a head like this gained about 16 Elo (`NET.md`).

The first one, d1, was trained on T80 from January and February 2024: 320 superbatches in
7 h 47 min. Against c1, its scale comes out at 135 by slope and 152 by deviation, with a
correlation of 0.903, and 152 was used. It searches 81% of c1's nodes per second, so at equal time
it plays with 32,270 nodes for every 40,000:

| d1 vs c1, both with the 0.11 search | Games | Result | Elo |
|---|---|---|---|
| At an equal number of nodes, 40,000 | 1200 | +369 =540 −291 | +22.6 ± 14.6 |
| At equal time | 1521 | +362 =697 −462 | −22.9 ± 12.9 |

The network is better, but at this time control its slowness costs more than it gains, so the
embedded one is still c1. A better evaluation matters more the deeper the search, and with more
time d1 could draw level or pull ahead; this has not been measured. The recipe is in
[training/README.md](../training/README.md#deep-head-experimental).

### Earlier generations, from self-play

```
classical evaluation -> games against itself -> network 1 -> more games -> network 2 -> ...
```

1. `datagen` plays games from random openings with a node limit and saves the quiet positions
   together with the search evaluation and the final result.
2. `train` fits the network to predict `sigmoid(eval / K)`. It uses Adam and several threads: the
   sparse input makes the CPU enough for the architecture of the time, with 768 inputs and 512
   neurons.
3. `match` checks with games that the new network is stronger than the previous one.

Each generation plays better than the previous one, so it produces better data. These networks are
kept in the [v0.9.1](https://github.com/CloseNoJona/ayano/tree/v0.9.1/nets) tag, because the
current engine no longer loads them.

| Network | New positions | Total positions | Against the previous one, at 10,000 nodes | Against the previous one, at 5 s + 0.05 s |
|---|---|---|---|---|
| gen1 | 5.1 million | 7.9 million | +126 ± 31 | Not measured |
| gen2 | 9.7 million | 17.6 million | +75 ± 29 | +111 ± 16 |
| gen3 | 6.1 million | 23.7 million | +30 ± 29 | +39 ± 16 |
| gen4 | 19.2 million | 42.9 million | +85 ± 19 | Not measured on its own |

gen2's advantage over gen1 grows with thinking time: +75 ± 29 at 10,000 nodes, +90 ± 17 at
1 s + 0.01 s and +111 ± 16 at 5 s + 0.05 s. A better evaluation matters more the deeper the search,
so fast tests underestimate it.

gen3 gains less than gen2 did. It also contributed fewer new positions, but how much that weighed
has not been measured. At 10,000 nodes its advantage barely exceeds the margin of error; it was the
1000 games with a clock that confirmed it. Against Stockfish that advantage does not show: see
[Strength against limited Stockfish](#strength-against-limited-stockfish).

gen4 takes a much bigger step: with the same search on both sides it beats gen3 by +85 ± 19 at
10,000 nodes and by +87 ± 17 at 100,000. It is the generation that contributed the most positions,
which suggests that data was the bottleneck, although this has not been isolated: it also learned
from games of a better network. With a clock only the combination was measured: gen4 with the tuned
search beats gen3 with the previous search by +113 ± 17 at 5 s + 0.05 s, with +456 =401 −143 in
1000 games. Unlike what happened with gen3, this gain also shows against Stockfish: see
[Strength against limited Stockfish](#strength-against-limited-stockfish).

### What was measured when training on self-play

Each decision was made by playing games, not by looking at the training loss. The figures come from
games at an equal number of nodes, with a 95% error margin, unless stated otherwise. They hold for
those networks and that data: they have not been repeated with the current network.

| Question | Result | Decision |
|---|---|---|
| Blend the game result into the target? | Without blending, +142 ± 54 against the classical evaluation; with 40% blending, −150 ± 56 | Do not blend |
| Was there too little data? | With half the data, −166 ± 58 against −150: almost the same | It was not the cause |
| Which scale K? | K=140 beats K=400 by +47 ± 41; K=100 and K=200 are indistinguishable from K=140 | K=200 |
| Blend the result with a calibrated K? | −61 ± 43 against K=400 without blending, about −108 relative to K=140 without blending | Do not blend |
| How many neurons? | 256: −23 ± 38. 1024: −22 ± 38 and 25% slower | 512 |
| Also use data from earlier generations? | +126 ± 31 with all of it, +113 ± 32 with only the new data | Use all of it |
| Blend 25% of the result with K=140, now with more data? | −3.5 ± 18 against gen3 with 23.7 million positions, at 30,000 nodes; −2 ± 17 against no blending with 42.9 million, at 100,000 | Do not blend: it no longer hurts, but it does not help either |

The first network blended in the result and lost by 150 Elo despite having a low loss. There are
two causes. The first is scale: in these games a 250 cp advantage wins 85% of the time, while
`sigmoid(x / 400)` predicts 65%, so blending inflated the evaluations and the pruning margins
stopped making sense. The second is quantity: a few million positions come from a few tens of
thousands of games, and all the positions of one game share a single result, so the network
memorizes noise. With 42.9 million positions, blending no longer hurts, but it does not pay off
yet.

## Classical evaluation

It combines material, piece-square tables, pawn structure, mobility, king safety and an
interpolation between middlegame and endgame. It is only used when there is no network, and it
served to bootstrap training. It is never mixed with the network: each position is evaluated with
one or the other.

Its material and piece-square tables are generated by `tools/tune_pst`. It starts from scratch and
fits a logistic regression so that the evaluation predicts the search score, with 2 million
positions from gen2 and gen3. They replaced PeSTO's tables, with which the first training games were
played.

| Tables | Validation prediction error | Games at 20,000 nodes |
|---|---|---|
| PeSTO | 0.00996 | Baseline |
| `tune_pst` | 0.00973 | +244 =115 −241: +2 ± 25 Elo |

They predict slightly better and play the same. The `bench` signature does not change, because the
search uses the network.

## How it is verified

| Check | What it guarantees |
|---|---|
| Perft against published values | Exact rules: castling, en passant, promotion, pins |
| Incremental hash against hash from scratch | Keys do not drift out of sync |
| `gives_check` against the resulting position | Check detection is exact |
| Incremental accumulator against recomputation | The network evaluates the same by any path |
| Linear head against a direct computation | The AVX2, NEON and portable code give the exact result |
| Gradient against finite differences | Backpropagation is correct |
| Quantized network against floating-point network | Quantization does not alter the formula |
| `training/convert_net.py` and `convert_deep_net.py` against the engine | A separate evaluation, following the trainer's rules, gives the same as the engine |
| AddressSanitizer build | No invalid memory accesses |
| `AYANO_VERIFY_NNUE` build | The network does not drift out of sync during a real search |
| Portable build | The path without AVX2 or PEXT is correct too |
| `bench` | A signature that detects unintended changes in the search |
| `bench` on each build variant | Release, portable, AVX2 without PEXT and PGO search the same nodes |
| g++ build on Linux | Its three variants pass the tests and search the same nodes as with MSVC |
| ThreadSanitizer build on Linux | No data races between search threads |
| ARM64 workflow on GitHub | Linux with glibc and musl, and Android's C library, pass the tests and search the same nodes as x86-64 |
| `scripts/similarity.py` against 15 engines | Only fragments of a few lines match, 0.5% of the tokens |
| `match` with SPRT | Each improvement is confirmed by playing, not by intuition |
| `match` against engines from the CCRL Blitz list | Places the engine on an external scale |
| `match` against limited Stockfish | Compares the versions up to 0.9.0 against a fixed yardstick |
| Cute Chess against limited Stockfish | The protocol, the clock and the PVs work in an external tournament manager |

### Testing in Cute Chess

Up to 0.9.0, the engine had only played with `match`. Cute Chess 1.5.1 tested it with increment,
with 40 moves per time control, with fixed time per move, by depth and by nodes, from FEN positions,
with four threads, pondering on the opponent's time and with the three Windows builds. The opponent
was limited Stockfish 19. The time controls are very fast on purpose: what matters here is bugs, not
strength.

0.9.0 played 342 games without a single illegal move, hang or disconnection, in the graphical
interface too, but three bugs showed up:

- **It lost on time without increment.** No published measurement used that time control. The
  cause and the fix are in [Time management on a low clock](#time-management-on-a-low-clock).
- **It sent illegal moves in the PVs.** If the null window returns a value greater than or equal to
  beta at a PV node, the search is not repeated, and the line inherited leftovers from another
  variation. It happened almost always after a mate, because mate distance pruning lowers beta. It
  only affected what is displayed, not the move chosen. `match` does not validate PVs; Cute Chess
  does.
- **It did not accept `debug` or `register`.** They are UCI commands, and it replied with a
  harmless error.

0.9.1 fixes them. The tests were repeated with it, in 726 games:

| Test | 0.9.0 | 0.9.1 |
|---|---|---|
| Ran out of time at 5 s per side, no increment | 10 of 48 games | 0 of 48 |
| Ran out of time at 2 s per side, no increment | 9 of 32 | 0 of 32 |
| Ran out of time at 1 s and at 30 s per side, no increment | not measured | 0 of 56 |
| Illegal PV warnings | 202 in 338 games | 0 in 726 |

These games without increment were played without Cute Chess's detailed log, because that log
delays reading and uses up the engines' clock. In the 136 games of 0.9.1, Stockfish ran out of time
13 times.

Against 0.9.0 built the same way, at 5 s + 0.05 s it scores +31 =131 −38 in 200 games,
−12 ± 28 Elo: no appreciable difference, as expected. At 10 s without increment it scores
+27 =57 −16 in 100 games, +38 ± 45 Elo. There, 0.9.0 ran out of time 13 times and 0.9.1 never did.

One case remains unresolved: with `MultiPV` 3 at 3 s + 0.03 s, 0.9.1 ran out of time once in 48
games, in a draw after 185 moves. Without a GUI, the engine replies in 1.4 ms with 15 ms on the
clock, so the delay seems to come from outside; it has not been isolated. The graphical interface
was only tested with 0.9.0, and Arena and other GUIs remain untested.

0.10.0 changes the network and the accumulator updates, so the battery was repeated, without the
graphical interface: 370 games with increment, without it, with a set number of moves per time
control, with fixed time, depth and nodes, from FEN positions, with four threads, pondering on the
opponent's time and with the three Windows builds. There were no illegal moves, hangs or illegal PV
warnings, and it did not run out of time in any of them. In the 136 without increment, at 1, 2, 5
and 30 s per side, Stockfish ran out 4 times. With `MultiPV` 3 at 3 s + 0.03 s it played 38 games
without running out, but that case has not been fixed and may happen again.

0.11.0 changes the search, so the same battery was repeated: 370 games without illegal moves, hangs
or illegal PV warnings, and without running out of time in any of them, not even in the 38 with
`MultiPV` 3. In the 136 without increment, Stockfish ran out 6 times. On three moves, Cute Chess
recorded much more time than the engine says it thought, such as 88 ms against 32. Measured
separately, with 70 ms on the clock and a 30 ms increment, 0.11.0 and 0.10.0 reply within 33 ms at
most and send the move within 1 ms of their last report: the rest is GUI delay with its detailed
log.

### Strength of 0.11

Against the published 0.10.0 executable, both built with PGO, at 5 s + 0.05 s, with 64 MB of hash
and five games at a time with nothing else running on the machine, 0.11.0 wins by +294 =539 −167,
**+44.4 ± 14.6 Elo** in 1000 games. None was lost on time; the minimum clock margin was 46 ms.
Against the opponents from the CCRL list, however, it cannot be told apart from 0.10.0: 3666
against 3659, a difference of +7, between −35 and +50. The details are in
[Strength on the CCRL Blitz scale](#strength-on-the-ccrl-blitz-scale).

| Change | Against | Time control | Games | Elo |
|---|---|---|---|---|
| c1 network | b1, with the 0.11 search | 40,000 nodes | 1772 | +25.7 ± 12.4 |
| Ideas from other engines and first tuning | 0.10.0, both with b1 | 40,000 nodes | 3000 | +33.7 ± 9.4 |
| Second tuning | The first one, both with c1 | 40,000 nodes | 6503 | +8.4 ± 6.3 |
| Final version | Published 0.10.0 | 5 s + 0.05 s | 1000 | **+44.4 ± 14.6** |

The fixed-node tests add up to about +68, and the final version gains +44 with a clock. Adding up
exaggerates, as already happened with the idea batches, and 0.11.0 searches 5% fewer nodes per
second: 1.80 million against 1.90 with `bench 18`, because the new search does more work at each
node.

### Strength on the CCRL Blitz scale

Since 0.10.0, the yardstick is the [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) list of
31 October 2026. The engines played at 120 s + 1 s, with one thread and 64 MB of hash, from random
8-ply openings. `match` adjudicates a game as won at 900 cp for 8 plies, and as a draw at less than
6 cp for 12 plies, from ply 80 on.

| Version | Opponent | Opponent's rating | Games | Result | Difference | Implied rating |
|---|---|---|---|---|---|---|
| 0.11.0 | Clover 9.1 | 3726 | 100 | +9 =60 −31 | −78 ± 43 | 3648 |
| 0.11.0 | Motor 0.9.0 | 3694 | 100 | +15 =67 −18 | −10 ± 39 | 3684 |
| 0.10.0 | Clover 9.1 | 3726 | 100 | +13 =56 −31 | −63 ± 45 | 3663 |
| 0.10.0 | Motor 0.9.0 | 3694 | 100 | +14 =61 −25 | −38 ± 43 | 3656 |
| 0.9.1 | Carp 3.0.1 | 3525 | 100 | +22 =45 −33 | −38 ± 51 | 3487 |
| 0.9.1 | Frozenight 6.0.0 | 3361 | 100 | +52 =42 −6 | +173 ± 53 | 3534 |
| 0.9.1 | Mantissa 3.7.2 | 3311 | 100 | +57 =33 −10 | +177 ± 60 | 3488 |

A maximum-likelihood fit, with draws as half a point, finds the rating that best explains each
version's results. The 95% interval comes from resampling the games:

| Version | Estimated rating | 95% interval | Chi-squared |
|---|---|---|---|
| 0.11.0 | **3666** | 3636 to 3694 | 1.45 with 1 degree of freedom |
| 0.10.0 | **3659** | 3627 to 3689 | 0.05 with 1 degree of freedom |
| 0.9.1 | **3502** | 3473 to 3535 | 2.09 with 2 degrees of freedom |

A single rating explains each version's opponents well. From 0.9.1 to 0.10.0, the difference, about
+157, agrees with the head-to-head match at 5 s + 0.05 s: +116 =67 −17, +189 ± 42 Elo in 200 games.

From 0.10.0 to 0.11.0 the difference is +7, between −35 and +50, resampling each batch separately.
The two versions played the same openings: 0.11.0 goes up against Motor, from 44.5% to 48.5%, and
down against Clover, from 41.0% to 39.0%. With 200 games per version, the margin of the difference
is around ±43 points, so this measurement neither confirms nor rules out a gain like the
head-to-head one, +44.4 ± 14.6. Bringing it down to ±20 would take about 800 games per version.

Not all the games were played under the same conditions:

- **0.9.1** played two games at a time, almost always while the b1 network was being trained and
  another batch of two games was being played. Only the last 40 against Carp were played with
  nothing else running, five at a time.
- **The Carp games** are two batches, of 60 and 40 games, with different openings: a power cut
  interrupted the first. The 60 already recorded were kept.
- **0.10.0** played five games at a time, with nothing else running, on the six cores. It did so
  with a build from before three fixes that do not change its play: the `bench` signature is the
  same.
- **0.11.0** played the same way, five games at a time and with nothing else running, with the
  published `bmi2` executable and the same opening seeds as 0.10.0.

No game was lost on time. The minimum clock margin was 451 ms in the 640 games that recorded it:
the 60 interrupted by the power cut never got to save it.

0.9.0, with the same network and the same search as 0.9.1, came out at 3275 against limited
Stockfish. They are different scales: that figure is in `UCI_Elo` and these are in CCRL Blitz, so
the 227-point difference is not strength. Each scale is only useful for comparing versions measured
with it.

### Strength against limited Stockfish

Up to 0.9.0, the yardstick was limited Stockfish 19: its documentation calibrates `UCI_Elo` at
120 s + 1 s and anchors it to CCRL 40/4. The networks played against several levels, with random
8-ply openings and one million nodes per move for each engine. Limiting by nodes makes the result
independent of the load on the machine.

| Opponent | gen4 with the tuned search | gen3 | gen2 |
|---|---|---|---|
| `UCI_Elo` 2800 | Not measured | Not measured | +32 =5 −3 |
| `UCI_Elo` 3000, first batch | +53 =18 −29 | +40 =28 −32 | +22 =10 −8 |
| `UCI_Elo` 3000, second batch | +42 =38 −20 | +37 =29 −34 | +35 =33 −32 |
| `UCI_Elo` 3190 | +16 =38 −46 | +6 =38 −56 | +13 =31 −56 |
| **Estimated Elo** | **3082** (3050 to 3115) | **3014** (2981 to 3047) | **3045** (3010 to 3080) |

A maximum-likelihood fit, with draws as half a point, finds the Elo that best explains each
network's results. The 95% interval comes from resampling the games. The two levels agree:
separately they give 3081 and 3082 for gen4, and 3019 and 2999 for gen3.

gen4 with the tuned search is +68 Elo ahead of gen3 with the previous search, from +21 to +115, and
only 0.3% of the resamples show no improvement. It repeated gen3's openings and scored more in all
three matches: from 25% to 35% against the 3190 level, and from 54% and 51.5% to 62% and 61%
against 3000. The margin treats the two samples as independent, so it is somewhat wider than the
real one. The figure is for the combination: the network and the search were not measured
separately against Stockfish.

gen3 beats gen2 by +39 ± 16 head to head, but against Stockfish that gain does not show: the
difference is −31 ± 48. When the two played at the same time, in the second batch and with the same
openings, both scored 51.5%. That data is not enough to say that gen2 was better, so gen3 stayed
embedded until gen4. One possible explanation is that gen3 learned from gen2's games and can beat
it without gaining as much against a different engine, but this has not been shown. That is why
each new network should also be measured against an external opponent.

Short batches are misleading. The first measurement of gen2 gave 3068, with 67.5% in 40 games
against the 3000 level. When it was repeated with 100 games, that percentage dropped to 51.5%.

### Limited Stockfish at 120 s + 1 s

0.9.0 and 0.8.0 also played with a clock, at the calibration time control. Each engine had one
thread and 64 MB of hash, the two versions played the same openings, and five games were played at
a time on the six cores. No game was lost on time; the minimum clock margin was 246 ms in both
cases. A per-minute log shows that the engines had their five cores until the last games, while
everything else on the machine took little more than one core with 0.9.0 and about two with 0.8.0.

| Version | Opponent | Games | Result | Implied Elo | Change from fixed nodes |
|---|---|---|---|---|---|
| 0.9.0 | `UCI_Elo` 3000 | 40 | +30 =7 −3 | 3285 (3179 to 3436) | +203 (+89 to +365) |
| 0.9.0 | `UCI_Elo` 3190 | 40 | +13 =23 −4 | 3270 (3199 to 3348) | +187 (+100 to +280) |
| 0.8.0 | `UCI_Elo` 3000 | 40 | +31 =7 −2 | 3319 (3215 to 3470) | +300 (+184 to +468) |
| 0.8.0 | `UCI_Elo` 3190 | 40 | +10 =16 −14 | 3155 (3063 to 3243) | +156 (+56 to +258) |

Both versions go up when moving to the clock: +193 for 0.9.0, from +125 to +266, and +202 for
0.8.0, from +135 to +273, in the joint fit and with 95% confidence. The cause has not been isolated.
One candidate is that limiting by nodes hurt Ayano: one million nodes lasts it about 0.4 s and
limited Stockfish close to 1 s, while with a clock both have the same time.

For 0.9.0 the joint fit gives 3275, from 3216 to 3344, and a single Elo explains both levels well:
they agree, at 3270 and 3285. The 61% against the 3190 level, the top of the yardstick, indicates
that it is above that level, but the exact figure is an extrapolation.

For 0.8.0 the joint fit gives 3216, from 3156 to 3275, but a single Elo does not explain both levels
well: a discrepancy like this would only appear by chance 1 time in 40. That is why a range is
published. That 0.9.0 does not repeat it points more to chance than to a badly spaced yardstick at
this time control, although it does not prove it.

0.9.0 is +60 Elo ahead of 0.8.0, from −27 to +147, and 9.5% of the resamples show no improvement:
these 80 games per version are not enough to confirm it, although they agree with the +68 at fixed
nodes. The difference comes from the 3190 level, where it goes from 45% to 61%. Against 3000, both
score close to 85%, a range where the measurement distinguishes little. The margin treats the two
samples as independent, so it is somewhat wider than the real one.

### Limits of these figures

The intervals only capture the randomness of the games. Larger uncertainties remain:

- **The machine.** Both scales come from other machines. With a clock, a faster machine gives both
  engines more search, so these figures need not repeat on another one.
- **The opponents.** A rating only makes sense within its pool of engines, and here two or three
  were used. 0.10.0 only played opponents stronger than itself. That is why these figures are not a
  CCRL rating.
- **The kind of opponent.** Limited Stockfish deliberately plays, with some probability, a worse
  move. That is not the same as facing an engine of that strength.
