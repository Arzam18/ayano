# Developing Ayano

How to test the engine, use its tools and train a new network. How to build it is in the
[README](../README.md#building-from-source), and the design is described in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Tests

```bat
build\release\ayano_tests.exe
```

```bat
build\release\ayano_tests.exe --slow
```

`--slow` adds the full perft suite, about 800 million nodes. On Linux, `make test` builds and runs
the tests.

The [ARM64 workflow](../.github/workflows/arm64.yml) runs them on GitHub's machines for each push to
`main`: on ARM64 Linux with glibc and with musl, and with Android's C library. It also checks that
`bench` searches the same nodes there as on x86-64.

The AddressSanitizer build (`scripts\build.cmd asan`) needs the Visual Studio environment to find
its library:

```bat
scripts\vs.cmd build\asan\ayano_tests.exe
```

## Tools

They are in `build\release`. They are only built with CMake, and `match` only works on Windows.

**Play two versions against each other** and decide with SPRT whether one is better:

```bat
match --engine1 new.exe --engine2 old.exe --games 2000 --concurrency 5 --tc 8+0.08 --sprt 0 5
```

If an engine rejects an option, crashes, hangs or plays an illegal move, `match` stops with an error
code, because the result would no longer be valid. A loss on time is reported with its full context,
and the match goes on. At the end it reports the minimum clock margin: the closest an engine came to
losing on time.

**Measure strength against limited Stockfish.** With a node limit, the load on the machine does not
change the result:

```bat
match --engine1 ayano.exe --engine2 stockfish.exe --opt2 "UCI_LimitStrength=true;UCI_Elo=3000;Hash=64" --games 100 --concurrency 4 --nodes 1000000
```

To measure with a clock, replace `--nodes 1000000` with `--tc 120+1`, leave the machine idle and play
fewer games at once than it has cores.

With `--nodes2`, the second engine plays with a different node limit. It compares a slower engine at
equal time without depending on the load: each one gets the nodes it searches in the same time, as
measured with `bench`.

**Measure how many tactical positions it solves:**

```bat
solve --epd tests\data\bratko-kopec.epd --ms 5000 --threads 4
```

**Check a network without playing games:**

```bat
netcheck --data data\gen0.bin --net nets\default.nnue
```

**Tune the tables of the classical evaluation** from scratch, with the engine's own games:

```bat
tune_pst --data data\gen2.bin --data data\gen3.bin --output src\eval\pst.h
```

**Tune the search parameters** with SPSA. It needs the `scripts\build.cmd tune` build, which exposes
them as UCI options:

```bat
python scripts\spsa.py --engine build\tune\ayano.exe --match build\tune\match.exe --state spsa.json --iterations 2500
```

It can be interrupted: with the same `--state`, it resumes where it left off. At the end it prints the
values for `src\search\params.h`. SPSA moves the parameters even when there is nothing to gain, so
the new values only count if they then beat the previous ones in a separate match.

## Training a new network

The embedded network was trained on a GPU with [bullet](https://github.com/jw1912/bullet) and Leela
Chess Zero data. The full recipe is in [training/README.md](../training/README.md).

Without a GPU, the cycle that produced the networks up to 0.9.1 is still available: the engine plays
against itself, trains on the CPU and compares the new network with the current one. It is a single
command:

```bat
powershell -File scripts\new_generation.ps1 -Name gen5 -Minutes 60
```

Each generation needs a new name. With the current architecture, `datagen`, `train` and `match` work
on their own, but the cycle has not been used to train a full network: in a few hours of CPU it would
not gather even a fraction of the data behind the embedded network.

If a network wins, copy it to `nets\default.nnue` and rebuild: the executable will embed it. Also
measure each network against other engines, because the match against the previous one can
exaggerate the gain.

The network is part of the executable, and the size of its hidden layer is fixed at build time. To
try another size, configure with `-DAYANO_HIDDEN=N`: that build embeds no network, so it has to be
loaded with `EvalFile`.
