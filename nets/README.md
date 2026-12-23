# Networks

`default.nnue` is the network embedded in the executable. In the measurements it is called c1. Its
architecture is `(768x8hm -> 1024)x2 -> 8` and it takes up 12.6 MB.

It was trained on [Leela Chess Zero](https://lczero.org) games, specifically the January 2024 games
of its T80 test run, already converted and filtered by other people. The full recipe is in
[training/README.md](../training/README.md).

Contains information from
[Leela Chess Zero training data, test80 2024, filtered (min-v2.v6)](https://huggingface.co/datasets/linrock/test80-2024),
which is made available here under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

The 0.10.0 network, b1, has the same architecture and was trained on data from Leela's T91 cycle.
It remains in the [v0.10.0](https://github.com/CloseNoJona/ayano/tree/v0.10.0/nets) tag. The
earlier ones, gen0 to gen4, have a different architecture and the current engine rejects them. They
remain in the [v0.9.1](https://github.com/CloseNoJona/ayano/tree/v0.9.1/nets) tag.
