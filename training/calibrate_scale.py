"""Computes the scale of a new network so that its evaluations are as large as a previous one's.

The pruning margins were tuned with networks on a specific scale: if the new one gives much larger
or smaller numbers, the search prunes too much or too little.

Usage: calibrate_scale.py previous_engine new_engine new_network.nnue scale_of_that_network [fens]
`fens` is a file with one position per line; by default, calibration.fen.
"""
import pathlib
import statistics as st
import subprocess
import sys
from collections.abc import Sequence

DEFAULT_FENS = pathlib.Path(__file__).with_name('calibration.fen')
MAX_OLD_EVAL = 1500
MAX_NEW_EVAL = 6000


def evals(engine: str, fens: list[str], options: Sequence[tuple[str, str]] = ()) -> list[int]:
    lines = [f'setoption name {name} value {value}' for name, value in options]
    for fen in fens:
        lines += [f'position fen {fen}', 'eval']
    lines.append('quit')
    result = subprocess.run([engine], input='\n'.join(lines) + '\n', capture_output=True,
                            text=True, timeout=300, check=True)
    if options and 'network loaded' not in result.stdout:
        sys.exit('network not loaded: this would compare the embedded network with itself')
    # Engines up to 0.11.0 print it in Spanish, and the previous engine may be one of them.
    values = [int(line.split(':')[1].split()[0]) for line in result.stdout.splitlines()
              if line.startswith(('Evaluation', 'Evaluacion'))]
    if len(values) != len(fens):
        sys.exit(f'{len(values)} evaluations for {len(fens)} positions')
    return values


def main() -> None:
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    previous_engine, new_engine, net, scale = sys.argv[1:5]
    scale = int(scale)
    path = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else DEFAULT_FENS
    fens = path.read_text(encoding='utf-8').split('\n')
    fens = [fen for fen in fens if fen.strip()]
    old = evals(previous_engine, fens)
    new = evals(new_engine, fens, [('EvalFile', net)])
    pairs = [(a, b) for a, b in zip(old, new) if abs(a) < MAX_OLD_EVAL and abs(b) < MAX_NEW_EVAL]
    # Least squares slope through the origin: previous network over new network.
    slope = sum(a * b for a, b in pairs) / sum(b * b for _, b in pairs)
    spread_old = st.pstdev(a for a, _ in pairs)
    spread_new = st.pstdev(b for _, b in pairs)
    mean_old = st.mean(a for a, _ in pairs)
    mean_new = st.mean(b for _, b in pairs)
    covariance = sum((a - mean_old) * (b - mean_new) for a, b in pairs) / len(pairs)
    print(f'{len(pairs)} positions; correlation {covariance / (spread_old * spread_new):.3f}')
    print(f'previous deviation {spread_old:.0f}, new {spread_new:.0f}; slope {slope:.3f}')
    print(f'scale by slope {scale * slope:.0f}; by deviation '
          f'{scale * spread_old / spread_new:.0f}')


if __name__ == '__main__':
    main()
