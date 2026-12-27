"""Rebuild the results added for the revised manuscript and compare them with archive_orp/.

Usage: python run_orp.py DATA_DIR [OUTPUT_DIR]
DATA_DIR must contain the source tree of the CRAN packages lmerTest and SensoMineR (see README)."""
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if len(sys.argv) < 2:
    raise SystemExit(__doc__)
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'replay_orp').resolve()
out.mkdir(parents=True)
for f in (root / 'code').glob('*.py'):
    shutil.copy2(f, out / f.name)
env = dict(os.environ, PANEL_DATA=str(Path(sys.argv[1]).resolve()), PYTHONUTF8='1',
           SYNTHETIC_ARCHIVE=str(root / 'archive'), MAGNITUDE_SUMMARY=str(root / 'archive_extension/magnitude_summary.csv'))
for name in ('television_decision', 'mean_aggregation_tables', 'make_figures_orp'):
    print('Running', name, flush=True)
    subprocess.run([sys.executable, name + '.py'], cwd=out, env=env, check=True)


def same(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-9
    except ValueError:
        return a == b


for f in sorted((root / 'archive_orp').glob('*.csv')):
    old, new = (list(csv.reader(p.open(encoding='utf-8'))) for p in (f, out / f.name))
    if len(old) != len(new) or any(len(p) != len(q) or not all(map(same, p, q)) for p, q in zip(old, new)):
        raise SystemExit(f'Difference from the archive: {f.name}')
    print('matches archive:', f.name)
