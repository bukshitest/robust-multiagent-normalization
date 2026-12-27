"""Run the experiments added in Sections 6.10-6.13. Usage: python run_extension.py DATA_DIR [OUTPUT_DIR]
DATA_DIR must contain the source trees of the CRAN packages lmerTest and SensoMineR (see README)."""
import os, shutil, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent
data = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2] if len(sys.argv) > 2 else 'replay_extension').resolve()
out.mkdir(parents=True)
for f in (root / 'code').glob('*.py'):
    shutil.copy2(f, out / f.name)
env = dict(os.environ, PANEL_DATA=str(data), PYTHONUTF8='1')
for name in ['magnitude', 'panels', 'panels_contrasts', 'panels_ties', 'diagnostic', 'end_to_end', 'collapse_all_methods', 'make_figure_6']:
    print('Running', name, flush=True)
    with open(out / (name + '.log'), 'w', encoding='utf-8') as log:
        subprocess.run([sys.executable, name + '.py'], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
