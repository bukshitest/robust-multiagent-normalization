"""Replay every research script without modifying archived results."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', default='replay', help='new output directory')
args = p.parse_args()
out = Path(args.output).resolve()
if out.exists():
    raise SystemExit(f'Output already exists: {out}; select a new directory.')
out.mkdir(parents=True)
for source in (root / 'code').glob('*.py'):
    shutil.copy2(source, out / source.name)
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1')
for name in ['reproduce','exact_regression','range_v15','numeric_v15','synthetic','calibration_bootstrap','unknown_set','experiment_v16','final_audit_additions','make_figures','decision_stability','resilient_scale','make_figures_final','theory_checks','summarize']:
    print(f'Running {name}.py', flush=True)
    with (out / (name + '.log')).open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(out / (name + '.py'))], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
results = []
for old in sorted((root / 'archive').iterdir()):
    new = out / old.name
    if old.suffix == '.csv':
        pd.testing.assert_frame_equal(pd.read_csv(old), pd.read_csv(new), check_exact=False, rtol=1e-12, atol=1e-12)
        status = 'byte-identical' if old.read_bytes() == new.read_bytes() else 'numerically matched'
    else:
        a,b = json.loads(old.read_text()), json.loads(new.read_text())
        if old.name == 'range_v15_results.json':
            a.pop('timing'); b.pop('timing')
        if old.name == 'exact_results.json':
            # Tiny positive floating-point excess may differ by platform.
            for v in (a,b):
                for k in ('excess_perturbation','excess_trust'):
                    assert 0 <= v['floating'].pop(k) < 1e-12
        if old.name == 'numeric_v15_results.json':
            for v in (a,b): assert v.pop('max_difference') < 1e-12
        assert a == b, old.name
        status = 'regression values matched (timing / rounding exceptions as documented)'
    results.append({'file':old.name,'status':status})
(out / 'comparison.json').write_text(json.dumps(results,indent=2), encoding='utf-8')
print(f'PASS: {len(results)} archived outputs matched. See {out / "comparison.json"}')
