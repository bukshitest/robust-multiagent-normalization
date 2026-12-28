# ORP V4 reproducibility materials

This additive folder accompanies the manuscript prepared for *Operations Research Perspectives*. It does not imply submission, acceptance, or publication. The original code and archived results in the repository root are unchanged.

## Contents

| Folder | Purpose |
|---|---|
| `University_case/` | Synthetic university digital-platform decision: generator, hypothetical ratings, calculations and plot. No real university institutional records are used. |
| `Verification/` | Verification scripts and outputs for synthetic experiments, theory checks, magnitude sweeps, collapse comparators and archived table checks. |
| `Public_panel_replay/` | Completed replay from the four public R datasets; full method-condition results (compressed CSV), summaries, paired bootstrap contrasts, zero-range counts, logs, source revisions, SHA-256 hashes and reproduction instructions. |

The original dependencies and archives are available at [commit 26349b8](https://github.com/bukshitest/robust-multiagent-normalization/tree/26349b892d6e6e86edcf6b7ac15bcad39600631d). The repository's existing software license is preserved. The third-party raw R datasets are not redistributed in this folder; their original sources and licenses are listed in `Public_panel_replay/environment_and_sources.json`.

## Verified results

- 864 calibration profiles and 2,880 synthetic test profiles; 25,920 method comparisons for the main test.
- Full original public-data replay: 22,000 sampled panels × 3 conditions × 9 methods = 594,000 method-condition rows, not 594,000 independent observations.
- The public-panel replay matches all 108 archived summary rows (756 numeric values, maximum absolute difference 0), all 33 zero-range rows, and all 48 contrast rows at reported precision.
- All 24 reported result cells of manuscript Table 8 were matched in the audit.

File names that contain `table6` refer to the public-panel table, which is Table 8 of the manuscript. The exact test of the choice, the student-text application and the comparison of complete procedures are in `code/` and `archive_orp/` of the repository root.

These checks concern mathematical consistency and reproduction of reported calculations, not independent external peer review, real university deployment, or empirical generalizability.

## Reproduce

Use Python 3.12 and a separate virtual environment; install the pinned dependencies with:

```bash
python -m pip install -r orp_v4/requirements.txt
python orp_v4/verify_integrity.py
python verify_archive.py
```

Commands above assume that the repository is checked out at its root, with the original files intact. For a strictly pinned source snapshot, separately retrieve the commit linked above; set `REPO` to its absolute path and `ORP_V4` to the absolute path of this folder. Use a separate replay directory; copying the university-case folder before executing preserves the supplied outputs. Scripts below use placeholder paths; replace them with actual paths.

```bash
python ORP_V4/University_case/ORP_university_case.py
python ORP_V4/Verification/verify_synthetic.py REPO replay
python ORP_V4/Verification/verify_math_additional.py REPO replay
python ORP_V4/Verification/verify_magnitude.py REPO replay
python ORP_V4/Verification/verify_collapse_comparators.py REPO
python ORP_V4/Verification/verify_public_archive.py REPO replay
python ORP_V4/Verification/plot_magnitude.py replay/magnitude_recomputed_summary.csv replay
```

The exact scan can be run with `python ORP_V4/Verification/range_v15.py`; its timing varies with hardware. Run the public-panel raw-data replay using the pinned upstream R data and instructions in [Public_panel_replay/README.txt](Public_panel_replay/README.txt). The optional Table 8 check additionally requires the manuscript DOCX and `python-docx`; the manuscript itself is intentionally not published here.

The original snapshot is retained at the parent repository commit. New verification files and outputs are kept exclusively in this folder to avoid altering its original hash manifest.
