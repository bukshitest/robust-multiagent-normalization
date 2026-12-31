# Exact Bounds and Calibration of Common Scales in Multi-Criteria Group Decisions with Unreliable Assessors: reproduction package

**Manuscript:** in preparation for submission to a journal; not yet submitted or published. The earlier working title was *Robust Normalization for Distributed Multi-Agent Multi-Criteria Decision-Making: Sharp Range Bounds and Exact Floor Calibration*.  
**Authors:** Khamza Eshankulov, Sharif Baratov, Dilnavoz Sodikova, Robiya Farmonova, Firuz Nurulloyev, Sadullayev Ibrat Shuxratovich, Rashid Nasimov (corresponding author).  
**Repository:** https://github.com/bukshitest/robust-multiagent-normalization  
**License:** MIT (see `LICENSE`). No publication or DOI is claimed.

## Where the results of the current manuscript come from

| Manuscript item | Script | Output |
|---|---|---|
| Section 6.2; supplementary text, Section S1: Fig. S1, Tables S1-S3 (fully synthetic university platform example) | `orp_v4/University_case/ORP_university_case.py` | `orp_v4/University_case/` |
| Section 6.2: check over 200 further seeds | `code/university_seed_check.py` | `archive_orp/university_seed_check.csv` |
| Section 5.5 (Algorithm 1, Theorem 2, Proposition 7) | `code/exact_choice.py` | |
| Section 6.1, Tables 3-5, and Section 6.2: exact test of the choice | `code/decision_robustness.py`, `code/writing_case.py` | `archive_orp/robustness_*.csv` |
| Section 6.1, Table 4: sets with a unique primary minimizer (43 raters) | `code/writing_uniqueness.py` | `archive_orp/uniqueness_writing.csv` |
| Section 6.1, Fig. 1 | `code/make_figure_1.py` | |
| Section 7.1: Table 6; supplementary text, Section S2: further rules, constant ratings | `code/mean_aggregation_tables.py` (reads `archive/`) | `archive_orp/mean_summary.csv`, `archive_orp/mean_constant_ratings.csv` |
| Section 7.1: bootstrap intervals | `orp_v4/Verification/verify_synthetic.py` | `orp_v4/Verification/synthetic_verification.json` |
| Section 7.2, Fig. 2 | `code/magnitude.py`, `orp_v4/Verification/plot_magnitude.py` | `archive_extension/magnitude_summary.csv` |
| Section 7.3; supplementary text, Table S5 | `code/panels.py`, `code/panels_contrasts.py` | `archive_extension/panels_*.csv`, `orp_v4/Public_panel_replay/` |
| Section 7.4, Table 7: complete procedures and intervals | `code/pipeline_comparison.py`, `code/pipeline_contrasts.py` | `archive_orp/pipelines_*.csv` |
| Section 7.5 | `code/decision_stability.py`, `code/collapse_all_methods.py` | `archive/decision_stability.csv`, `archive_extension/collapse_all_methods.log` |
| Section 7.6 | `code/exact_regression.py`, `code/range_v15.py`, `code/theory_checks.py` | `archive/exact_results.json`, `archive/range_v15_results.json`, `archive/theory_checks.json` |
| Sections 5.5, 6.2 and 7.6 and Appendix A: strict overtaking versus ties, uniqueness counts, endpoint scan | `code/check_tie_boundary.py` | `archive_orp/tie_boundary_checks.json` |
| Section 7.6: random checks of Theorem 2 and Proposition 7 | `code/check_exact_choice.py` | `archive_orp/exact_choice_checks.json` |
| Section 8.1, Fig. 3 | `code/make_figure_3.py` | |
| Appendix B; supplementary text, Table S4 | `code/synthetic.py`, `code/calibration_bootstrap.py`, `code/experiment_v16.py` | `archive/synthetic_calibration.csv`, `archive/calibration_bootstrap.csv`, `archive/v16_sensitivity.csv` |

The university example contains no records of a real university, platform or expert. The `orp_v4/` folder has its own README with the replay instructions. The scripts added in `code/` for this manuscript run from an empty directory; `REPO` is the path of this repository:

```bash
SYNTHETIC_ARCHIVE=REPO/archive python REPO/code/mean_aggregation_tables.py
python REPO/code/university_seed_check.py REPO/orp_v4/University_case/ORP_university_case.py
python REPO/code/check_exact_choice.py            # 2,000 panels; argument 25: 100 panels
python REPO/code/check_tie_boundary.py
python REPO/code/decision_robustness.py university REPO/orp_v4/University_case/ORP_university_synthetic_ratings.csv
python REPO/code/decision_robustness.py writing   # also: small
python REPO/code/writing_uniqueness.py            # about five minutes on four cores
python REPO/code/make_figure_1.py
python REPO/code/pipeline_comparison.py synthetic # also: magnitude, panels, writing
python REPO/code/pipeline_contrasts.py
```

The `writing`, `small` and `panels` parts, `writing_uniqueness.py` and `make_figure_1.py` read public data that are not redistributed here: `data.immer04a` from the CRAN package immer 1.5-13 (GPL >= 2) and the lmerTest and SensoMineR data. Set `PANEL_DATA` to a directory that contains the unpacked packages as `immer/`, `lmerTest/` and `SensoMineR/`; `pyreadr` is needed to read them.

The columns `safe_fixed` and `safe_all` in `archive_orp/robustness_*.csv` count sets for which no alternative strictly overtakes the selected one on the primary objective. They do not exclude ties; `potential_competitors` in `code/exact_choice.py` flags possible ties; `unique_fixed` and `unique_all` in `archive_orp/uniqueness_writing.csv` count the sets for which it finds none. `archive_orp/revision_random_100.json` is an additional run of the random checks on 100 panels.

**Section, table, figure and proposition numbers in the rest of this file refer to the earlier draft.** Material on trust-adaptive aggregation, coordinator-free agreement and the Wine benchmark belongs to that draft and is not part of the current manuscript.

## Reproduce from scratch

Use Python 3.13.5 and the pinned direct dependencies. From the extracted package directory:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell: `.venv\Scripts\Activate.ps1` (or use `.venv\Scripts\python.exe` directly). On Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The runner copies the research scripts into a new `replay/` directory, executes them in dependency order, and compares regenerated outputs with the frozen `archive/`. It does not overwrite archived results. A fresh directory is required; use `python run_all.py --output replay_2` for another run. The full run includes exhaustive rational tests and may take several minutes or longer depending on hardware. Run without Python's optimization flag (`-O`) so assertions remain active. Network access is not needed after installing dependencies; Wine data are bundled with scikit-learn. For checking existing archives only, use `python verify_archive.py` (standard library only).

## Research scripts and outputs

Section, table and figure numbers below follow the final submitted manuscript.

| Script | Manuscript sections | Outputs |
|---|---|---|
| `reproduce.py` | 6.1, 6.7, 6.8 (serialization check: package only) | protocol, measured, serialization CSV |
| `exact_regression.py` | 6.1 (regression details: package only) | exact_results.json |
| `range_v15.py` | 4.5, 6.1 | range_v15_results.json |
| `numeric_v15.py` | 5, 6.1 | numeric_v15_results.json |
| `synthetic.py` | 6.2–6.5, 6.7 | synthetic calibration, test, bootstrap CSV |
| `unknown_set.py` | 4.5, 6.7 | unknown_set_results.json, floor_activation_ablation.csv |
| `experiment_v16.py` | 6.6, 6.9 (incl. collapse test) | v16 calibration, test, bootstrap, sensitivity, collapse CSV |
| `make_figures.py` | Figure 2, regret heatmap (figure_S1, package only) | regenerated PNG charts (600 dpi) |
| `make_figures_final.py` | Figures 3–5 | forest plot of paired contrasts (Figure 3), 2×2 floor-sensitivity panels (Figure 4) and coordinator-free agreement panels (Figure 5), drawn from the archived CSV files (600 dpi) |
| `decision_stability.py` | 4.6 (Corollary 2), 6.10 | decision_stability.csv |
| `resilient_scale.py` | 5.4 (Proposition 9), 6.11 | resilient_scale.csv, resilient_scale_summary.csv, resilient_scale_trace.csv |
| `summarize.py` | Tables 4–7 and package-only summaries | derived CSV summaries in the original file numbering (see mapping below); fractions for proportions unless indicated |

`archive/` contains the exact original working results used in the manuscript. `validation/` contains logs from a full local replay and a file-by-file comparison. `figures/` contains the actual embedded manuscript images (Figures 1–5, plus figure_S1.png, the regret heatmap kept only in this package); Figure 1 is a schematic, not generated by simulation. `tables/` contains machine-readable summaries for the empirical tables. A second run should reproduce scientific outputs within numerical tolerance; wall-clock runtimes are deliberately excluded from equality checks. The `range_v15_results.json` in the archive preserves the manuscript's original timings, while `validation/replayed_range_timing.json` records a new timing run.

## Mapping to the final manuscript numbering

The CSV files in `tables/` keep the numbering of the earlier long draft so that the archived checksums and replay logs stay valid. In the final manuscript several tables were moved to appendices or replaced by figures:

| File in `tables/` (draft numbering) | Final manuscript |
|---|---|
| `table03.csv` | Table 4 |
| `table04.csv` | package-only summary (former Appendix Table A1) |
| `table05.csv` | Figure 3 (full table: package only) |
| `table06.csv` | removed (duplicate of Table 5) |
| `table07.csv` | Table 6 |
| `table08.csv` | Table 7 |
| `table09.csv` | Table 5 |
| `table10.csv` | Figure 3 |
| `table11.csv` | Figure 4 |
| `table12.csv` | package-only summary (former Appendix Table A3) |

Draft Sections 6.6 (range collapse), 6.7 (Wine), 6.11 (extended comparators) and 6.12 (floor sensitivity) are Sections 6.7, 6.8, 6.6 and 6.9 of the final manuscript. The final manuscript has no appendices and no supplementary file: draft Sections 6.8 (serialization) and 6.10 (calibration regression), the regret heatmap (draft Figure 3, here figure_S1.png) and the former Appendix tables are documented only in this package. Sections 6.10 and 6.11 of the final manuscript are new (below).

Manuscript Tables 1–3 (related-work scope, symbols, factorial design) are not result tables; the result tables are Tables 4–7 of the manuscript.

## Audit additions (manuscript v4)

`code/calibration_bootstrap.py` (Section 6.2) resamples the 864 calibration profiles within each factorial cell (10,000 resamples, seed 20261216) and writes `calibration_bootstrap.csv`: loss difference 0.020 minus 0.010 = -0.000041, 95% percentile interval [-0.000163, 0.000080]; empirical minimizer 0.020 in 74.43% and 0.010 in 25.57% of resamples. This is a post hoc diagnostic; the floor is not reselected.

`code/theory_checks.py` runs randomized falsification checks (seed 2026121630; not proofs) of Proposition 2 (odd-K attainable set), Proposition 4 (bound (12), unordered pairs), Proposition 7 (exact floor interval versus brute-force replacement grid) and Corollary 2 (margin certificate). Output `theory_checks.json`: 0 violations in 200,000 / 63,000 / 45,000 / 20,000 cases.

## Decision-level stability (Section 6.10)

`code/decision_stability.py` tests Corollary 2 (Section 4.6): if the shortfall-score margin between the selected alternative and every competitor exceeds 4·w_max·δ, with δ ≤ min{1, (a+e)/τ} from Proposition 4, the selection cannot change. It extends the majority-preserving collapse test of Section 6.9 to a full decision task: 400 draws per width ratio (seed 2026121520; three sources of which one is replaced, 35 alternatives, three criteria, weights 0.40/0.35/0.25, weighted Chebyshev selection against the column-wise ideal) at reliable-range width ratios w/s ∈ {0, 2^-12, 2^-8}, with one reliable source translated by 2^-14. For each regularized floor and for the unregularized median under the three zero-width conventions (0, 0.5, 1) it records how many selections changed, how many selections were certified by the corollary's margin condition, and how many certified selections changed. The script asserts that the last count is zero, writes `decision_stability.csv`, and the runner compares it with `archive/decision_stability.csv`. Main result: at exact collapse (w = 0) the unregularized median changes 252/400 selections (63%) under every convention, while the floored rules change at most 1/400; no certified selection changes in any setting.

## Coordinator-free scale agreement (Section 6.11)

`code/resilient_scale.py` tests Proposition 9 (Section 5.4). Eleven agents on the circulant graph C(11; 1, 2, 3, 4) run the W-MSR resilient consensus iteration (synchronous, uniform weights over retained values, values equal to the own state kept) separately on the lower and upper endpoint of each criterion; the script first verifies by exhaustive enumeration that the graph is (3, 3)-robust, so F = 2 malicious agents (F-total model, one broadcast value per step, no equivocation) are admissible. In each of 400 profiles per condition (seed 2026121621), two randomly placed malicious agents broadcast the largest normal lower-endpoint state and the smallest normal upper-endpoint state, pushing the scale towards collapse. On the first criterion the nine normal agents have heterogeneous levels and narrow local ranges ω ∈ {2^-8, 2^-4, 2^-1}. Each normal agent normalizes its own matrix with its own state, and the weighted Chebyshev rule selects from the mean over normal agents. **The simulator knows the normal agents (oracle-assisted evaluation); iteration 400 is a terminal proxy for the limit.** For floors 0.005, 0.020, 0.080 (common to the three criteria) and the unregularized operator (zero-width constants 0 and 1), `resilient_scale.csv` records at iterations 1–50 how many selections equal the terminal proxy choice, how many are certified by the current-margin form of Proposition 9(iv) (margin at step t larger than 4E(t), E(t) = max_j w_j min{1, Δ_j(t)/τ_j} from the criterion-wise spreads), and how many certified selections differ from the terminal proxy choice (asserted to be zero). `resilient_scale_summary.csv` records envelope violations (asserted zero), terminal collapse counts, floor activation and the largest terminal spread (at most 8.9e-16). Main results: the attack collapsed the first-criterion terminal range in 400/400 and 399/400 profiles for ω = 2^-8 and 2^-4; with τ = 0.020 the certificate covered 270, 268 and 254 of 400 selections at t = 10 and 400, 395 and 400 at t = 20, with no violation. The run takes a few minutes.

## Final audit supplement

`code/final_audit_additions.py` replays the 120 existing touching-interval configurations under three zero-width conventions and the positive floor (480 outputs in `archive/final_collapse_conventions.csv`). It also repeats the local timing benchmark on the original ten integer profiles per source count; the manuscript uses the documented replay in `validation/final_timing_environment.json`. Original timing records are preserved. The supplementary script is included in `run_all.py`; numerical outputs are compared with the archive, while runtime and platform metadata are not required to match. The original seven-script replay report applies to the original archive; the supplementary diagnostic and timing replay were run separately.

## Data and experimental scope

The primary generator uses 864 calibration profiles (6,048 candidate-floor loss records) and 2,880 distinct synthetic test profiles (28,800 outputs for five methods and two aggregators). The extension uses the same profiles, adding 23,040 outputs for four more methods, 19,872 comparator calibration loss records, 20,160 sensitivity records and 4,800 targeted collapse records. These are matched outputs, not 51,840 independent profiles. The exact test contains 11,649 fixed reliable configurations; its continuous mathematical claims depend on the proofs, not on enumeration alone.

`regime`: 0 = clean; 1 = minority replaced (strict reliable majority); 2 = half or more replaced. `cell` and `trial` jointly identify a synthetic profile; `method` and `aggregation` identify paired outputs. `retained` is a 0/1 reference-choice indicator, `regret` is reference utility loss, and `mae` is unchanged-source mean absolute error. `activation` is the fraction of criterion floors active. `pair_drift` can be empty when fewer than two unchanged sources remain. Seeds, grid definitions and selection rules are specified in source code and the manuscript.

Wine measurements: UCI Machine Learning Repository, *Wine*, https://doi.org/10.24432/C5PC7J (accessed via `sklearn.datasets.load_wine`). The benchmark uses three measured attributes, constructed preferences and synthetic perturbations; it is not an operational multi-agent dataset. No staff-level or institutional KPI records are included. No institutional calibration, deployment latency or privacy guarantee is claimed.

## Verification and publication

The three scripts added for the final manuscript (`make_figures_final.py`, `decision_stability.py`, `resilient_scale.py`) are included in `run_all.py`; a full replay with the pinned dependencies (Python 3.13) matched all 23 archived outputs, including `decision_stability.csv` and the three `resilient_scale` files, and the figure values agree with the manuscript text (for example, trimmed min–max retention −4.06 pp; floor 0.020: MAE 0.1364, retention 70.10%, regret 0.0122, activation 4.65%). All seven original research scripts were rerun in a separate local directory for this bundle. All 12 experimental CSV files were byte-identical to the archived files, and the deterministic regression summaries agreed; timing values differed as expected. This is a local reproduction, not independent peer review. The authors must independently verify the scientific claims, contributions, data availability and AI-use declaration before submitting. The software is distributed under the MIT License (see `LICENSE`).

## Repository integrity and citation

The `.gitattributes` file disables automatic line-ending conversion so the SHA-256 manifest remains valid after a Git checkout on Windows or Unix-like systems. Run `python verify_archive.py` before using the archived results. `.gitignore` excludes local environments and standard replay folders. Use `CITATION.cff` for software citation metadata; no publication DOI is assigned. Do not add generated replay folders or local credentials to the repository. The code is released under the MIT License; see `LICENSE`.


## Extension: Sections 6.10-6.13 (added after v8)

| Script | Section | Archived output (`archive_extension/`) |
|---|---|---|
| `collapse_all_methods.py` | 6.10 (replay for nine normalizations) | collapse_all_methods.log |
| `end_to_end.py` | 5.4 (Corollary 3), 6.11 (selection without an oracle; control run) | end_to_end.csv, end_to_end_control.csv |
| `magnitude.py`, `make_figure_6.py` | 6.12, Figure 6 | magnitude_summary.csv |
| `panels.py`, `panels_contrasts.py`, `panels_ties.py` | 6.13, Table 8 | panels_summary.csv, panels_zero_range.csv, panels_contrasts.csv, panels_ties.log |
| `diagnostic.py` | 6.13 (Theorem 1, unknown roster) | diagnostic.csv |

The rating data are not redistributed here. Obtain them with

```bash
mkdir panel_data && cd panel_data
git clone --depth 1 https://github.com/cran/lmerTest
git clone --depth 1 https://github.com/cran/SensoMineR
cd .. && python -m pip install pyreadr && python run_extension.py panel_data
```

These scripts were run with Python 3.13, NumPy 2.5.3 and pyreadr, not with the pinned NumPy 2.3.5. A second run in a clean directory reproduced the CSV files that were compared (magnitude, diagnostic, end_to_end, panels_contrasts) byte for byte. `run_all.py` covers the original experiments only.
