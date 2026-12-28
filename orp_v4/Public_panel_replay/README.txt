PUBLIC RATING DATA REPLAY
The original code was executed unchanged on original R data. No synthetic data were substituted for the four public datasets. Public datasets themselves are not redistributed here; download the exact public CRAN package source revisions in environment_and_sources.json (including source URLs, licenses and individual raw file SHA-256 hashes).
1. Extract Original_GitHub_Archive_26349b8.zip. Let REPO be the absolute path to the extracted repository. Run python verify_archive.py from REPO to check its manifest.
2. Download the two package archives specified in environment_and_sources.json and extract/rename their root directories to DATA_DIR/lmerTest and DATA_DIR/SensoMineR. Confirm the raw data paths and file SHA-256 values in the JSON. Set PANEL_DATA to the absolute DATA_DIR (Linux/macOS: export PANEL_DATA=/absolute/path; Windows PowerShell: $env:PANEL_DATA='C:\absolute\path').
3. Install dependencies in a Python 3.12 environment: python -m pip install -r requirements_panel_replay.txt. Install python-docx if checking manuscript Table 8.
4. Create an empty replay directory, change into it and execute:
   python REPO/code/panels.py
   python REPO/code/panels_contrasts.py
   python SUPPLEMENT/Public_panel_replay/verify_public_replay.py REPO . MANUSCRIPT_DOCX
Replace REPO, SUPPLEMENT and MANUSCRIPT_DOCX with actual paths. The last command may omit MANUSCRIPT_DOCX to compare repository outputs only.
5. Compare replay_verification.json: 108 summary rows (756 reported numeric metrics, maximum absolute difference 0), 33 zero-range rows, 48 contrasts matching at reported precision, and 24/24 Table 8 result cells (if manuscript supplied). 22,000 sampled panels, 3 conditions, 9 methods = 594,000 calculations. These are correlated/repeated evaluations, not independent survey observations. The gzip file's container checksum can vary due to compression metadata; CSV contents and computed outputs are the appropriate reproduction checks.
The files in this directory include the full replay result rows, summaries, bootstrap contrasts, zero-range diagnostics, verification report and table extract. Logs are supplied for transparency. The checks validate reproducibility, not generalization to new populations or external peer review.
