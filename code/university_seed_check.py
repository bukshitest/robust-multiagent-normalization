"""Repeat the synthetic university experiment (Section 6, Step 7) for other seeds.

ORP_university_case.py is executed unchanged except for its SEED value, up to
the point where it writes files. For each seed the script records how often the
selected alternative changes after a tenfold recording error in one criterion.

Usage: python university_seed_check.py PATH/TO/ORP_university_case.py [N]
Writes university_seed_check.csv (seeds 1..N, default 200) to the current
directory and prints the averages quoted in the manuscript.
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

RULES = ("median", "trimmed", "minmax")
SEED_LINE = "SEED=20261228"
WRITES_FROM = "with open(OUT"


def run(job):
    source, seed = job
    namespace = {"__file__": __file__}
    exec(compile(source.replace(SEED_LINE, f"SEED={seed}"), "case", "exec"), namespace)
    results = namespace["results"]
    row = {"seed": seed, "margin": round(results["baseline"]["margin"], 6)}
    for block in results["error"]:
        for rule in RULES:
            for averaging, count in zip(("all", "unaffected"), block["changes"][rule]):
                row[f"b{block['b']}_{rule}_{averaging}"] = count
        row[f"b{block['b']}_cases"] = block["cases"]
    return row


def main():
    source = Path(sys.argv[1]).read_text(encoding="utf-8")
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    assert source.count(SEED_LINE) == 1 and WRITES_FROM in source
    source = source[: source.index(WRITES_FROM)]
    with Pool() as pool:
        rows = pool.map(run, [(source, seed) for seed in range(1, seeds + 1)])
    with open("university_seed_check.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for b in (1, 2, 3):
        for rule in RULES:
            shares = [100 * sum(r[f"b{b}_{rule}_{a}"] / r[f"b{b}_cases"] for r in rows) / seeds
                      for a in ("all", "unaffected")]
            print(f"b={b} {rule:8s} mean changes: all {shares[0]:.1f}%, unaffected {shares[1]:.1f}%")
    unchanged = sum(all(r[f"b{b}_median_{a}"] == 0 for b in (1, 2, 3) for a in ("all", "unaffected"))
                    for r in rows)
    print(f"panels without any median-endpoint change: {unchanged} of {seeds}")
    for rule in RULES[1:]:
        fewer = sum(sum(r[f"b{b}_median_all"] for b in (1, 2, 3)) <
                    sum(r[f"b{b}_{rule}_all"] for b in (1, 2, 3)) for r in rows)
        print(f"panels with fewer median-endpoint changes than {rule} (all, b=1..3): {fewer} of {seeds}")


if __name__ == "__main__":
    main()
