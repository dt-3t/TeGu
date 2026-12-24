"""Recompute the Qwen3-8B amateur-weight ablation from lm-eval reports."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = {
    "gsm8k-4": "exact_match,strict-match",
    "gsm8k_platinum": "exact_match,strict-match",
    "hendrycks_math500": "exact_match,none",
    "humaneval": "pass@1,create_test",
    "humaneval_plus": "pass@1,create_test",
    "mbpp": "pass_at_1,none",
    "ifeval": "prompt_level_strict_acc,none",
}
# Table 6 order, starting with the greedy baseline.
ORDER = [(0.0, 0)] + [(0.4, i) for i in (0, 4, 8, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12)]


def aggregate(directory):
    groups = {key: {} for key in ORDER}
    for path in sorted(directory.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        args = report["config"]["gen_kwargs"]
        key = (float(args["mtp_alpha"]), int(args["future_offsets_comb_idx"]))
        task, = report["results"]
        score = report["results"][task][METRICS[task]]
        if task in groups[key] or not 0 <= score <= 1:
            raise ValueError(f"Duplicate or invalid score in {path}")
        groups[key][task] = score * 100

    for key, scores in groups.items():
        missing = METRICS.keys() - scores.keys()
        if missing:
            raise ValueError(f"Missing tasks for {key}: {sorted(missing)}")
        values = [scores[t] for t in METRICS]
        yield [*key, *values, sum(values) / len(values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "raw/Qwen3-8B")
    parser.add_argument("--check", action="store_true", help="Compare with the archived CSV")
    args = parser.parse_args()
    rows = list(aggregate(args.directory))
    if args.check:
        with (ROOT / "amateur_weights.csv").open(encoding="utf-8-sig", newline="") as f:
            reference = list(csv.DictReader(f))
        columns = ["alpha", "idx", *METRICS, "Avg Acc (%)"]
        for row, ref in zip(rows, reference, strict=True):
            for name, value in zip(columns, row, strict=True):
                if not math.isclose(value, float(ref[name]), abs_tol=0.00000051):
                    raise ValueError(f"{row[:2]}: mismatch in {name}")
            if round(row[-1], 2) != float(ref["Paper (%)"]):
                raise ValueError(f"{row[:2]}: paper average differs")
        print("Verified 98 scores and 14 averages.", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["alpha", "idx", *METRICS, "Avg Acc (%)"])
    for alpha, idx, *values in rows:
        writer.writerow([alpha, idx, *(f"{v:.6f}" for v in values)])


if __name__ == "__main__":
    main()
