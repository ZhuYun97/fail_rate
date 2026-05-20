"""Thin aggregation layer over calculate_failscore.py output.

Per-record scoring is owned by calculate_failscore.py (it appends a
``fail_score`` to every record). This script does NOT recompute anything:
it only reads existing ``fail_score`` values across one file or a whole
directory of chunk files and prints a dataset-level summary.
"""

import argparse
import glob
import json
import os
from typing import Any, Dict, Iterator, List


def iter_records(path: str) -> Iterator[Dict[str, Any]]:
    _, ext = os.path.splitext(path)
    ext = ext.lower()

    if ext == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            yield from obj
        elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
            yield from obj["data"]
        else:
            raise ValueError(f"Unsupported JSON structure in {path}")
        return

    raise ValueError(f"Unsupported extension '{ext}' for {path}")


def collect_files(input_path: str) -> List[str]:
    if os.path.isdir(input_path):
        files = sorted(
            glob.glob(os.path.join(input_path, "*.json"))
            + glob.glob(os.path.join(input_path, "*.jsonl"))
        )
        if not files:
            raise FileNotFoundError(f"No .json/.jsonl files in {input_path}")
        return files
    return [input_path]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize dataset-level Fail Rate from records that already "
            "carry a `fail_score` (produced by calculate_failscore.py)."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="A fail_score'd file, or a directory of such chunk files.",
    )
    parser.add_argument(
        "--summary_file",
        default=None,
        help="Optional path to also write the summary as JSON.",
    )
    args = parser.parse_args()

    n_total = 0
    n_scored = 0
    n_unscored = 0
    fail_score_sum = 0.0
    fully_failed = 0
    fully_passed = 0

    for fp in collect_files(args.input):
        for rec in iter_records(fp):
            n_total += 1
            fs = rec.get("fail_score")
            if not isinstance(fs, (int, float)):
                n_unscored += 1
                continue
            n_scored += 1
            fail_score_sum += fs
            if fs == 1.0:
                fully_failed += 1
            if fs == 0.0:
                fully_passed += 1

    summary = {
        "num_questions": n_total,
        "num_scored": n_scored,
        "num_unscored": n_unscored,
        "avg_fail_rate": (fail_score_sum / n_scored) if n_scored else None,
        "fully_failed_questions": fully_failed,
        "fully_passed_questions": fully_passed,
    }

    print("=" * 40)
    print("Fail Rate Summary")
    print("=" * 40)
    for k, v in summary.items():
        print(f"{k:>26}: {v}")

    if args.summary_file:
        sdir = os.path.dirname(args.summary_file)
        if sdir:
            os.makedirs(sdir, exist_ok=True)
        with open(args.summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nSummary -> {args.summary_file}")


if __name__ == "__main__":
    main()
