"""Check the published experiment tables and extracted checkpoints."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def auc(row):
    return float(row["test_roc_auc"])


def configuration(row):
    return (
        row["dataset"],
        row["condition"],
        int(row["seed"]),
        float(row["hard_ratio"]),
        float(row["random_ratio"]),
    )


def describe(group):
    return "/".join(map(str, group))


def verify_tables(folder, manifest):
    counts = {"full": 12, "ablation": 36, "external_baseline": 60}
    entries = manifest["experiments"]
    require(manifest["experiment_count"] == len(entries) == 108, "Expected 108 checkpoint entries")
    require(Counter(row["category"] for row in entries) == counts, "Unexpected category counts")
    by_weight = {row["weight"]: row for row in entries}
    require(len(by_weight) == len(entries), "Duplicate checkpoint name")

    tables = {
        "full": (read_rows(folder, "factorial_runs.csv"), "run_id", 351),
        "ablation": (read_rows(folder, "paired_ablation_runs.csv"), "run_id", 36),
        "external_baseline": (read_rows(folder, "baseline_runs.csv"), "weight", 60),
    }
    indexed = {}
    for category, (rows, key, count) in tables.items():
        indexed[category] = {row[key]: row for row in rows}
        require(len(rows) == len(indexed[category]) == count, f"Unexpected {category} run count")

    require(
        set(Counter(configuration(row)[:3] for row in tables["full"][0]).values()) == {9},
        "Expected nine H/R settings for every factorial dataset, condition, and seed",
    )
    require(
        len({configuration(row) for row in tables["full"][0]}) == 351,
        "Duplicate H/R configuration",
    )
    seen = set()
    groups = {}
    for entry in entries:
        category = entry["category"]
        key = entry[tables[category][1]]
        require((category, key) not in seen, f"Duplicate run in manifest {key}")
        seen.add((category, key))
        row = indexed[category][key]
        name = entry["weight"]
        require(row["dataset"] == entry["dataset"], f"Dataset mismatch for {name}")
        require(int(row["seed"]) == entry["seed"], f"Seed mismatch for {name}")
        require(auc(row) == auc(entry), f"ROC-AUC mismatch for {name}")
        require(int(row["test_n"]) == entry["test_n"], f"Test size mismatch for {name}")
        require(row["checkpoint_sha256"] == entry["sha256"], f"Checkpoint digest mismatch for {name}")

        if category == "external_baseline":
            require(row["model"] == entry["model"], f"Baseline mismatch for {name}")
            require(row["source_commit"] == entry["source_commit"], f"Commit mismatch for {name}")
        else:
            settings = configuration(entry)
            require(settings == configuration(row), f"Configuration mismatch for {name}")
            if category == "full":
                peers = (other for other in tables["full"][0] if configuration(other)[:3] == settings[:3])
                require(auc(entry) == max(map(auc, peers)), f"Expected seed H/R maximum for {name}")
            else:
                paired = by_weight[row["paired_full_weight"]]
                require(row["variant"] == entry["model"], f"Ablation mismatch for {name}")
                require(paired["category"] == "full", f"Missing full-model pair for {name}")
                require(configuration(paired) == settings, f"Paired configuration mismatch for {name}")
                require(paired["run_id"] == row["paired_full_run_id"], f"Paired run ID mismatch for {name}")
                require(paired["sha256"] == row["paired_full_checkpoint_sha256"], f"Paired digest mismatch for {name}")
                require(auc(paired) == float(row["paired_full_test_roc_auc"]), f"Paired ROC-AUC mismatch for {name}")

        group = (entry["dataset"], entry["model"])
        groups.setdefault(group, []).append(entry)

    summaries = {(row["dataset"], row["model"]): row for row in manifest["summary"]}
    require(len(summaries) == len(manifest["summary"]) == len(groups) == 36, "Expected 36 summary groups")
    require(summaries.keys() == groups.keys(), "Summary and checkpoint groups differ")
    require(manifest["seeds"] == [2026, 2027, 2028], "Unexpected random seeds")
    for group, members in groups.items():
        summary = summaries[group]
        require(sorted(row["seed"] for row in members) == manifest["seeds"], f"Missing seed for {describe(group)}")
        require({row["test_n"] for row in members} == {summary["test_n"]}, f"Test size mismatch for {describe(group)}")
        scores = [auc(row) * 100 for row in members]
        for field, value in (("mean_test_roc_auc_pct", statistics.mean(scores)),
                             ("sample_sd_pct", statistics.stdev(scores))):
            require(
                math.isclose(value, summary[field], abs_tol=1e-12, rel_tol=0),
                f"{field} mismatch for {describe(group)}",
            )


def verify_weights(folder, entries):
    expected = {row["weight"] for row in entries}
    actual = {path.name for path in folder.iterdir() if path.suffix.lower() in {".pt", ".pth"}}
    require(actual == expected, f"Missing checkpoints {sorted(expected - actual)}. Extra checkpoints {sorted(actual - expected)}.")
    for row in entries:
        checkpoint = folder / row["weight"]
        require(checkpoint.stat().st_size == row["weight_bytes"], f"Wrong size for {checkpoint.name}")
        with checkpoint.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        require(digest == row["sha256"], f"Wrong SHA-256 for {checkpoint.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Path to the extracted checkpoint folder")
    args = parser.parse_args()
    results = Path(__file__).resolve().parent
    try:
        manifest = json.loads((results / "weights_manifest.json").read_text(encoding="utf-8"))
        verify_tables(results, manifest)
        weights = args.weights if args.weights is not None else results.parent / manifest["weight_directory"]
        if args.weights is not None or weights.exists():
            verify_weights(weights, manifest["experiments"])
            print("Verified all 108 checkpoint sizes and SHA-256 digests.")
        else:
            print(f"Checkpoint directory unavailable at {weights}")
        print("Verified 36 summary groups, 12 H/R maxima, 36 paired ablations, and 60 baseline runs.")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Verification failed. {error}\n")


if __name__ == "__main__":
    main()
