"""Validate and evaluate the complete ClinTox checkpoint experiment matrix."""

import argparse
import ast
from collections import defaultdict
import csv
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "local_20261127_five_seeds"))
from run_extension import (atomic_json, dataset_inputs, expected_run_id, fingerprint,
                           read_json, require, source_digest, validate_result, validate_test)


DATASETS = ("clintox",)
CONDITIONS = ("old_auc", "old_loss", "new_auc", "new_loss")
HARD_RATIOS = (0.1, 0.3, 0.5)
RANDOM_RATIOS = (0, 0.25, 0.5)
SEEDS = (2026, 2027, 2028)
OWNERS = ("existing", "local", "remote")


def checkpoint_metric(condition):
    return "validation_loss" if condition.endswith("_loss") else "validation_auc"


def grid_key(entry):
    config = entry["config"]
    return (entry["dataset"], entry["condition"], config["hard_ratio"],
            config["random_ratio"], config["seed"])


def verify_plan(plan, sources, data_root):
    require(set(plan["conditions"]) == set(CONDITIONS), "Unexpected conditions")
    require(set(plan["input_sha256"]) == set(DATASETS), "Unexpected datasets")
    for condition, digest in plan["conditions"].items():
        require(source_digest(sources / condition) == digest, f"{condition}: source digest mismatch")
    for dataset in DATASETS:
        actual = {split: fingerprint(path) for split, path in dataset_inputs(data_root, dataset).items()}
        require(actual == plan["input_sha256"][dataset], f"{dataset}: input split hash mismatch")

    entries = plan["entries"]
    keys = [grid_key(entry) for entry in entries]
    expected = set(product(DATASETS, CONDITIONS, HARD_RATIOS, RANDOM_RATIOS, SEEDS))
    require(len(keys) == len(expected) and set(keys) == expected,
            f"Plan must cover exactly {len(expected)} distinct trials")
    run_ids = set()
    for entry in entries:
        run_id = entry["run_id"]
        digest = plan["conditions"][entry["condition"]]
        require(entry["config"]["variant"] == "full", f"Unexpected model variant: {run_id}")
        require(entry["owner"] in OWNERS, f"Unexpected owner: {run_id}")
        require(run_id == expected_run_id(entry, digest, plan["input_sha256"]) and run_id not in run_ids,
                f"Invalid or duplicate run ID: {run_id}")
        run_ids.add(run_id)
    return sorted(entries, key=grid_key)


def result_path(entry, output):
    owner = entry["owner"]
    if owner == "existing":
        return Path(entry["result_path"])
    return output / f"{owner}_runs" / entry["run_id"] / "result.json"


def collect_completed(entries, plan, output, *, verify_checkpoint=False):
    completed = {}
    for entry in entries:
        path = result_path(entry, output)
        if not path.is_file():
            require(entry["owner"] != "existing", f"Archived result missing: {path}")
            continue
        digest = plan["conditions"][entry["condition"]]
        result = validate_result(path, entry, digest, plan["input_sha256"],
                                 verify_checkpoint=verify_checkpoint)
        require(result.get("checkpoint_metric", "validation_auc") == checkpoint_metric(entry["condition"]),
                f"Wrong checkpoint criterion: {path}")
        require(not result["excluded_train"] and not result["excluded_validation"],
                f"Unexpected excluded training or validation records: {path}")
        completed[entry["run_id"]] = result
    return completed


def progress(entries, completed, output):
    def count(group):
        finished = [completed[entry["run_id"]] for entry in group if entry["run_id"] in completed]
        timings = [item["elapsed_seconds"] for item in finished if item.get("elapsed_seconds", 0) > 0]
        return {"complete": len(finished), "total": len(group), "pending": len(group) - len(finished),
                "median_train_seconds": statistics.median(timings) if timings else None}

    return {
        "total": len(entries),
        "complete": len(completed),
        "pending": len(entries) - len(completed),
        "test_outputs_present": sum(
            all((output / "test_results" / run_id / f"test.{suffix}").is_file()
                for suffix in ("metrics.json", "predictions.csv")) for run_id in completed
        ),
        "datasets": {
            dataset: {
                condition: count([entry for entry in entries if entry["dataset"] == dataset
                                  and entry["condition"] == condition]) for condition in CONDITIONS
            } for dataset in DATASETS
        },
        "owners": {owner: count([entry for entry in entries if entry["owner"] == owner])
                   for owner in OWNERS},
    }


def selected_validation(result, condition):
    checkpoint = Path(result["checkpoint"])
    history = read_json(checkpoint.with_suffix(".history.json"))
    require([row["epoch"] for row in history] == list(range(1, result["epochs_completed"] + 1)),
            f"Incomplete epoch history: {checkpoint}")
    metric = checkpoint_metric(condition)
    selector = min if metric == "validation_loss" else max
    selected = selector(history, key=lambda row: row[metric])
    require(selected["epoch"] == result["best_epoch"] and selected["validation_auc"] == result["validation_auc"],
            f"Checkpoint is not the expected best validation epoch: {checkpoint}")
    if metric == "validation_loss":
        require(math.isfinite(selected[metric]) and selected[metric] == result[metric],
                f"Selected validation loss mismatch: {checkpoint}")
    return selected


def compatible_evaluator(sources):
    # The four training scripts differ in objective or checkpoint selection.
    # Use one CPU evaluator only after confirming identical inference classes and data conversion.
    model_classes = {"GNN", "ClassifierNetwork", "GraphOnlyClassifier"}
    evaluator_files = ("test.py", "experiment_support.py", "SDF_dispose.py")

    def inference_signature(source):
        module = ast.parse((source / "train.py").read_bytes())
        classes = {node.name: ast.dump(node) for node in module.body
                   if isinstance(node, ast.ClassDef) and node.name in model_classes}
        require(set(classes) == model_classes, f"Missing inference classes in {source}")
        return classes, [fingerprint(source / name) for name in evaluator_files]

    reference = sources / "old_auc"
    signature = inference_signature(reference)
    for condition in CONDITIONS:
        require(inference_signature(sources / condition) == signature,
                f"{condition}: incompatible inference implementation")
    sys.path.insert(0, str(reference))
    from test import evaluate_checkpoint
    require(Path(evaluate_checkpoint.__code__.co_filename).resolve() == reference / "test.py",
            "Imported a different test evaluator")
    return evaluate_checkpoint


def evaluate_run(entry, result, test_path, test_sha, evaluate, output):
    run_dir = output / "test_results" / entry["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "test.metrics.json"
    predictions_path = run_dir / "test.predictions.csv"
    checkpoint_sha = fingerprint(Path(result["checkpoint"]))
    if metrics_path.is_file() and predictions_path.is_file():
        cached = read_json(metrics_path)
        if cached.get("checkpoint_sha256") == checkpoint_sha and (
            cached.get("predictions_sha256") == fingerprint(predictions_path)
        ):
            validate_test(metrics_path, predictions_path, result, test_path, test_sha)
            return cached

    prefix = run_dir / f"test.{os.getpid()}.pending"
    pending_metrics = Path(str(prefix) + ".metrics.json")
    pending_predictions = Path(str(prefix) + ".predictions.csv")
    try:
        metrics, _, _ = evaluate(result["checkpoint"], test_path, device="cpu", output_prefix=prefix)
        validate_test(pending_metrics, pending_predictions, result, test_path, test_sha)
        require(fingerprint(Path(result["checkpoint"])) == checkpoint_sha,
                f"Checkpoint changed during evaluation: {entry['run_id']}")
        metrics["checkpoint_sha256"] = checkpoint_sha
        metrics["predictions_sha256"] = fingerprint(pending_predictions)
        os.replace(pending_predictions, predictions_path)
        atomic_json(metrics_path, metrics)
        return metrics
    finally:
        pending_metrics.unlink(missing_ok=True)
        pending_predictions.unlink(missing_ok=True)


def write_csv(path, rows):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def summarize(rows):
    groups = defaultdict(list)
    keys = ("dataset", "condition", "hard_ratio", "random_ratio")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, repeats in groups.items():
        require(set(row["seed"] for row in repeats) == set(SEEDS) and len(repeats) == len(SEEDS),
                f"Incomplete repeats: {key}")
        item = dict(zip(keys, key))
        item["n_seeds"] = len(repeats)
        for metric in ("validation_roc_auc", "validation_accuracy", "validation_weighted_cross_entropy",
                       "test_roc_auc", "test_accuracy"):
            values = [row[metric] for row in repeats if row[metric] is not None]
            item[f"{metric}_mean"] = statistics.mean(values) if len(values) == len(SEEDS) else None
            item[f"{metric}_sd"] = statistics.stdev(values) if len(values) == len(SEEDS) else None
        summary.append(item)
    return summary


def summarize_seed_maxima(rows):
    """Report descriptive test-grid maxima after evaluating all fixed H/R pairs."""
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["dataset"], row["condition"], row["seed"]].append(row)
    expected_ratios = set(product(HARD_RATIOS, RANDOM_RATIOS))
    maxima = []
    for dataset, condition in product(DATASETS, CONDITIONS):
        item = {"dataset": dataset, "condition": condition, "n_seeds": len(SEEDS)}
        values = []
        for seed in SEEDS:
            candidates = by_seed[dataset, condition, seed]
            require(len(candidates) == len(expected_ratios) and
                    {(row["hard_ratio"], row["random_ratio"]) for row in candidates} == expected_ratios,
                    f"Incomplete H/R grid: {dataset}, {condition}, seed {seed}")
            best = min(candidates, key=lambda row: (-row["test_roc_auc"], row["hard_ratio"], row["random_ratio"]))
            item[f"seed_{seed}_max_test_roc_auc"] = best["test_roc_auc"]
            item[f"seed_{seed}_hard_ratio"] = best["hard_ratio"]
            item[f"seed_{seed}_random_ratio"] = best["random_ratio"]
            item[f"seed_{seed}_run_id"] = best["run_id"]
            values.append(best["test_roc_auc"])
        item["mean_of_seed_max_test_roc_auc"] = statistics.mean(values)
        item["sd_of_seed_max_test_roc_auc"] = statistics.stdev(values)
        maxima.append(item)
    return maxima


def run(plan_path, sources, data_root, output, *, status_only=False):
    plan = read_json(plan_path)
    entries = verify_plan(plan, sources, data_root)
    completed = collect_completed(entries, plan, output, verify_checkpoint=not status_only)
    status = progress(entries, completed, output)
    if status_only:
        return status
    require(len(completed) == len(entries),
            f"{status['pending']} trainings are pending. Evaluation starts with the full grid.")

    validation = {entry["run_id"]: selected_validation(completed[entry["run_id"]], entry["condition"])
                  for entry in entries}
    evaluate = compatible_evaluator(sources)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        dataset, condition, hard, random, seed = grid_key(entry)
        run_id = entry["run_id"]
        result = completed[run_id]
        test_path = dataset_inputs(data_root, dataset)["test"]
        test_sha = plan["input_sha256"][dataset]["test"]
        metrics = evaluate_run(entry, result, test_path, test_sha, evaluate, output)
        chosen = validation[run_id]
        rows.append({
            "dataset": dataset, "condition": condition, "training_loss": condition.split("_")[0],
            "checkpoint_metric": checkpoint_metric(condition), "hard_ratio": hard, "random_ratio": random,
            "seed": seed, "run_id": run_id, "owner": entry["owner"], "best_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"], "elapsed_seconds": result["elapsed_seconds"],
            "validation_roc_auc": chosen["validation_auc"], "validation_accuracy": chosen["validation_accuracy"],
            "validation_weighted_cross_entropy": chosen.get("validation_loss"), "test_roc_auc": metrics["roc_auc"],
            "test_accuracy": metrics["accuracy"], "test_n": metrics["evaluated_count"],
            "source_sha256": result["source_sha256"], "test_sha256": test_sha,
            "checkpoint_sha256": metrics["checkpoint_sha256"], "checkpoint": result["checkpoint"],
        })
        if len(rows) % 24 == 0:
            print(f"Evaluated {len(rows)}/{len(entries)} checkpoints", flush=True)
    grouped = summarize(rows)
    require(len(grouped) == len(entries) // len(SEEDS), "Unexpected grouped summary length")
    seed_maxima = summarize_seed_maxima(rows)
    write_csv(output / "factorial_runs.csv", rows)
    write_csv(output / "factorial_summary.csv", grouped)
    write_csv(output / "factorial_test_seed_maxima.csv", seed_maxima)
    return progress(entries, completed, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()
    status = run(args.plan.resolve(), args.sources.resolve(), args.data_root.resolve(), args.output.resolve(),
                 status_only=args.status_only)
    print(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
