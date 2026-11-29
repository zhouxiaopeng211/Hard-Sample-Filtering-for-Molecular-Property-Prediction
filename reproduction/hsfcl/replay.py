"""Verify and replay the HSFCL experiments with the original training and test code."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_ROOT = Path(__file__).resolve().parent
SUITES = ("final_full", "paired_ablation", "abbbp_bace_factorial", "clintox_factorial", "hiv_factorial")
DATASET_TAGS = {"ABBBP": "BBBP", "bace": "BACE", "clintox": "CT", "HIV": "HIV"}
SOURCE_FILES = ("train.py", "experiment_support.py", "experiment_runner.py", "test.py", "matrix_make.py", "SDF_dispose.py")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@cache
def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def split_path(root, dataset, split):
    filename = f"811{dataset}.sdf" if split == "train" else f"{dataset}.sdf"
    return root / split / filename


def expected_run_id(entry, plan):
    dataset = entry["dataset"]
    config = entry["config"]
    signature = {
        "config": config,
        "source_sha256": plan["conditions"][entry["condition"]],
        "train": plan["input_sha256"][dataset]["train"],
        "validation": plan["input_sha256"][dataset]["validation"],
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    variant = f'-{config["variant"]}' if config["variant"] != "full" else ""
    return (f'{DATASET_TAGS[dataset]}-H{100 * config["hard_ratio"]:g}-R{100 * config["random_ratio"]:g}'
            f'{variant}-S{config["seed"]}-{digest}')


def verify_plan(plan, entries, args):
    all_ids = [entry["run_id"] for entry in plan["entries"]]
    check(len(set(all_ids)) == len(all_ids), "Duplicate run IDs in plan")
    for entry in entries:
        check(entry["run_id"] == expected_run_id(entry, plan), f'Invalid run ID: {entry["run_id"]}')
    for condition in sorted({entry["condition"] for entry in entries}):
        source = DEFAULT_ROOT / "sources" / condition
        digests = "".join(fingerprint(source / name) for name in SOURCE_FILES)
        actual = hashlib.sha256(digests.encode()).hexdigest()
        check(actual == plan["conditions"][condition], f"Frozen source mismatch: {condition}")
    for dataset in sorted({entry["dataset"] for entry in entries}):
        splits = ("test",) if args.action == "evaluate" else ("train", "validation", "test")
        for split in splits:
            path = split_path(args.data_root, dataset, split)
            check(fingerprint(path) == plan["input_sha256"][dataset][split], f"Data mismatch: {path}")
        if args.action != "evaluate":
            for label in (0, 1):
                name = f"811{dataset}_similarity_active_{label}.csv"
                path = args.data_root / "matrix" / name
                check(fingerprint(path) == plan["matrix_sha256"][name], f"Matrix mismatch: {path}")


def checkpoint_file(entry, args, checkpoints):
    run_id = entry["run_id"]
    check(run_id in checkpoints, f"No published checkpoint for {run_id}. Select final_full or paired_ablation.")
    record = checkpoints[run_id]
    path = args.weights_root / record["weight"]
    check(path.stat().st_size == record["weight_bytes"], f"Checkpoint size mismatch: {path}")
    check(fingerprint(path) == record["sha256"], f"Checkpoint hash mismatch: {path}")
    return path


def run_frozen(source, arguments, entry, output):
    config = entry["config"]
    environment = dict(
        os.environ,
        PYTHONHASHSEED=str(config["seed"]),
        OMP_NUM_THREADS=str(config["threads"]),
        MKL_NUM_THREADS=str(config["threads"]),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONUTF8="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(output / "mpl"),
    )
    subprocess.run([sys.executable, "-B", "-u", *arguments], cwd=source, env=environment, check=True)


def evaluate(source, entry, checkpoint, root, output, device):
    run_id = entry["run_id"]
    prefix = output / "test_results" / run_id / "test"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    test_file = split_path(root, entry["dataset"], "test")
    run_frozen(source, ["test.py", "--checkpoint", str(checkpoint), "--data", str(test_file),
                        "--device", device, "--output", str(prefix)], entry, output)
    return read_json(prefix.with_suffix(".metrics.json"))


def replay_one(entry, args, plan, checkpoints):
    dataset = entry["dataset"]
    condition = entry["condition"]
    run_id = entry["run_id"]
    source = DEFAULT_ROOT / "sources" / condition
    if args.action == "evaluate":
        path = checkpoint_file(entry, args, checkpoints)
        evaluation = evaluate(source, entry, path, args.data_root, args.output, args.eval_device)
        expected = checkpoints[run_id]
        check(evaluation["evaluated_count"] == expected["test_n"], f"Test sample count mismatch: {run_id}")
        print(f'{run_id} Test ROC-AUC {evaluation["roc_auc"]:.8f} (recorded {expected["test_roc_auc"]:.8f})', flush=True)
        return

    config = entry["config"]
    spec = args.output / "specs" / f"{run_id}.json"
    spec.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text(json.dumps({"dataset": dataset, "config": config}, indent=2) + "\n", encoding="utf-8")
    output = args.output / "local_runs"
    run_frozen(source, ["experiment_runner.py", "one", "--root", str(args.data_root),
                        "--output", str(output), "--spec", str(spec)], entry, args.output)
    result = read_json(output / run_id / "result.json")
    check(result["status"] == "training_complete" and result["run_id"] == run_id
          and result["source_sha256"] == plan["conditions"][condition] and result["config"] == config,
          f"Run result mismatch: {run_id}")
    if args.test:
        evaluate(source, entry, Path(result["checkpoint"]), args.data_root, args.output, args.eval_device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "train", "evaluate"))
    parser.add_argument("--suite", choices=SUITES, default="final_full")
    parser.add_argument("--dataset", choices=tuple(DATASET_TAGS), action="append", help="May be repeated")
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), action="append", help="May be repeated")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT.parent / "inputs" / "hsfcl")
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_ROOT.parent / "the_end_pth")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent jobs on the devices visible to PyTorch")
    parser.add_argument("--eval-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--test", action="store_true", help="Evaluate the newly trained checkpoints")
    parser.add_argument("--verify-weights", action="store_true", help="With verify, check the published checkpoint files")
    args = parser.parse_args()
    if (args.test and args.action != "train") or (args.verify_weights and args.action != "verify"):
        parser.error("--test applies to train, and --verify-weights applies to verify")
    if args.jobs < 1:
        parser.error("--jobs must be at least one")
    args.output = (args.output or (Path("runs") / args.suite)).resolve()
    args.data_root = args.data_root.resolve()
    args.weights_root = args.weights_root.resolve()

    plan = read_json(DEFAULT_ROOT / "plans" / f"{args.suite}.json")
    entries = [entry for entry in plan["entries"] if (not args.dataset or entry["dataset"] in args.dataset)
               and (not args.seed or entry["config"]["seed"] in args.seed)]
    if not entries:
        parser.error("No runs match the requested dataset and seed in this suite")
    if args.action == "evaluate" or args.verify_weights:
        checksuites = ("final_full", "paired_ablation")
        if args.suite not in checksuites:
            parser.error("Published checkpoints are indexed by the final_full and paired_ablation suites")
    verify_plan(plan, entries, args)
    checkpoints = read_json(DEFAULT_ROOT / "plans" / "checkpoints.json")
    if args.action == "verify":
        if args.verify_weights:
            for entry in entries:
                checkpoint_file(entry, args, checkpoints)
        print(f"Verified {len(entries)} run(s) in {args.suite}")
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for _ in pool.map(lambda entry: replay_one(entry, args, plan, checkpoints), entries):
            pass


if __name__ == "__main__":
    main()
