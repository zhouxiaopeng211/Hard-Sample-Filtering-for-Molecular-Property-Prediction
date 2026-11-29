"""Train and test the server-side ablations paired to the selected full-model checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time


HERE = Path(__file__).resolve().parent
DATASETS = ("HIV", "bace", "ABBBP", "clintox")
DATASET_TAGS = {"HIV": "HIV", "bace": "BACE", "ABBBP": "BBBP", "clintox": "CT"}
CONDITIONS = {"old_auc", "new_auc", "new_loss"}
VARIANTS = ("no_ecfp", "no_hsm", "no_cl")
SEEDS = (2026, 2027, 2028)
SOURCE_FILES = ("train.py", "experiment_support.py", "experiment_runner.py", "test.py", "matrix_make.py", "SDF_dispose.py")


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(path):
    return hashlib.sha256("".join(fingerprint(path / name) for name in SOURCE_FILES).encode()).hexdigest()


def dataset_inputs(root, dataset):
    return {
        "train": root / "train" / f"811{dataset}.sdf",
        "validation": root / "validation" / f"{dataset}.sdf",
        "test": root / "test" / f"{dataset}.sdf",
    }


def input_digests(root):
    return {ds: {split: fingerprint(path) for split, path in dataset_inputs(root, ds).items()} for ds in DATASETS}


def run_id(dataset, config, sources, data):
    tag = DATASET_TAGS[dataset]
    signature = {"config": config, "source_sha256": sources, "train": data["train"], "validation": data["validation"]}
    checksum = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    return f'{tag}-H{100*config["hard_ratio"]:g}-R{100*config["random_ratio"]:g}-{config["variant"]}-S{config["seed"]}-{checksum}'


def validate_result(path, entry, plan):
    result = load_json(path)
    dataset, condition = entry["dataset"], entry["condition"]
    data = plan["input_sha256"][dataset]
    require(result["status"] == "training_complete" and result["run_id"] == entry["run_id"]
            and result["dataset"] == dataset and result["config"] == entry["config"]
            and result["source_sha256"] == plan["conditions"][condition]
            and result["train_sha256"] == data["train"] and result["validation_sha256"] == data["validation"],
            f"Result identity differs: {path}")
    checkpoint = Path(result["checkpoint"]).resolve()
    require(checkpoint.is_file() and checkpoint.stat().st_size > 0
            and checkpoint.parent == Path(result["attempt"]).resolve()
            and checkpoint.parent.parent == path.parent.resolve(), f"Missing or misplaced checkpoint: {checkpoint}")
    history = load_json(checkpoint.with_suffix(".history.json"))
    metric = "validation_loss" if condition.endswith("_loss") else "validation_auc"
    require(result.get("checkpoint_metric", "validation_auc") == metric and len(history) == result["epochs_completed"]
            and all(math.isfinite(row[metric]) for row in history), f"Invalid selection metric/history: {path}")
    best = (min if metric == "validation_loss" else max)(history, key=lambda row: row[metric])
    require(best["epoch"] == result["best_epoch"] and best[metric] == result[metric]
            and best["validation_auc"] == result["validation_auc"], f"Checkpoint selection differs: {path}")
    return result


def verify_plan(args):
    plan = load_json(args.plan)
    require(set(plan["datasets"]) == set(DATASETS), "Expected the four campaign datasets")
    require(input_digests(args.data_root) == plan["input_sha256"], "Dataset inputs differ from the manifest")
    require(set(plan["conditions"]) == CONDITIONS, "Expected the three source conditions used by the selected models")
    require({name: source_digest(args.sources / name) for name in CONDITIONS} == plan["conditions"],
            "Source snapshots differ from the manifest")
    seen = set()
    pairs = {}
    for entry in plan["entries"]:
        dataset, condition, config = entry["dataset"], entry["condition"], entry["config"]
        require(entry["owner"] == "remote", "All paired ablations are assigned to the server")
        seed, variant = config["seed"], config["variant"]
        require((dataset, seed, variant) not in seen, "Duplicate ablation identity in manifest")
        seen.add((dataset, seed, variant))
        pair = (condition, {name: value for name, value in config.items() if name != "variant"})
        require(pairs.setdefault((dataset, seed), pair) == pair, "Ablation configuration differs across variants")
        require(entry["run_id"] == run_id(dataset, config, plan["conditions"][condition],
                                          plan["input_sha256"][dataset]), "Run ID differs from manifest")
    expected = {(dataset, seed, variant) for dataset in DATASETS for seed in SEEDS for variant in VARIANTS}
    require(seen == expected, "Expected 36 paired ablation runs")
    return plan


def validate_test(metrics_path, predictions_path, entry, result, plan, test_data):
    metrics = load_json(metrics_path)
    expected = plan["input_sha256"][entry["dataset"]]["test"]
    require(metrics["sdf_sha256"] == expected and metrics["config"] == entry["config"]
            and metrics["best_epoch"] == result["best_epoch"]
            and Path(metrics["checkpoint"]).resolve() == Path(result["checkpoint"]).resolve()
            and Path(metrics["dataset"]).resolve() == test_data.resolve()
            and metrics["evaluated_count"] > 0 and math.isfinite(metrics["roc_auc"])
            and 0 <= metrics["roc_auc"] <= 1
            and predictions_path.is_file() and predictions_path.stat().st_size > 0,
            f"Test evaluation identity differs: {metrics_path}")


def test_one(args, entry, result, plan, report, source, env, log):
    rid = entry["run_id"]
    test_data = dataset_inputs(args.data_root, entry["dataset"])["test"]
    test_output = args.output / "test_results" / rid
    test_output.mkdir(parents=True, exist_ok=True)
    metrics = test_output / "test.metrics.json"
    predictions = test_output / "test.predictions.csv"
    if metrics.is_file() and predictions.is_file():
        validate_test(metrics, predictions, entry, result, plan, test_data)
        return

    with TemporaryDirectory(prefix="evaluation-", dir=test_output) as pending:
        prefix = Path(pending) / "test"
        command = [sys.executable, "-B", "-u", str(source / "test.py"), "--device", "cuda",
                   "--checkpoint", result["checkpoint"], "--data", str(test_data), "--output", str(prefix)]
        test_log = log.with_suffix(".test.log")
        with test_log.open("xb") as stream:
            child = subprocess.Popen(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
            report(rid, {"pid": child.pid, "log": str(test_log), "started": timestamp(),
                         "dataset": entry["dataset"], "condition": entry["condition"],
                         "variant": entry["config"]["variant"], "stage": "test"})
            code = child.wait()
        require(code == 0, f"{rid} test exited {code}: {test_log}")
        pending_metrics = prefix.with_suffix(".metrics.json")
        pending_predictions = prefix.with_suffix(".predictions.csv")
        validate_test(pending_metrics, pending_predictions, entry, result, plan, test_data)
        pending_predictions.replace(predictions)
        pending_metrics.replace(metrics)


def train_one(args, entry, plan, report):
    rid = entry["run_id"]
    result = args.output / rid / "result.json"
    lock = result.parent / ".running.lock"
    if lock.exists():
        import psutil
        try:
            old_pid = int(lock.read_text(encoding="utf-8"))
            if psutil.pid_exists(old_pid):
                process = psutil.Process(old_pid)
                require(not any("experiment_runner.py" in part for part in process.cmdline()),
                        f"Running worker {old_pid} owns {rid}")
        except psutil.NoSuchProcess:
            pass
        lock.unlink()
    cfg = entry["config"]
    spec = args.output / "queue_specs" / f"{rid}.json"
    save_json(spec, {"dataset": entry["dataset"], "config": cfg})
    source = args.sources / entry["condition"]
    log = spec.with_name(f"{rid}.{time.time_ns()}.log")
    env = dict(os.environ, PYTHONHASHSEED=str(cfg["seed"]), OMP_NUM_THREADS=str(cfg["threads"]),
               MKL_NUM_THREADS=str(cfg["threads"]), CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(args.output / "mpl"))
    note = "reused"
    if not result.is_file():
        command = [sys.executable, "-B", "-u", str(source / "experiment_runner.py"), "one",
                   "--root", str(args.data_root), "--output", str(args.output), "--spec", str(spec)]
        with log.open("xb") as stream:
            child = subprocess.Popen(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
            report(rid, {"pid": child.pid, "log": str(log), "started": timestamp(),
                         "dataset": entry["dataset"], "condition": entry["condition"],
                         "variant": cfg["variant"], "stage": "train"})
            code = child.wait()
        require(code == 0, f"{rid} exited {code}: {log}")
        note = "trained"
    training_result = validate_result(result, entry, plan)
    test_one(args, entry, training_result, plan, report, source, env, log)
    return note


def run_queue(args):
    plan = verify_plan(args)
    entries = [entry for entry in plan["entries"] if entry["owner"] == args.owner]
    entries.sort(key=lambda e: (DATASETS.index(e["dataset"]), VARIANTS.index(e["config"]["variant"]),
                                e["config"]["seed"]))
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / f"controller_{args.owner}.lock"
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            if lock_path.stat().st_size == 0:
                lock.write(b"1")
                lock.flush()
                lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute_queue(args, plan, entries)


def execute_queue(args, plan, entries):
    status_lock = threading.Lock()
    status_path = args.output / f"status_{args.owner}.json"
    active = {}
    completed = []
    failures = {}
    started = timestamp()

    def publish(phase):
        save_json(status_path, {"owner": args.owner, "pid": os.getpid(), "phase": phase, "started": started,
                               "updated": timestamp(), "total": len(entries), "active": active,
                               "completed": completed, "failures": failures})

    def report(rid, details):
        with status_lock:
            active[rid] = details
            publish("training")

    publish("training")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = {pool.submit(train_one, args, entry, plan, report): entry["run_id"] for entry in entries}
        for task in as_completed(tasks):
            rid = tasks[task]
            with status_lock:
                active.pop(rid, None)
                try:
                    note = task.result()
                    completed.append(rid)
                except Exception as exc:
                    failures[rid] = str(exc)
                    note = failures[rid]
                publish("training")
                print(timestamp(), rid, note, flush=True)
    publish("failed" if failures else "complete")
    require(not failures, f"{len(failures)} ablation jobs failed; see {status_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run",))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=HERE / "sources")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", choices=("remote",), default="remote")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    for name in ("plan", "sources", "data_root", "output"):
        setattr(args, name, getattr(args, name).resolve())
    require(args.jobs > 0, "Invalid execution parameters")
    run_queue(args)


if __name__ == "__main__":
    main()
