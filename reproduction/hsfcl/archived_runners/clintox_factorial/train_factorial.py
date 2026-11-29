"""Plan and run the full two-by-two checkpoint comparison for ClinTox."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


HERE = Path(__file__).resolve().parent
DATASETS = ("clintox",)
SEEDS = (2026, 2027, 2028)
RATIOS = tuple(product((0.1, 0.3, 0.5), (0, 0.25, 0.5)))
ARCHIVES = {
    "old_auc": "local_20261127_old_sign_144",
    "old_loss": "local_20261127_abbbp_validation_loss",
    "new_auc": "local_20261126",
}
CONDITIONS = (*ARCHIVES, "new_loss")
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


def matrix_digests(root):
    names = [f"811clintox_similarity_active_{label}.csv" for label in (0, 1)]
    return {name: fingerprint(root / "matrix" / name) for name in names}


def run_id(dataset, config, sources, data):
    tag = "CT"
    signature = {"config": config, "source_sha256": sources, "train": data["train"], "validation": data["validation"]}
    checksum = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    return f'{tag}-H{100*config["hard_ratio"]:g}-R{100*config["random_ratio"]:g}-S{config["seed"]}-{checksum}'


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


def create_plan(args):
    archive_root = args.data_root / "experiments"
    original = load_json(archive_root / ARCHIVES["old_auc"] / "campaign.json")
    data = input_digests(args.data_root)
    require(data == {ds: original["input_sha256"][ds] for ds in DATASETS}, "Data differs from the reference splits")
    sources = {name: source_digest(args.sources / name) for name in CONDITIONS}
    require(len(set(sources.values())) == len(CONDITIONS), "Each condition must use distinct source")
    for condition, folder in ARCHIVES.items():
        recorded = load_json(archive_root / folder / "campaign.json")
        require(recorded["source_sha256"] == sources[condition], f"Historical source changed: {condition}")
    plan = {"datasets": DATASETS, "seeds": SEEDS, "conditions": sources, "input_sha256": data, "matrix_sha256": matrix_digests(args.data_root), "entries": []}
    for dataset, condition in product(DATASETS, CONDITIONS):
        pending = []
        for (h, r), seed in product(RATIOS, SEEDS):
            cfg = {**original["base_config"], "variant": "full", "hard_ratio": h, "random_ratio": r, "seed": seed}
            rid = run_id(dataset, cfg, sources[condition], data[dataset])
            entry = {"dataset": dataset, "condition": condition, "config": cfg, "run_id": rid, "owner": "local"}
            plan["entries"].append(entry)
            if condition in ARCHIVES:
                path = archive_root / ARCHIVES[condition] / rid / "result.json"
                if path.is_file():
                    validate_result(path, entry, plan)
                    entry.update(owner="existing", result_path=str(path.resolve()))
                    continue
            pending.append(entry)
        # Spread each dataset and condition across both GPUs. Keep matching missing seeds
        # on the same GPU where the seed/ratio schedules allow it.
        def dispatch_order(entry):
            cfg = entry["config"]
            key = (dataset, cfg["seed"], cfg["hard_ratio"], cfg["random_ratio"])
            return hashlib.sha256(repr(key).encode()).digest()
        for entry in sorted(pending, key=dispatch_order)[:round(len(pending) * args.remote_share)]:
            entry["owner"] = "remote"
    require(len(plan["entries"]) == len({entry["run_id"] for entry in plan["entries"]}) == 108, "Incomplete or duplicate grid")
    current = json.loads(json.dumps(plan))
    if args.plan.is_file():
        require(load_json(args.plan) == current, "Existing manifest differs; use its established assignments")
    else:
        save_json(args.plan, current)
    for dataset in DATASETS:
        for condition in CONDITIONS:
            entries = [e for e in plan["entries"] if (e["dataset"], e["condition"]) == (dataset, condition)]
            print(dataset, condition, {owner: sum(e["owner"] == owner for e in entries) for owner in ("existing", "local", "remote")})


def verify_plan(args):
    plan = load_json(args.plan)
    require(input_digests(args.data_root) == plan["input_sha256"], "Dataset inputs differ from the manifest")
    require(matrix_digests(args.data_root) == plan["matrix_sha256"], "Similarity matrices differ from the manifest")
    require({name: source_digest(args.sources / name) for name in CONDITIONS} == plan["conditions"],
            "Source snapshots differ from the manifest")
    for entry in plan["entries"]:
        dataset, condition = entry["dataset"], entry["condition"]
        require(entry["run_id"] == run_id(dataset, entry["config"], plan["conditions"][condition],
                                          plan["input_sha256"][dataset]), "Run ID differs from manifest")
    return plan


def train_one(args, entry, plan, report):
    rid = entry["run_id"]
    result = args.output / rid / "result.json"
    if result.is_file():
        validate_result(result, entry, plan)
        return "reused"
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
    command = [sys.executable, "-B", "-u", str(source / "experiment_runner.py"), "one",
               "--root", str(args.data_root), "--output", str(args.output), "--spec", str(spec)]
    with log.open("xb") as stream:
        child = subprocess.Popen(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
        report(rid, {"pid": child.pid, "log": str(log), "started": timestamp(),
                     "dataset": entry["dataset"], "condition": entry["condition"]})
        code = child.wait()
    require(code == 0, f"{rid} exited {code}: {log}")
    validate_result(result, entry, plan)
    return "trained"


def run_queue(args):
    plan = verify_plan(args)
    entries = [entry for entry in plan["entries"] if entry["owner"] == args.owner]
    entries.sort(key=lambda e: (DATASETS.index(e["dataset"]), e["config"]["seed"], e["config"]["hard_ratio"],
                                e["config"]["random_ratio"], CONDITIONS.index(e["condition"])))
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
    require(not failures, f"{len(failures)} training jobs failed; see {status_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=HERE / "sources")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--owner", choices=("local", "remote"), default="local")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--remote-share", type=float, default=0.62)
    args = parser.parse_args()
    for name in ("plan", "sources", "data_root", "output"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    require(0 <= args.remote_share <= 1 and args.jobs > 0, "Invalid execution parameters")
    if args.action == "plan":
        create_plan(args)
    else:
        require(args.output is not None, "--output is required for training")
        run_queue(args)


if __name__ == "__main__":
    main()
