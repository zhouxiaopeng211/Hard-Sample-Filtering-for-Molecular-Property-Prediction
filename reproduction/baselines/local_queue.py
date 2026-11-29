"""Run a selected queue of graph baselines on a Windows GPU."""

import argparse
from hashlib import file_digest
import json
import math
import os
from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
import time

from run_upstream import DATASETS, HERE, SEEDS


DEPENDENCIES = {
    "gcn": ("molclr_validation_deps",),
    "gin": ("molclr_validation_deps",),
    "dmpnn": ("chemprop_v1_check_deps", "external_baseline_deps"),
    "schnet": ("dgl_windows_baseline_runtime/Lib/site-packages", "chemprop_v1_check_deps"),
    "mgcn": ("dgl_windows_baseline_runtime/Lib/site-packages", "chemprop_v1_check_deps"),
}
GEOMETRY_MODELS = {"schnet", "mgcn"}
GEOMETRY_SPLITS = {
    "ABBBP": {"train": 1575, "val": 197, "test": 198},
    "bace": {"train": 1210, "val": 151, "test": 152},
    "clintox": {"train": 925, "val": 116, "test": 116},
    "HIV": {"train": 32837, "val": 4079, "test": 4094},
}


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def official_result(model, folder):
    if model in ("gcn", "gin"):
        info = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        return float(info["test_roc_auc"])
    if model in GEOMETRY_MODELS:
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        dataset = folder.parent.name
        if (config["model"] != model or config["splits"] != GEOMETRY_SPLITS[dataset]
                or folder.name != f"{model}-S{config['seed']}"
                or Path(config["data"]).stem != dataset
                or config["source_commit"] != "20cee8f3a2be314e34c0e696e797884630d0863e"
                or (folder / "model.pth").stat().st_size == 0):
            raise ValueError(f"Invalid geometry provenance in {folder}")
        matches = re.findall(r"^Test roc_auc_score:\s*(\S+)\s*$",
                             (folder / "eval.txt").read_text(encoding="utf-8"), re.MULTILINE)
        value, = matches
        return float(value)
    import csv

    with (folder / "chemprop" / "test_scores.csv").open(newline="", encoding="utf-8") as f:
        row, = csv.DictReader(f)
    return float(row["Mean auc"])


def refresh_jobs(plan, deps, old, state):
    jobs = json.loads(plan.read_text(encoding="utf-8"))
    if isinstance(jobs, dict):
        jobs = jobs["entries"]
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("The local queue needs a nonempty list of jobs")
    jobkeys = {}
    for job in jobs:
        dataset, model, seed = job["dataset"], job["model"], job["seed"]
        key = f"{dataset}/{model}-S{seed}"
        if dataset not in DATASETS or model not in DEPENDENCIES or seed not in SEEDS or key in jobkeys:
            raise ValueError(f"Invalid or repeated job: {job}")
        jobkeys[key] = job
        if deps is not None:
            for dep in DEPENDENCIES[model]:
                if not (deps / dep).is_dir():
                    raise FileNotFoundError(deps / dep)
    if not state.keys() <= jobkeys.keys():
        raise ValueError("Remove jobs only after the local controller has ended")
    previous_count = len(state)
    for key, job in jobkeys.items():
        if key in state:
            continue
        entry = old.get(key)
        if entry and entry.get("state") == "complete":
            auc = official_result(job["model"], Path(entry["output"]))
            if not math.isfinite(auc) or not 0 <= auc <= 1:
                raise ValueError(f"Invalid completed metric in {entry['output']}")
        else:
            entry = {**job, "state": "pending"}
        state[key] = entry
    return len(state) != previous_count


def run(args):
    root = args.output.resolve()
    deps = args.dependencies.resolve() if args.dependencies else None
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    state_path = root / "queue_status.json"
    old = json.loads(state_path.read_text(encoding="utf-8"))["jobs"] if state_path.is_file() else {}
    state = {
        "pid": os.getpid(),
        "started": timestamp(),
        "jobs": {},
    }
    while True:
        if refresh_jobs(args.plan, deps, old, state["jobs"]):
            save(state_path, state)
        pending = next(((key, entry) for key, entry in state["jobs"].items()
                        if entry["state"] == "pending"), None)
        if pending is None:
            break
        key, entry = pending
        dataset, model, seed = entry["dataset"], entry["model"], str(entry["seed"])
        destination = root
        if (root / key).exists():
            destination = root / "retries" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = destination / key
        tag = re.sub(r"[^A-Za-z0-9_-]", "_", key)
        log = logs / f"{tag}-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
        env = os.environ.copy()
        if deps is not None:
            paths = [str(deps / name) for name in DEPENDENCIES[model]]
            if env.get("PYTHONPATH"):
                paths.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(paths)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        if model in GEOMETRY_MODELS:
            env["DGLBACKEND"] = "pytorch"
        elif model in ("gcn", "gin"):
            # Reuse deterministic upstream graph conversion without recreating
            # Windows worker processes for every training and validation epoch.
            env["HSFCL_MOLCLR_LOADER_WORKERS"] = "0"
            env["HSFCL_MOLCLR_CACHE_GRAPHS"] = "1"
        elif dataset == "HIV":
            # The upstream HIV cutoff disables its large graph cache.
            # Do not spawn eight copies of the dataset on Windows.
            env["HSFCL_CHEMPROP_LOADER_WORKERS"] = "0"
        command = [
            sys.executable, "-B", "-u", str(HERE / "run_upstream.py"), "--output", str(destination),
            "run", "--dataset", dataset, "--model", model, "--seed", seed, "--device", "cuda",
        ]
        clock = time.monotonic()
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, env=env,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            entry.update(state="running", started=timestamp(), pid=process.pid, log=str(log), output=str(folder))
            save(state_path, state)
            print(f"{entry['started']} START {key} PID {process.pid}", flush=True)
            code = process.wait()
        entry.update(ended=timestamp(), elapsed_seconds=round(time.monotonic() - clock, 2), exit_code=code)
        try:
            if code != 0:
                raise RuntimeError(f"Process exit status {code}")
            auc = official_result(model, folder)
            if not math.isfinite(auc) or not 0 <= auc <= 1:
                raise ValueError(f"Invalid Test ROC-AUC: {auc}")
            entry.update(state="complete", test_roc_auc=auc)
            if model in GEOMETRY_MODELS:
                with (folder / "model.pth").open("rb") as checkpoint:
                    entry["checkpoint_sha256"] = file_digest(checkpoint, "sha256").hexdigest()
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            entry.update(state="failed", error=str(exc))
        save(state_path, state)
        print(f"{entry['ended']} {entry['state'].upper()} {key} {entry['elapsed_seconds']:.1f}s", flush=True)
    state["ended"] = timestamp()
    save(state_path, state)
    return int(any(entry["state"] != "complete" for entry in state["jobs"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="A manifest object or a list of its entries")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path, help="Optional root of the original dependency overlays")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The queue uses Windows file locks. Use run_upstream.py to dispatch individual runs.")
    import msvcrt

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / "local_gpu.lock").open("ab+") as gpu, (args.output / "controller.lock").open("ab+") as jobs:
        for lock in (gpu, jobs):
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("A local baseline controller is already active") from exc
        return run(args)


if __name__ == "__main__":
    sys.exit(main())
