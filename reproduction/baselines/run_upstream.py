"""Fetch, plan, and run the public molecular baseline implementations."""

import argparse
from hashlib import file_digest
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PREPARED = HERE.parent / "inputs" / "external_baselines"
DATASETS = ("ABBBP", "clintox", "HIV", "bace")
SEEDS = (2026, 2027, 2028)
SOURCES = {
    "molclr": ("https://github.com/yuyangw/MolCLR", "3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab"),
    "dgllife": ("https://github.com/awslabs/dgl-lifesci", "20cee8f3a2be314e34c0e696e797884630d0863e"),
    "chemprop": ("https://github.com/chemprop/chemprop", "02c760216ec03488b69b41abe184589b9c996d74"),
}
MODELS = {
    "gcn": ("molclr", "molclr.py"), "gin": ("molclr", "molclr.py"),
    "schnet": ("dgllife", "geometry.py"), "mgcn": ("dgllife", "geometry.py"),
    "dmpnn": ("chemprop", "chemprop_v1.py"),
}


def verify_source(checkout, expected, creation_flags=0):
    command = ["git", "-C", str(checkout)]
    options = {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True,
               "creationflags": creation_flags}
    head = subprocess.run([*command, "rev-parse", "HEAD"], **options)
    if head.returncode:
        raise ValueError(f"Cannot read upstream checkout {checkout}: {head.stderr.strip()}")
    commit = head.stdout.strip()
    if commit != expected:
        raise ValueError(f"{checkout} is at {commit}, expected {expected}")
    diff = subprocess.run([*command, "diff", "--quiet", "HEAD", "--"], **options)
    if diff.returncode == 1:
        raise ValueError(f"Tracked files in upstream checkout {checkout} have changed")
    if diff.returncode:
        raise ValueError(f"Cannot check upstream worktree {checkout}: {diff.stderr.strip()}")


def fetch_sources(args):
    args.upstream.mkdir(parents=True, exist_ok=True)
    for name in args.sources or SOURCES:
        url, commit = SOURCES[name]
        checkout = args.upstream / name
        if not (checkout / ".git").is_dir():
            if checkout.exists() and any(checkout.iterdir()):
                raise FileExistsError(f"Expected a Git checkout or an empty directory: {checkout}")
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
        git = ["git", "-C", str(checkout)]
        has_head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True)
        if has_head.returncode != 0:
            subprocess.run([*git, "fetch", "--depth=1", url, commit], check=True)
            subprocess.run([*git, "checkout", "--quiet", "--detach", commit], check=True)
        verify_source(checkout, commit)
        print(f"{name}: {commit}")


def local_environment(model, dataset):
    env = os.environ.copy()
    if os.name != "nt":
        return env
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    if model in ("schnet", "mgcn"):
        env.setdefault("DGLBACKEND", "pytorch")
    elif model in ("gcn", "gin"):
        env.setdefault("HSFCL_MOLCLR_LOADER_WORKERS", "0")
        env.setdefault("HSFCL_MOLCLR_CACHE_GRAPHS", "1")
    elif dataset == "HIV":
        env.setdefault("HSFCL_CHEMPROP_LOADER_WORKERS", "0")
    return env


def dataset_input(prepared, dataset):
    meta = json.loads((prepared / "metadata.json").read_text(encoding="utf-8"))["datasets"][dataset]
    path = prepared / f"{dataset}.csv"
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != meta["csv_sha256"]:
        raise ValueError(f"Fixed input CSV differs from the export metadata: {path}")
    return path, meta


def plan(args):
    inputs = {}
    selected = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in selected:
        _, info = dataset_input(args.prepared, name)
        inputs[name] = {"csv_sha256": info["csv_sha256"], "splits": info["splits"]}
    jobs = []
    for dataset, model, seed in product(selected, MODELS, SEEDS):
        source, adapter = MODELS[model]
        jobs.append({"dataset": dataset, "model": model, "seed": seed, "source": source,
                     "adapter": f"upstream_adapters/{adapter}"})
    manifest = {
        "dataset": args.dataset, "count": len(jobs), "fixed_inputs": inputs,
        "sources": {name: {"url": url, "commit": commit} for name, (url, commit) in SOURCES.items()},
        "entries": jobs,
    }
    content = json.dumps(manifest, indent=2) + "\n"
    if args.manifest:
        args.manifest.write_text(content, encoding="utf-8")
        print(f"{len(jobs)} runs for {args.dataset}")
        print(args.manifest.resolve())
    else:
        print(content, end="")


def run_adapter(args):
    source_name, module = MODELS[args.model]
    checkout = args.upstream / source_name
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    verify_source(checkout, SOURCES[source_name][1], creation_flags)
    data, _ = dataset_input(args.prepared, args.dataset)
    output = args.output / args.dataset / f"{args.model}-S{args.seed}"
    if args.action == "run" and output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    command = [
        args.python, "-B", "-u", str(HERE / "upstream_adapters" / module),
        "--source", str(checkout), "--data", str(data), "--output", str(output),
        "--seed", str(args.seed), "--model", args.model, "--device", args.device,
    ]
    if args.action == "check":
        command.append("--check")
    subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr,
                   check=True, creationflags=creation_flags,
                   env=local_environment(args.model, args.dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--upstream", type=Path, default=HERE / "upstream")
    parser.add_argument("--output", type=Path, default=HERE / "upstream_results")
    actions = parser.add_subparsers(dest="action", required=True)
    fetcher = actions.add_parser("fetch", help="Fetch the pinned public Git checkouts")
    fetcher.add_argument("--sources", nargs="+", choices=SOURCES, help="Default: all three sources")
    planner = actions.add_parser("plan")
    planner.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    planner.add_argument("--manifest", type=Path)
    for name in ("check", "run"):
        entry = actions.add_parser(name)
        entry.add_argument("--dataset", choices=DATASETS, required=True)
        entry.add_argument("--model", choices=MODELS, required=True)
        entry.add_argument("--seed", type=int, choices=SEEDS, required=True)
        entry.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if name == "check" else "cuda")
        entry.add_argument("--python", default=sys.executable, help="Interpreter for the pinned upstream environment")
    args = parser.parse_args()
    args.prepared, args.upstream, args.output = (path.resolve() for path in
                                                (args.prepared, args.upstream, args.output))
    if args.action == "fetch":
        fetch_sources(args)
    elif args.action == "plan":
        plan(args)
    else:
        run_adapter(args)


if __name__ == "__main__":
    main()
