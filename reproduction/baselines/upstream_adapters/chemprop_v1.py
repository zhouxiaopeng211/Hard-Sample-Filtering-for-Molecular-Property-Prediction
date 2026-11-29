"""Pass three fixed CSVs to the official Chemprop v1 training entry point."""

import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory


def split_input(path, output):
    groups = {"train": [], "val": [], "test": []}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["split"]].append((row["smiles"], int(row["label"])))
    for split, items in groups.items():
        if {label for _, label in items} != {0, 1}:
            raise ValueError(f"Expected both labels in {split}")
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("smiles", "label"))
            writer.writerows(items)
    return groups


def upstream_args(args, inputs, save_dir):
    options = [
        "--data_path", str(inputs / "train.csv"),
        "--separate_val_path", str(inputs / "val.csv"),
        "--separate_test_path", str(inputs / "test.csv"),
        "--smiles_columns", "smiles", "--target_columns", "label",
        "--dataset_type", "classification", "--seed", str(args.seed),
        "--pytorch_seed", str(args.seed), "--save_dir", str(save_dir),
        "--save_smiles_splits", "--save_preds",
        *(["--no_cuda"] if args.device == "cpu" else ["--gpu", "0"]),
    ]
    workers = os.environ.get("HSFCL_CHEMPROP_LOADER_WORKERS")
    if workers is not None:
        count = int(workers)
        if count < 0:
            raise ValueError("HSFCL_CHEMPROP_LOADER_WORKERS must be nonnegative")
        options.extend(("--num_workers", str(count)))
    return options


def check_inputs(cli, groups):
    from chemprop.args import TrainArgs
    from chemprop.data import get_data

    parsed = TrainArgs().parse_args(cli)
    for split, path in zip(groups, (parsed.data_path, parsed.separate_val_path, parsed.separate_test_path)):
        dataset = get_data(path=path, args=parsed)
        observed = [(point.smiles[0], int(point.targets[0])) for point in dataset]
        if observed != groups[split]:
            raise ValueError(f"Chemprop parsed different molecules, labels or order in {split}")
    print(json.dumps({split: len(rows) for split, rows in groups.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("dmpnn",), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    entry = source / "train.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Chemprop v1 training script missing: {entry}")
    sys.path.insert(0, str(source))
    import numpy as np

    # Chemprop v1 uses this warning class at import time. NumPy 2 moved it.
    if not hasattr(np, "VisibleDeprecationWarning"):
        np.VisibleDeprecationWarning = np.exceptions.VisibleDeprecationWarning
    if args.check:
        with TemporaryDirectory() as pending:
            directory = Path(pending)
            groups = split_input(args.data, directory)
            check_inputs(upstream_args(args, directory, directory / "model"), groups)
        return
    inputs = output / "upstream_input"
    inputs.mkdir(parents=True, exist_ok=False)
    groups = split_input(args.data, inputs)
    cli = upstream_args(args, inputs, output / "chemprop")
    check_inputs(cli, groups)
    # The v1 trainer reloads its own checkpoint, which includes an argparse Namespace.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.argv = [str(entry), *cli]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
