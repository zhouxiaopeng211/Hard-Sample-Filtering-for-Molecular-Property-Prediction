"""Run MolCLR's released FineTune and GCN/GIN classes on our fixed split.

The upstream checkout is pinned below. Its README lists Python 3.7,
PyTorch 1.7.1, PyG 1.6.3, torch-sparse, torch-scatter and TensorBoard.
Matching torch-sparse/scatter wheels are also available for Torch 2.10/cu128.
This adapter handles CSV input, split indices, seed and output location.
"""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys


COMMIT = "3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab"
SPLITS = ("train", "val", "test")
SOURCE_FILES = (
    "finetune.py", "config_finetune.yaml", "dataset/dataset_test.py",
    "models/gcn_finetune.py", "models/ginet_finetune.py",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_upstream(source):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", *SOURCE_FILES]).returncode
    if revision != COMMIT or changes:
        raise ValueError(f"Expected unmodified MolCLR source at {COMMIT}: {source}")
    sys.path.insert(0, str(source))
    try:
        trainer = importlib.import_module("finetune")
        graphs = importlib.import_module("dataset.dataset_test")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MolCLR requires its source dependencies, including TensorBoard and "
            "torch-scatter and torch-sparse wheels matching the installed PyTorch."
        ) from exc
    if Path(trainer.__file__).resolve() != source / "finetune.py":
        raise ValueError("The loaded trainer is outside the pinned MolCLR checkout")
    return trainer, graphs


def read_split(data):
    metadata = json.loads(data.with_name("metadata.json").read_text(encoding="utf-8"))
    expected = metadata["datasets"][data.stem]
    digest = sha256(data)
    if digest != expected["csv_sha256"]:
        raise ValueError(f"Frozen CSV digest mismatch: {data}")
    with data.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_split = {split: [] for split in SPLITS}
    seen = set()
    for i, row in enumerate(rows):
        record_id, split = row["record_id"], row["split"]
        if record_id in seen or not row["smiles"] or row["label"] not in ("0", "1"):
            raise ValueError(f"Invalid frozen row: {record_id}")
        seen.add(record_id)
        by_split[split].append(i)
    for split, indices in by_split.items():
        counts = expected["splits"][split]
        positive = sum(rows[i]["label"] == "1" for i in indices)
        if len(indices) != counts["records"] or positive != counts["positives"]:
            raise ValueError(f"Frozen split count does not match metadata: {split}")
        if not 0 < positive < len(indices):
            raise ValueError(f"ROC-AUC requires both classes: {split}")
    return rows, by_split, digest


class MolCLRBondTypes(list):
    """Use the single-bond feature slot for directional coordinate bonds."""

    def index(self, value, *args):
        from rdkit.Chem.rdchem import BondType

        return super().index(BondType.SINGLE if value == BondType.DATIVE else value, *args)


class FrozenGraphs:
    def __init__(self, graphs, rows, *, cache=False):
        # The public CSV parser skips the first data row. Supply every input row
        # directly while retaining the original MolTestDataset graph conversion.
        self.graphs = graphs.MolTestDataset.__new__(graphs.MolTestDataset)
        self.graphs.task = "classification"
        self.graphs.smiles_data = [row["smiles"] for row in rows]
        self.graphs.labels = [int(row["label"]) for row in rows]
        self.record_ids = [row["record_id"] for row in rows]
        self.cache = {} if cache else None
        self.dative_indices = frozenset(
            i for i, row in enumerate(rows) if "->" in row["smiles"] or "<-" in row["smiles"]
        )

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        from dataset import dataset_test

        if self.cache is not None and index in self.cache:
            return self.cache[index]
        saved_types = dataset_test.BOND_LIST
        if index in self.dative_indices:
            dataset_test.BOND_LIST = MolCLRBondTypes(saved_types)
        try:
            graph = self.graphs[index]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"MolCLR graph conversion failed for {self.record_ids[index]}") from exc
        finally:
            dataset_test.BOND_LIST = saved_types
        # For an isolated atom the upstream tensor has shape [0]. Its
        # 2-column bond feature schema is retained by giving it shape [0, 2].
        graph.edge_attr = graph.edge_attr.reshape(-1, 2)
        if graph.x[:, 1].max().item() >= 3:
            raise ValueError(f"MolCLR has no embedding for the chirality of {self.record_ids[index]}")
        if self.cache is not None:
            self.cache[index] = graph
        return graph


class FrozenLoaders:
    def __init__(self, dataset, indices, config):
        self.dataset, self.indices, self.config = dataset, indices, config

    def get_data_loaders(self):
        from dataset.dataset_test import DataLoader, SubsetRandomSampler

        return tuple(
            DataLoader(self.dataset, batch_size=self.config["batch_size"],
                       sampler=SubsetRandomSampler(self.indices[split]),
                       num_workers=self.config["dataset"]["num_workers"], drop_last=False)
            for split in SPLITS
        )


def configure(source, algorithm, dataset, data, device):
    import yaml

    config = yaml.safe_load((source / "config_finetune.yaml").read_text(encoding="utf-8"))
    config.update(task_name=dataset, model_type=algorithm, fine_tune_from="random_init",
                  gpu="cuda:0" if device == "cuda" else "cpu")
    config["dataset"].update(data_path=str(data), task="classification", target="label")
    workers = os.environ.get("HSFCL_MOLCLR_LOADER_WORKERS")
    if workers is not None:
        config["dataset"]["num_workers"] = int(workers)
        if config["dataset"]["num_workers"] < 0:
            raise ValueError("HSFCL_MOLCLR_LOADER_WORKERS must be nonnegative")
    return config


def check_forward(dataset, indices, config, model):
    import torch
    from torch_geometric.data import Batch

    model_module = importlib.import_module("models.ginet_finetune" if model == "gin" else "models.gcn_finetune")
    model_type = model_module.GINet if model == "gin" else model_module.GCN
    # The official trainer uses the same constructor and config.
    net = model_type("classification", **config["model"]).eval()
    probe_indices = [indices[split][0] for split in SPLITS]
    probe_indices.extend(sorted(dataset.dative_indices))
    batch = Batch.from_data_list([dataset[i] for i in probe_indices])
    with torch.no_grad():
        _, logits = net(batch)
    if logits.shape != (len(probe_indices), 2) or not torch.isfinite(logits).all():
        raise ValueError("MolCLR source model produced invalid two-class logits")


def run(source, model, data, out, seed, device, *, check=False):
    import numpy as np
    import torch
    import yaml

    source, data, out = (Path(p).resolve() for p in (source, data, out))
    trainer, upstream_graphs = load_upstream(source)
    rows, indices, digest = read_split(data)
    config = configure(source, model, data.stem, data, device)
    cache = os.environ.get("HSFCL_MOLCLR_CACHE_GRAPHS") == "1" and config["dataset"]["num_workers"] == 0
    dataset = FrozenGraphs(upstream_graphs, rows, cache=cache)
    result = {"model": model, "dataset": data.stem, "seed": seed, "source_commit": COMMIT,
              "csv_sha256": digest, "split_counts": {s: len(v) for s, v in indices.items()},
              "loader_workers": config["dataset"]["num_workers"], "cached_upstream_graphs": cache,
              "dative_input_rows": [dataset.record_ids[i] for i in sorted(dataset.dative_indices)]}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if check:
        check_forward(dataset, indices, config, model)
        return dict(result, status="forward_checked")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config_finetune.yaml"
    if config_path.exists():
        raise FileExistsError(f"Choose a fresh MolCLR run directory: {out}")
    if (out / "ckpt" / config["fine_tune_from"] / "checkpoints" / "model.pth").exists():
        raise FileExistsError(f"Unexpected pretrained weights in the output directory: {out}")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    previous_directory = Path.cwd()
    os.chdir(out)
    try:
        fit = trainer.FineTune(FrozenLoaders(dataset, indices, config), config)
        try:
            fit.train()
            test_auc = float(fit.roc_auc)
            checkpoint = (out / fit.writer.log_dir / "checkpoints" / "model.pth").resolve()
        finally:
            fit.writer.close()
    finally:
        os.chdir(previous_directory)
    if not checkpoint.is_file() or not math.isfinite(test_auc) or not 0 <= test_auc <= 1:
        raise ValueError("Missing MolCLR checkpoint or invalid upstream Test ROC-AUC")
    result.update(status="complete", test_roc_auc=test_auc, checkpoint=checkpoint.relative_to(out).as_posix(),
                  checkpoint_sha256=sha256(checkpoint))
    pending = out / "result.tmp"
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(out / "result.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("gcn", "gin"), required=True)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check", action="store_true", help="Validate input and run a CPU forward pass")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.model, args.data, args.output, args.seed, args.device,
                         check=args.check), indent=2))


if __name__ == "__main__":
    main()
