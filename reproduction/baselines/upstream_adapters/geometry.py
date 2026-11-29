"""Adapt fixed molecular splits to upstream DGL-LifeSci SchNet and MGCN."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
from rdkit import Chem
import torch
from conformer_input import conformer, geometry_exclusions


SOURCE_COMMIT = "20cee8f3a2be314e34c0e696e797884630d0863e"
SPLITS = ("train", "val", "test")


def read_splits(path):
    """Read the frozen split assignments exactly as supplied by the launcher."""
    rows = {name: [] for name in SPLITS}
    record_ids = set()
    exclusions = geometry_exclusions(path)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            record_id = row["record_id"]
            if record_id in record_ids or row["label"] not in {"0", "1"}:
                raise ValueError(f"Unexpected repeated record or label: {record_id}")
            record_ids.add(record_id)
            if record_id in exclusions:
                continue
            rows[row["split"]].append(row)
    if not exclusions.keys() <= record_ids:
        raise ValueError(f"Some approved geometry exclusions are absent from {path}")
    for name, members in rows.items():
        if {row["label"] for row in members} != {"0", "1"}:
            raise ValueError(f"Both classes are required in {name}")
    return rows


def graph_arrays(row, cache, complete_graph):
    mol = Chem.MolFromSmiles(row["smiles"])
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid molecule: {row['record_id']}")
    pos = conformer(mol, row["record_id"], cache)
    if pos.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(pos).all():
        raise ValueError(f"Invalid coordinates: {row['record_id']}")
    atom_types = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    if min(atom_types) < 1 or max(atom_types) >= 100:
        raise ValueError(f"Atomic number outside the model input vocabulary: {row['record_id']}")
    graph = complete_graph(mol, canonical_atom_order=False)
    src, dst = (index.numpy() for index in graph.edges())
    fragments = np.empty(mol.GetNumAtoms(), dtype=np.int64)
    for index, atom_indices in enumerate(Chem.GetMolFrags(mol)):
        fragments[list(atom_indices)] = index
    # Separately embedded fragments have unrelated coordinate origins.
    within = fragments[src] == fragments[dst]
    src, dst = src[within], dst[within]
    if not len(src):
        # A graph of entirely isolated ions needs a nonempty edge tensor in MGCN.
        src = dst = np.arange(mol.GetNumAtoms())
    distances = np.linalg.norm(pos[src] - pos[dst], axis=1).reshape(-1, 1)
    return row["smiles"], np.asarray(atom_types, dtype=np.uint8), src, dst, distances, float(row["label"])


def materialize_graph(arrays, dgl):
    smiles, atom_types, src, dst, distances, label = arrays
    graph = dgl.graph((src, dst), num_nodes=len(atom_types), idtype=torch.int64)
    graph.ndata["atom_type"] = torch.tensor(atom_types, dtype=torch.int64)
    graph.edata["distance"] = torch.from_numpy(distances)
    return smiles, graph, torch.tensor([label], dtype=torch.float32)


def graph_row(row, cache, complete_graph, dgl):
    return materialize_graph(graph_arrays(row, cache, complete_graph), dgl)


class CompactGeometryDataset:
    """Hold graph arrays and rebuild each DGL graph when the loader requests it."""

    def __init__(self, rows, cache, complete_graph, dgl):
        self.dgl = dgl
        self.inputs = []
        for row in rows:
            smiles, atom_types, src, dst, distances, label = graph_arrays(row, cache, complete_graph)
            # The vectors contain offsets into one molecule with at most a few
            # hundred atoms. Rebuild the graph with upstream's int64 IDs.
            self.inputs.append((smiles, atom_types, src.astype(np.int32), dst.astype(np.int32), distances, label))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return materialize_graph(self.inputs[index], self.dgl)


def load_upstream(source):
    example = source / "examples" / "property_prediction" / "moleculenet"
    if not (source / "python" / "dgllife").is_dir() or not (example / "classification.py").is_file():
        raise ValueError(f"Expected the DGL-LifeSci v0.3.2 checkout at {source}")
    sys.path[:0] = [str(source / "python"), str(example)]
    os.environ.setdefault("DGLBACKEND", "pytorch")
    import dgl
    from dgllife.model import MGCNPredictor, SchNetPredictor
    from dgllife.utils import mol_to_complete_graph

    spec = spec_from_file_location("dgllife_moleculenet_classification", example / "classification.py")
    classification = module_from_spec(spec)
    spec.loader.exec_module(classification)
    models = {"schnet": SchNetPredictor, "mgcn": MGCNPredictor}
    return classification, models, mol_to_complete_graph, dgl


def required_edge_types(data):
    """Check that the published unordered-pair index fits its embedding."""
    largest = 0
    for members in data:
        for _, graph, _ in members:
            src, dst = graph.edges()
            types = graph.ndata["atom_type"]
            left, right = types[src], types[dst]
            indices = left * right + (torch.abs(left - right) - 1).square() // 4
            largest = max(largest, int(indices.max()))
    return largest + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--model", choices=("schnet", "mgcn"), required=True)
    parser.add_argument("--check", action="store_true", help="Validate data and a forward pass without training")
    args = parser.parse_args()
    rows = read_splits(args.data)
    classification, models, complete_graph, dgl = load_upstream(args.source.resolve())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dgl.seed(args.seed)
    cache = args.data.parent / "geometry_cache"
    if args.check:
        rows = {split: [next(row for row in members if row["label"] == label)
                        for label in ("0", "1")] for split, members in rows.items()}
    compact_input = False
    available_memory = None
    if os.name == "nt" and args.data.stem == "HIV" and not args.check:
        import psutil

        available_memory = psutil.virtual_memory().available
        # A sampled eager HIV load projects to about 0.9 GiB of graph storage.
        # Leave margin for allocator growth and other Windows processes.
        compact_input = available_memory < 3 * 2**30
    if compact_input:
        data = [CompactGeometryDataset(rows[split], cache, complete_graph, dgl) for split in SPLITS]
    else:
        data = [[graph_row(row, cache, complete_graph, dgl) for row in rows[split]] for split in SPLITS]
    model_kwargs = {"n_tasks": 1}
    if args.model == "mgcn":
        model_kwargs["num_edge_types"] = max(3000, required_edge_types(data))
    model = models[args.model](**model_kwargs).to(args.device)

    if args.check:
        batch_data = [record for members in data for record in members]
        _, batch, _, _ = classification.collate_molgraphs(batch_data)
        batch = batch.to(args.device)
        model.eval()
        with torch.inference_mode():
            logits = model(batch, batch.ndata["atom_type"], batch.edata["distance"])
        if logits.shape != (len(batch_data), 1) or not torch.isfinite(logits).all():
            raise ValueError("Invalid output of the upstream model forward check")
        print(f"{args.model}: checked {len(batch_data)} records from fixed splits")
        return

    args.output.mkdir(parents=True, exist_ok=False)
    # Retain Alchemy's SchNet/MGCN sample-training batch size, LR and function
    # epoch default. DGL-LifeSci's binary MoleculeNet trainer supplies Adam and
    # BCE; its four standard MPNN dataset configs all use patience 30.
    config = {"batch_size": 20, "lr": 1e-4, "weight_decay": 0, "patience": 30}
    train_args = {"model": args.model, "n_tasks": 1, "pretrain": False, "num_epochs": 80,
                  "num_workers": 0, "print_every": 20, "device": torch.device(args.device),
                  "metric": "roc_auc_score", "result_path": str(args.output),
                  # Only bypass feature-channel inference in the upstream example.
                  "featurizer_type": "pre_train"}

    def predict(settings, network, graph):
        graph = graph.to(settings["device"])
        return network(graph, graph.ndata["atom_type"], graph.edata["distance"])

    (args.output / "adapter_config.json").write_text(json.dumps({
        "source_commit": SOURCE_COMMIT, "seed": args.seed, "data": str(args.data.resolve()),
        "splits": {key: len(value) for key, value in rows.items()}, "model": args.model,
        "excluded_records": geometry_exclusions(args.data),
        "model_kwargs": model_kwargs, "device": args.device, "num_epochs": train_args["num_epochs"],
        "compact_input": compact_input,
        "available_host_memory_bytes": available_memory,
        **config,
    }, indent=2) + "\n", encoding="utf-8")
    # The released MoleculeNet CLI only dispatches 2D model names. Inject the
    # two native model classes and their feature arguments without replacing
    # upstream training, AUC evaluation, early stopping, or checkpointing.
    with patch.object(classification, "load_model", return_value=model), patch.object(classification, "predict", predict):
        classification.main(train_args, config, *data)


if __name__ == "__main__":
    main()
