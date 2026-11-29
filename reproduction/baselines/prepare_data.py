"""Export the frozen HSFCL SDF splits for molecular classification baselines."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold


HERE = Path(__file__).resolve().parent
REPRODUCTION = HERE.parent
DEFAULT_SDF_ROOT = REPRODUCTION / "inputs" / "hsfcl"
DEFAULT_PREPARED = REPRODUCTION / "inputs" / "external_baselines"
DATASETS = ("ABBBP", "clintox", "HIV", "bace")
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}
FROZEN_MANIFEST = REPRODUCTION / "hsfcl" / "plans" / "paired_ablation.json"
CSV_COLUMNS = ("record_id", "split", "smiles", "label")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_dataset(ours: Path, destination: Path, dataset: str, expected_sha256: dict) -> dict:
    splits = {}
    molecules_by_split = {}
    scaffolds_by_split = {}
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for split, sdf_folder in SPLIT_NAMES.items():
            prefix = "811" if split == "train" else ""
            source = ours / sdf_folder / f"{prefix}{dataset}.sdf"
            digest = sha256(source)
            if digest != expected_sha256[sdf_folder]:
                raise ValueError(f"SDF differs from the frozen experiment manifest: {source}")
            molecules = set()
            scaffolds = set()
            positives = negatives = records_3d = 0
            for index, mol in enumerate(Chem.SDMolSupplier(str(source), sanitize=True, removeHs=True)):
                if mol is None or mol.GetNumAtoms() == 0:
                    raise ValueError(f"{source}, index {index}: invalid molecule")
                if not mol.HasProp("name") or mol.GetProp("name") != f"name{index}":
                    raise ValueError(f"{source}, index {index}: name does not match the original record index")
                label = mol.GetProp("Active") if mol.HasProp("Active") else ""
                if label not in {"0", "1"}:
                    raise ValueError(f"{source}, index {index}: invalid or missing Active label {label!r}")
                smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                if not smiles:
                    raise ValueError(f"{source}, index {index}: empty canonical SMILES")
                molecules.add(smiles)
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if scaffold:
                    scaffolds.add(scaffold)
                positives += int(label == "1")
                negatives += int(label == "0")
                records_3d += int(mol.GetNumConformers() > 0 and mol.GetConformer().Is3D())
                writer.writerow((f"{dataset}:{split}:{index}", split, smiles, label))
            if not positives or not negatives:
                raise ValueError(f"{source}: both classes are required for ROC-AUC")
            if sha256(source) != digest:
                raise ValueError(f"SDF changed during export: {source}")
            record_count = positives + negatives
            splits[split] = {
                "records": record_count,
                "positives": positives,
                "negatives": negatives,
                "sdf_sha256": digest,
                "records_with_3d": records_3d,
                "duplicate_canonical_smiles": record_count - len(molecules),
            }
            molecules_by_split[split] = molecules
            scaffolds_by_split[split] = scaffolds

    overlap = {}
    for left, right in itertools.combinations(SPLIT_NAMES, 2):
        overlap[f"{left}_{right}"] = {
            "canonical_smiles": len(molecules_by_split[left] & molecules_by_split[right]),
            "nonempty_murcko_scaffolds": len(scaffolds_by_split[left] & scaffolds_by_split[right]),
        }
    return {"csv_sha256": sha256(destination), "splits": splits, "cross_split_overlap": overlap}


def prepare(ours: Path, output: Path, *, manifest: Path | None = None) -> dict:
    manifest = manifest if manifest is not None else FROZEN_MANIFEST
    manifest_bytes = manifest.read_bytes()
    inputs = json.loads(manifest_bytes.decode("utf-8-sig"))["input_sha256"]
    metadata = {
        "rdkit_version": rdBase.rdkitVersion,
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "datasets": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output) as pending:
        staging = Path(pending)
        for dataset in DATASETS:
            path = staging / f"{dataset}.csv"
            metadata["datasets"][dataset] = write_dataset(ours, path, dataset, inputs[dataset])
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for filename in [*(f"{dataset}.csv" for dataset in DATASETS), "metadata.json"]:
            (staging / filename).replace(output / filename)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, default=DEFAULT_SDF_ROOT, help="Root containing the original SDF split folders")
    parser.add_argument("--output", type=Path, default=DEFAULT_PREPARED, help="Destination for the CSVs and metadata")
    parser.add_argument("--manifest", type=Path, help="Override the frozen paired-ablation manifest")
    args = parser.parse_args()
    metadata = prepare(args.ours, args.output, manifest=args.manifest)
    for dataset, record in metadata["datasets"].items():
        counts = ", ".join(f"{name}={split['records']}" for name, split in record["splits"].items())
        print(f"{dataset}: {counts}")
    print(f"Exported split CSVs and metadata to {args.output.resolve()}")


if __name__ == "__main__":
    main()
