"""Generate and audit the shared geometry input cache separately from model training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import Chem, RDLogger

from conformer_input import conformer, geometry_exclusions


def initialize_worker():
    RDLogger.DisableLog("rdApp.warning")


def prepare_record(task):
    record_id, smiles, cache = task
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return record_id, "invalid molecule"
    try:
        coordinates = conformer(mol, record_id, cache)
    except (RuntimeError, ValueError) as exc:
        return record_id, str(exc)
    if coordinates.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(coordinates).all():
        return record_id, "invalid coordinates"
    return record_id, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    started = perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker) as pool:
        for source in args.inputs:
            before = perf_counter()
            cache = source.resolve().parent / "geometry_cache"
            exclusions = geometry_exclusions(source)
            skipped = set()
            with source.open(encoding="utf-8", newline="") as stream:
                tasks = []
                for row in csv.DictReader(stream):
                    record_id = row["record_id"]
                    if record_id in exclusions:
                        skipped.add(record_id)
                        continue
                    tasks.append((record_id, row["smiles"], cache))
            if skipped != set(exclusions):
                raise ValueError(f"Some approved exclusions are absent from {source}")
            if skipped:
                print(json.dumps({"dataset": source.stem, "excluded_records": sorted(skipped)}), flush=True)
            count_failed = 0
            for count, (record_id, error) in enumerate(pool.map(prepare_record, tasks, chunksize=8), 1):
                if error:
                    failures.append({"dataset": source.stem, "record_id": record_id, "error": error})
                    count_failed += 1
                    print(json.dumps(failures[-1]), flush=True)
                if count % 250 == 0:
                    print(f"{source.stem}: checked {count}/{len(tasks)} in {perf_counter() - before:.1f}s", flush=True)
            print(f"{source.stem}: {len(tasks) - count_failed}/{len(tasks)} usable, "
                  f"{perf_counter() - before:.1f}s", flush=True)
    print(json.dumps({"elapsed_seconds": perf_counter() - started, "failures": failures}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
