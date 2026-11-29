"""RDKit conformer input for geometry models, with the established shared cache."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem


CONFORMER_SEED = 20261128
CONFORMER_PROTOCOL = "etkdgv3-per-fragment-explicit-hs-retain-input-atoms-v1"


def geometry_exclusions(source):
    """Load the authorized records excluded only from SchNet and MGCN."""
    if source.stem == "ABBBP":
        return {"ABBBP:train:1526": "Invalid bridgehead stereochemistry for 3D embedding"}
    if source.stem != "HIV":
        return {}
    path = source.parent / "geometry_cache" / "hiv_approved_exclusions.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    with source.open("rb") as stream:
        if manifest["csv_sha256"] != file_digest(stream, "sha256").hexdigest():
            raise ValueError("HIV geometry exclusions were verified against a different input file")
    entries = manifest["excluded"]
    if len(entries) != 110 or any(
        not key.startswith(("HIV:train:", "HIV:val:", "HIV:test:")) for key in entries
    ):
        raise ValueError("HIV geometry exclusions do not match the authorized 110 records")
    return entries


def conformer(mol, record_id, cache):
    """Get deterministic 3D positions in the original RDKit atom order."""
    topology = Chem.Mol(mol)
    topology.RemoveAllConformers()
    verified = cache / "verified_3d" / f"{record_id.replace(':', '-')}.npz"
    if verified.is_file():
        # Frozen outputs from a separately verified 3D embedding tool. These
        # arrays are ordered to match the original parsed SMILES, not its output.
        with np.load(verified, allow_pickle=False) as supplied:
            smiles = Chem.MolToSmiles(topology, canonical=True, isomericSmiles=True)
            if str(supplied["record_id"]) != record_id or str(supplied["smiles"]) != smiles:
                raise ValueError(f"Verified 3D input does not match {record_id}")
            return supplied["coordinates"]
    provenance = f"{CONFORMER_PROTOCOL}|{CONFORMER_SEED}|{rdBase.rdkitVersion}|".encode()
    key = sha256(provenance + topology.ToBinary(int(Chem.PropertyPickleOptions.NoProps))).hexdigest()
    path = cache / "conformers" / key[:2] / f"{key}.npy"
    if path.is_file():
        return np.load(path, allow_pickle=False)

    atom_indices = []
    fragments = Chem.GetMolFrags(topology, asMols=True, fragsMolAtomMapping=atom_indices)
    positions = np.zeros((topology.GetNumAtoms(), 3), dtype=np.float32)
    for fragment, indices in zip(fragments, atom_indices):
        if len(indices) == 1:
            continue
        protonated_fragment = Chem.AddHs(fragment)
        settings = AllChem.ETKDGv3()
        settings.randomSeed = CONFORMER_SEED
        settings.numThreads = 1
        settings.maxIterations = 30
        conf_id = AllChem.EmbedMolecule(protonated_fragment, settings)
        if conf_id < 0:
            settings.useRandomCoords = True
            settings.maxIterations = 60
            conf_id = AllChem.EmbedMolecule(protonated_fragment, settings)
        coordinates_from = protonated_fragment
        if conf_id < 0:
            # The predictors use the original heavy-atom graph. Retry directly
            # on that graph while retaining ETKDG's stereochemical constraints.
            settings.maxIterations = 130
            conf_id = AllChem.EmbedMolecule(fragment, settings)
            coordinates_from = fragment
            if conf_id >= 0:
                print(f"ETKDGv3 heavy-atom retry recovered {record_id}, fragment at atom {indices[0]}",
                      file=sys.stderr, flush=True)
        if conf_id < 0:
            raise ValueError(f"Cannot generate 3D coordinates for {record_id}, fragment at atom {indices[0]}")
        positions[list(indices)] = coordinates_from.GetConformer(conf_id).GetPositions()[:len(indices)]
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            np.save(stream, positions, allow_pickle=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return positions
