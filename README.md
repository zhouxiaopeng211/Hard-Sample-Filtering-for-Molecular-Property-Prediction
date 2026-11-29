# Hard Sample Filtering for Molecular Property Prediction

HSFCL is a contrastive-learning workflow for binary molecular property prediction. This repository includes the code and artifacts for the four-dataset experiment rerun.

## Results and checkpoints

- [Result tables](reproduction/results/results.md) including the original manuscript comparison, the fixed-split rerun, and the paired ablations.
- [Checkpoint manifest](reproduction/results/weights_manifest.json) with the test ROC-AUC, seed, and SHA-256 for each of the 108 final weights.
- [Reproduction release](https://github.com/zhouxiaopeng211/Hard-Sample-Filtering-for-Molecular-Property-Prediction/releases/tag/reproduction-2026-11-29) with the checkpoints and exact experiment inputs.

The final archive contains 27 weights per dataset across ABBBP, ClinTox, HIV, and BACE. It covers five external baselines (GCN, GIN, SchNet, MGCN, and D-MPNN), the full HSFCL model, and three HSFCL ablations at seeds 2026, 2027, and 2028.

## Reproduce the runs

From the repository root, with Python 3.11 or newer:

```sh
python reproduction/get_assets.py all
```

The download script automatically combines numbered parts and checks each ZIP against its [SHA-256 manifest](reproduction/assets.json) before extraction. Use `weights` for checkpoints only, or `splits matrices` for HSFCL training inputs. The files unpack to `reproduction/the_end_pth/` and `reproduction/inputs/`. Allow about 3 GB of disk space for the compressed and extracted files together.

- [HSFCL, ablations and H/R experiments](reproduction/hsfcl/README.md) includes the source snapshots, experiment plans, and evaluation commands.
- [External baselines](reproduction/baselines/README.md) includes the official source revisions, runtime setup, fixed-split adapters, and instructions for the 60 baseline runs.
- [Data and table conventions](reproduction/README.md) describes the prepared benchmark splits and the selection used for the archived results.

The top-level Python scripts are the earlier implementation retained for reference. Use the entry points under `reproduction/` for the archived runs.
