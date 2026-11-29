# Reproduction artifacts

| Release archive | Contents | Extracted to |
| --- | --- | --- |
| hsfcl-weights.zip | 60 external baseline, 12 full HSFCL and 36 paired-ablation weights | the_end_pth/ |
| hsfcl-splits.zip | 12 SDF splits, four baseline CSVs, their provenance and the HIV record-index audit | inputs/ |
| hsfcl-matrices.zip | Eight training similarity matrices with their original bytes | inputs/hsfcl/matrix/ |
| hsfcl-conformers.zip | Cached 3D coordinates, approved exclusions and the verified ClinTox conformer | inputs/external_baselines/geometry_cache/ |

Download and extract all files with `python reproduction/get_assets.py all` from the repository root. For an offline machine, transfer the release files, including the numbered parts and use `python reproduction/get_assets.py all --offline --cache-dir <local-directory>`. The script reassembles the checkpoint and matrix ZIPs from their numbered parts. It validates part and archive sizes and SHA-256 digests, then checks archive inventories and extraction paths. [Release files](https://github.com/zhouxiaopeng211/Hard-Sample-Filtering-for-Molecular-Property-Prediction/releases/tag/reproduction-2026-11-29) · [Archive manifest](assets.json)

## Datasets

The archived inputs are the fixed training, validation and test splits used in the runs. They are prepared from the four MoleculeNet benchmark datasets. ABBBP reverses the original BBBP class labels, and ClinTox uses the `CT_TOX` endpoint. The processed HIV splits include the seven-record validation and conversion audit. SchNet and MGCN use a separately tracked geometry subset, missing one ABBBP training conformer and 110 HIV conformers (61 train, 32 validation, 17 test). Their HIV test AUC uses 4,094 molecules and the other HIV runs use 4,111. [MoleculeNet paper](https://doi.org/10.1039/C7SC02664A) · [Baseline conventions](baselines/README.md)

## Results

The tables report the mean and sample standard deviation of the test ROC-AUC across three seeds. The full HSFCL rows use the highest test ROC-AUC across nine H/R settings per seed within the selected training condition. Accordingly, these rows summarize performance after test-set selection. The H/R grid results are included so that the selection can be inspected. The ablations reuse the seed and applicable H/R settings of the paired full models. [Tables](results/results.md) · [H/R grid](results/factorial_runs.csv) · [Checkpoint manifest](results/weights_manifest.json)

The pinned training plans capture the data, architecture, checkpoint selection metric and seed used in the archived experiments. Numerical variation is possible when rerunning the GPU training across platforms. The released checkpoints provide the exact saved model states. [HSFCL runner](hsfcl/README.md) · [Baseline runner](baselines/README.md)
