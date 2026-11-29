# Molecular property prediction results

The final archive contains 108 checkpoints for seeds 2026, 2027, and 2028. The [weight manifest](weights_manifest.json) records every checkpoint, its SHA-256 digest, its test ROC-AUC, and its matching run table. The checkpoints are available on the [GitHub Releases page](https://github.com/zhouxiaopeng211/Hard-Sample-Filtering-for-Molecular-Property-Prediction/releases).

## Original manuscript table

Values are transcribed from the original manuscript and expressed as ROC-AUC percentages. The original table uses the BBBP name. Its HSFCL experiments used the reversed labels called ABBBP in the reproduction.

| Model | BBBP | ClinTox | HIV | BACE |
|---|---:|---:|---:|---:|
| Molecules | 2,039 | 1,478 | 41,120 | 1,513 |
| Tasks | 1 | 1 | 1 | 1 |
| GCN | 71.8 ± 0.9 | 62.5 ± 2.8 | 74.0 ± 3.0 | 71.6 ± 2.0 |
| GIN | 65.8 ± 4.5 | 58.0 ± 4.4 | 75.3 ± 1.9 | 70.1 ± 5.4 |
| SchNet | 84.8 ± 2.2 | 71.5 ± 3.7 | 70.2 ± 3.4 | 76.6 ± 1.1 |
| MGCN | **85.0 ± 6.4** | 63.4 ± 4.2 | 73.8 ± 1.6 | 73.4 ± 3.0 |
| D-MPNN | 71.2 ± 3.8 | **90.5 ± 5.3** | 75.0 ± 2.1 | 85.3 ± 5.3 |
| HSFCL | 72.9 ± 1.8 | 83.1 ± 2.0 | **78.8 ± 0.5** | **86.2 ± 0.4** |

## Reproduced comparison

All values are mean ± sample standard deviation of test ROC-AUC percentages across the three seeds. Each HSFCL run selects a checkpoint using its assigned validation criterion. Within the chosen training condition for each dataset, the table uses the highest test ROC-AUC across nine H/R settings for each seed, following the manuscript's aggregation. Choosing H/R with the same test set can make the HSFCL estimates optimistic.

| Model | ABBBP | ClinTox | HIV | BACE |
|---|---:|---:|---:|---:|
| GCN | 64.92 ± 1.29 | 61.12 ± 1.80 | 75.97 ± 1.78 | 80.01 ± 2.23 |
| GIN | 67.11 ± 1.22 | 68.92 ± 2.12 | 74.93 ± 1.49 | 83.01 ± 1.75 |
| SchNet | 59.38 ± 0.63 | 65.76 ± 1.62 | 69.90 ± 0.94 | 69.42 ± 11.71 |
| MGCN | 66.80 ± 1.94 | 62.85 ± 10.62 | 71.53 ± 1.57 | 75.71 ± 2.69 |
| D-MPNN | 66.27 ± 2.51 | 74.21 ± 0.47 | 77.05 ± 2.45 | 81.21 ± 1.17 |
| **HSFCL** | **70.61 ± 1.78** | **83.01 ± 2.33** | **78.32 ± 1.94** | **87.01 ± 0.91** |

The reproduced runs use the fixed splits below. ClinTox evaluates the CT_TOX endpoint. The 3D baselines SchNet and MGCN exclude one training record from ABBBP and 110 HIV records with unusable conformers. The HIV exclusions affect the training, validation, and test splits by 61, 32, and 17 records, respectively. [Baseline reproduction](../baselines/README.md)

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| ABBBP | 1,576 | 197 | 198 |
| ClinTox | 925 | 116 | 116 |
| HIV | 32,898 | 4,111 | 4,111 |
| BACE | 1,210 | 151 | 152 |

## Paired ablations

Each ablation inherits its paired full run's seed and validation checkpoint criterion. The ECFP ablation also uses the paired H/R for sampling. The hard-sample mining and stage 1 ablations keep the paired H/R in their run records. Values are test ROC-AUC percentages, mean ± sample standard deviation across three seeds.

| Model | ABBBP | ClinTox | HIV | BACE |
|---|---:|---:|---:|---:|
| **HSFCL** | **70.61 ± 1.78** | **83.01 ± 2.33** | **78.32 ± 1.94** | **87.01 ± 0.91** |
| w/o hard-sample mining | 69.46 ± 0.86 | 75.36 ± 6.48 | 74.71 ± 0.81 | 86.70 ± 0.97 |
| w/o stage 1 contrastive learning | 70.13 ± 1.17 | 77.88 ± 3.42 | 75.24 ± 2.88 | 84.50 ± 1.27 |
| w/o ECFP | 68.25 ± 2.57 | 79.72 ± 2.32 | 77.49 ± 1.32 | 80.87 ± 2.36 |

## Per-run results

- [HSFCL H/R factorial sweep](factorial_runs.csv) includes 351 runs. ABBBP, BACE, and ClinTox each have four loss and checkpoint-selection combinations. HIV has one combination. Each combination covers nine H/R settings and three seeds. The 12 full checkpoints in the manifest are drawn from these runs.
- [Paired ablation runs](paired_ablation_runs.csv) records 36 runs with links by run ID and checkpoint hash to their paired full runs.
- [Upstream baseline runs](baseline_runs.csv) records 60 runs with dataset split sizes and pinned source commits.
- [Training plans](../hsfcl/README.md) explain the HSFCL conditions and list the fixed full-model and ablation configurations.

The CSVs use fractional ROC-AUC and accuracy. A blank validation metric means the preserved run result did not report that metric. Paths in the weight manifest resolve from the repository's reproduction directory.


Use Python 3.11 or later to [verify the published tables and extracted weights](verify_results.py) from the repository root.

```sh
python reproduction/results/verify_results.py
```

The verifier reads the tables from the repository and checks every checkpoint's SHA-256 once the archive is extracted. Pass `--weights PATH` if you extracted the checkpoints to a different directory.
