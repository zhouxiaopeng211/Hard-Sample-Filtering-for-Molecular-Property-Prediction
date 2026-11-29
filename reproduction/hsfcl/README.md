# HSFCL experiment reproduction

Run the following commands from the repository root. Download and extract the release inputs and weights as described in the [repository README](../../README.md). The commands expect the fixed splits and similarity matrices under `reproduction/inputs/hsfcl` and the checkpoints under `reproduction/the_end_pth`. Use `--data-root` or `--weights-root` to point to another location.

Use Python 3.11 or newer. Install PyTorch with CUDA support for training, then install the Python dependencies. CPU checkpoint evaluation is also supported.

```sh
python -m pip install -r reproduction/hsfcl/requirements.txt
```

The local replay was checked with Python 3.12, PyTorch 2.10.0+cu128, PyTorch Geometric 2.8.0.post1 and RDKit 2026.03.6. The frozen run configurations seed Python, NumPy and PyTorch. GPU operations may give slightly different results across devices and library versions.

## Verify, evaluate and retrain

```sh
python reproduction/hsfcl/replay.py verify --suite final_full --verify-weights
python reproduction/hsfcl/replay.py verify --suite paired_ablation --verify-weights

python reproduction/hsfcl/replay.py evaluate --suite final_full --eval-device cpu
python reproduction/hsfcl/replay.py evaluate --suite paired_ablation --eval-device cpu

python reproduction/hsfcl/replay.py train --suite final_full --test
python reproduction/hsfcl/replay.py train --suite paired_ablation --test
```

The release weights cover twelve selected full models and 36 paired ablations. Each ablation uses the full model's condition, hard/random ratios and seed. The reported Test ROC-AUC values for the full models use the historical selection of the highest Test ROC-AUC among the nine H/R configurations for each seed. The result tables aggregate the three seed-level values with a sample standard deviation. Epoch selection within a run uses the criterion in the source snapshot.

Use `--dataset ABBBP`, `--dataset bace`, `--dataset clintox` or `--dataset HIV` to select a dataset and `--seed 2026`, `--seed 2027` or `--seed 2028` to select a repeat. Use `--jobs 2` to run two processes concurrently when GPU memory allows. Outputs go to `runs/<suite>` by default. Evaluation saves metrics and molecule-level predictions and prints the recorded value alongside the rerun Test ROC-AUC.

## Loss and checkpoint comparison

The three sweep plans cover all 351 historical full-model runs. The launcher verifies the frozen source and the fixed data before running each selected plan.

| Suite | Conditions | Runs |
| --- | --- | ---: |
| `abbbp_bace_factorial` | Four settings on ABBBP and BACE | 216 |
| `clintox_factorial` | Four settings on ClinTox | 108 |
| `hiv_factorial` | New loss with validation weighted cross-entropy checkpoint selection on HIV | 27 |

```sh
python reproduction/hsfcl/replay.py train --suite abbbp_bace_factorial
python reproduction/hsfcl/replay.py train --suite clintox_factorial
python reproduction/hsfcl/replay.py train --suite hiv_factorial
```

The original sweep and summary runners are in `archived_runners/`. After a complete local sweep, use the corresponding summary script to evaluate and regenerate the sweep tables. Pass the other suite's name in each path for ClinTox or HIV.

```sh
python reproduction/hsfcl/archived_runners/abbbp_bace_factorial/summarize_factorial.py --plan reproduction/hsfcl/plans/abbbp_bace_factorial.json --sources reproduction/hsfcl/sources --data-root reproduction/inputs/hsfcl --output runs/abbbp_bace_factorial
```

The four folders under `sources/` retain the fingerprinted experiment source files byte for byte. The `old` and `new` prefixes identify the training loss version. The `auc` and `loss` suffixes identify the checkpoint criterion, respectively maximum validation ROC-AUC and minimum validation weighted cross-entropy. The portable sweep plans route all jobs to the local launcher. The paired-ablation manifest retains its historical assignments and bytes for provenance.

## Data preparation provenance

`SDF_make.py` contains the original filtering and scaffold split helpers. The helper `sdfmake()` accepts `source_root` and `output_root` for portable paths. `matrix_make.py` contains the original GE-SIM matrix generation code and imports the external `gesim` package. Training reads the released SDF and matrix files directly.

To rerun the HIV filtering and index remapping from the original project archive, pass the ZIP containing the pre-filter HIV splits and training similarity matrices. The job writes its audit and record mapping with the three cleaned splits and two cleaned matrices. The release supplies the resulting files.

```sh
python reproduction/hsfcl/preprocessing/prepare_hiv.py --archive path/to/original.zip --output runs/hiv_preprocessing
```
