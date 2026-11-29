# External molecular baselines

The benchmark includes GCN, GIN, SchNet, MGCN, and D-MPNN on the frozen ABBBP, BACE, ClinTox, and HIV splits. Each model uses seeds 2026, 2027, and 2028, for 60 runs total. ABBBP uses the reversed BBBP labels, and ClinTox uses the `CT_TOX` endpoint.

| Models | Public implementation | Adaptations |
| --- | --- | --- |
| GCN, GIN | [MolCLR at 3d3bc19](https://github.com/yuyangw/MolCLR/tree/3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab), MIT | Provide fixed split indices and labels, use the upstream supervised trainer with random initialization, and map one HIV coordination bond to the existing single-bond category. |
| SchNet, MGCN | [DGL-LifeSci v0.3.2 at 20cee8f](https://github.com/awslabs/dgl-lifesci/tree/20cee8f3a2be314e34c0e696e797884630d0863e), Apache 2.0 | Use the upstream predictors and MoleculeNet classification loop, set geometry model options using the upstream Alchemy configurations, and extend the MGCN pair vocabulary for elements present here. Configure 3D coordinates and spatial edges from the frozen splits. |
| D-MPNN | [Chemprop v1.7.1 at 02c7602](https://github.com/chemprop/chemprop/tree/02c760216ec03488b69b41abe184589b9c996d74), MIT | Supply the frozen train, validation, and test CSVs to the official `train.py` flags. Preserve its training defaults and supply a NumPy 2 compatibility alias. |

The adapter files preserve the runners used in the experiments. The dispatcher checks each upstream Git checkout for the pinned commit and tracked modifications. Upstream source checkouts carry their own `LICENSE` files and DGL-LifeSci also carries a `NOTICE`.

## Input files

Use the repository release instructions to extract the baseline inputs under `reproduction/inputs/external_baselines`. The dispatcher checks the SHA-256 of each CSV against `metadata.json`. [baseline_manifest.json](baseline_manifest.json) lists the 60 run configurations and fixed split counts and hashes.

SchNet and MGCN share the packaged ETKDGv3 conformer cache. It includes the separately verified Open Babel 3.2.1 coordinates for ClinTox training record 153. The geometry adapters exclude ABBBP training record `ABBBP:train:1526` due to its bridgehead stereochemistry. They also use the 110 exclusions in `geometry_cache/hiv_approved_exclusions.json`. The resulting HIV geometry splits contain 32,837 training, 4,079 validation, and 4,094 test compounds. GCN, GIN, and D-MPNN use the full 4,111-compound HIV test set.

To rebuild the four CSVs from the exact SDF splits, install RDKit 2026.03.6 and run the following from the repository root. The exporter validates each input against the frozen paired-ablation plan. To audit the 3D cache, pass the prepared CSVs to `upstream_adapters/precompute_conformers.py` after extracting the cache and exclusion files.

```powershell
python reproduction/baselines/prepare_data.py
```

## Environment

Most published runs used Windows with Python 3.12.14, PyTorch 2.10.0+cu128, and an NVIDIA RTX 3060 Ti. Two HIV runs, GCN and D-MPNN with seed 2026, completed on the Linux server. Python 3.12 supplies `hashlib.file_digest` and extraction filtering used by these scripts. The frozen RDKit version keeps SDF export and 3D cache lookups consistent. Use the following commands from the repository root in a CUDA-capable Windows installation.

```powershell
conda create -n hsfcl-baselines -c conda-forge python=3.12.14 rdkit=2026.03.6 pip
conda activate hsfcl-baselines
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reproduction/baselines/requirements.txt
python -m pip install --only-binary=:all: --no-index --find-links https://data.pyg.org/whl/torch-2.10.0+cu128.html torch-scatter==2.1.2+pt210cu128 torch-sparse==0.6.18+pt210cu128
```

The original Windows queue layered dependency directories on the base interpreter. In particular, the MolCLR overlay supplied NumPy 2.5.5, while the base environment used NumPy 2.5.3. The single-environment setup above uses the base version. The dispatcher imports the pinned Chemprop source directly for Python 3.12 compatibility because v1.7.1 declares Python 3.7–3.8.

SchNet and MGCN also need the Windows DGL 2.2.1+cu121 package. The installer fetches its official archive, checks SHA-256, and applies the two recorded optional-import updates to the isolated package. Those imports trigger GraphBolt binaries built for older Torch versions. The predictors use native DGL graph operations and the PyTorch data loader. Pass `--archive` with a local copy to stage the package offline.

```powershell
python reproduction/baselines/install_windows_dgl.py --output reproduction/baselines/.baseline-dgl
$env:PYTHONPATH = (Resolve-Path reproduction/baselines/.baseline-dgl/Lib/site-packages).Path
$env:DGLBACKEND = "pytorch"
```

## Run the benchmark

From the repository root, fetch the pinned sources, verify the fixed CSV manifests, and check the intended interfaces before training. The command examples use BACE.

```powershell
python reproduction/baselines/run_upstream.py fetch
python reproduction/baselines/run_upstream.py plan
python reproduction/baselines/run_upstream.py check --dataset bace --model gcn --seed 2026
python reproduction/baselines/run_upstream.py check --dataset bace --model dmpnn --seed 2026
python reproduction/baselines/run_upstream.py check --dataset bace --model schnet --seed 2026 --device cuda
python reproduction/baselines/run_upstream.py run --dataset bace --model gcn --seed 2026
```

Use the Windows queue to dispatch the 60 runs sequentially. It records Test ROC-AUC and run status. `--dependencies` accepts a root with the original overlay layout as defined in [local_queue.py](local_queue.py). Without it, the queue uses the active Python environment and `PYTHONPATH`.

```powershell
python reproduction/baselines/local_queue.py --plan reproduction/baselines/baseline_manifest.json --output reproduction/baselines/upstream_results/queue
```

For individual runs, `--prepared`, `--upstream`, and `--output` take precedence over the default paths and go before the subcommand. The `--python` argument goes after `check` or `run` and selects that model's interpreter. A compatible DGL CUDA installation is required for geometry training under Linux.
