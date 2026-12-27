# FedRival

**Local evidence fusion under class–domain drift in personalized federated vision–language models**

A visual match can be close to a query and still resemble several competing classes. FedRival compares the match with its strongest local rival. It learns a bounded correction to the five highest classifier scores while keeping examples, reference banks and standardization statistics on the client.

This repository contains our implementation, grouped data protocol, aggregate experimental measurements and checks. The backbone integration imports the authors' external model. We distribute no third-party model source, image files, model weights, feature caches or per-image predictions.

## Check the published measurements

From the repository root, with Python 3.10 or newer, run the following two commands. They require only the standard library.

```bash
python -m fedrival.protocol
python -m fedrival.summary
```

The first checks partition hashes, client counts, group disjointness and the 172 matched class pairs. The second reconstructs domain-balanced accuracy, uncertainty across classifier seeds, fold agreement and the separation analysis from the tables in [results](results/README.md).

| Test benchmark | Clients | FedRival top-1 (%) | Gain over strongest of eight baselines (pp) |
| --- | ---: | ---: | ---: |
| DomainNet100 | 6 | 87.29 ± 0.12 | +0.86 |
| OfficeHome | 4 | 90.24 ± 0.42 | +0.70 |
| PACS | 4 | 98.87 ± 0.10 | +0.14 |
| Office31 | 3 | 95.03 ± 0.13 | +0.10 |
| Four-benchmark mean | 17 | 92.86 ± 0.13 | +0.48 |

The overall comparison uses the best overall baseline, pFedMMA. We compute differences before rounding. The gain over the paired initial classifier is 0.456 pp. The paired PACS classifier uses weight averaging.

## Run the method

We used Python 3.12, NumPy 1.26.4, PyTorch 2.3.0, torchvision 0.18.0, SciPy 1.14.1 and CUDA 12.1. In an isolated environment, install PyTorch for your hardware and then install the remaining dependencies. The example uses Office31. Pass any of the four dataset names in the table.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 1. Prepare the frozen classifiers

Use the [data protocol](protocol/README.md) to obtain the images from their providers and verify their layout. The driver expects a root containing the domain folders. It imports [pFedMMA](https://github.com/sajjad-ucsb/pFedMMA/tree/807b30380d0bf2c66c42840946a0cccf9fcc83b1) for the model and [the Dassl dependency distributed with FedDDA](https://github.com/MoratalYang/FedDDA/tree/501d1467db7113645568ba2c0feca43398f67ec3/Dassl) for its trainer imports. Keep these checkouts outside this repository.

```bash
python -m pip install -r requirements-backbone.txt
git clone https://github.com/sajjad-ucsb/pFedMMA.git ../pFedMMA
git -C ../pFedMMA checkout 807b30380d0bf2c66c42840946a0cccf9fcc83b1
git clone https://github.com/MoratalYang/FedDDA.git ../FedDDA-upstream
git -C ../FedDDA-upstream checkout 501d1467db7113645568ba2c0feca43398f67ec3
export DATA_ROOT=/path/to/Office31
python -m fedrival.protocol --dataset Office31 --root "$DATA_ROOT"
python -m fedrival.backbone Office31 --root "$DATA_ROOT" --pfedmma ../pFedMMA \
    --dassl-root ../FedDDA-upstream --seed 1 --workers 8 --device cuda \
    --output outputs/Office31/seed1
```

Use an unused output directory for each run. Supply `--weights /path/to/ViT-B-16.pt` to reuse the OpenAI weights. By default the upstream loader uses its CLIP cache. Each run fits three models, one on each of A1, A2 and A. The [training recipe](protocol/README.md) gives the selection and export details. The driver simulates all participating domains on a single device. All model exports are private local artifacts.

### 2. Train and evaluate the scoring head

If you already have [aligned exports](protocol/README.md#frozen-feature-interface), begin here.

```bash
python -m fedrival Office31 outputs/Office31/seed1 --device cuda --split V
python -m fedrival Office31 outputs/Office31/seed1 --device cuda --split T
```

Each invocation fits the three head seeds from the disjoint training folds and scores the requested split. Defaults are CPU and validation. Use `--save outputs/heads/Office31/seed1` to retain local models. The server averages 705 FP32 parameters equally over domains for 24 rounds. Each client retains its own AdamW moments. At inference the highest adjusted score wins. No neighbor vote enters this prediction.

For ablations, set `--branch C` for classifier confidence, `CN` to include visual proximity or `CD` to include rival evidence. The default is `CND`. Use classifier seeds 1–3 for the main comparison and 4–7 for replication. Average the three heads' metrics within a classifier seed. Then report the mean and sample standard deviation across classifier seeds. CUDA and CPU use different random permutations and may resolve nearly tied neighbors differently.

### 3. Analyze class–domain drift

With the four DomainNet100 replication exports, run the following command.

```bash
python -m fedrival.drift DomainNet100 outputs/DomainNet100/seed{4,5,6,7} \
    --device cuda > outputs/fold_residuals.csv
```

This diagnostic uses only training folds. It double-centers the class margins across the common supported classes and domains. The resulting residuals are for analysis. The inference code uses local reference comparisons and never reads the offline grid.

To regenerate the vector summary from the archived measurements, install ReportLab and run `python -m fedrival.graphical summary.pdf`. Add `--fonts /path/to/fonts` for Times New Roman. The default uses the built-in Times family.

## Code map

| File | Purpose |
| --- | --- |
| [protocol.py](fedrival/protocol.py) | Split validation and source image lookup |
| [backbone.py](fedrival/backbone.py) | Our training schedule, checkpoint selection and export interface |
| [evidence.py](fedrival/evidence.py) | Group averaging, strongest rival search and candidate features |
| [fusion.py](fedrival/fusion.py) | Client optimization, bounded scoring and weight aggregation |
| [pipeline.py](fedrival/pipeline.py) | Cross-fitting, deployment and metrics |
| [drift.py](fedrival/drift.py) | Class-by-domain separation estimates |
| [summary.py](fedrival/summary.py) | Aggregate result reconstruction |

Please cite the original dataset and model papers when using their resources. Their respective licenses and access conditions apply.
