# Routing Explorer

Code, results and reproduction pipeline for a study of routing-aware attribution in capsule
networks with dynamic routing (MNIST, Fashion-MNIST and CIFAR-10), together with the
Routing Explorer, an interactive view of the routing state of a single prediction.

- `capsule_core.py`: the capsule network.
- `explorer/`: attribution engine, dataset and checkpoint registry, protocol constants, and the app's views.
- `capsnet_routing_explorer.py`: the Routing Explorer (Streamlit app).
- `experiments/`: the experiments and their protocol (`experiments/PROTOCOL.md`).
- `results/`: the result files behind every reported number and figure.
- `scripts/`: the figures and the numbers printed in the manuscript.
- `tests/`: tests of the attribution engine and the statistics.
- `paper/minor_revision/figures/`: the figures.
- `paper/minor_revision/generated/`: every number printed in the manuscript, with the file it comes from.
- `training/train.py`: the training script of the checkpoints.
- `reproduce.sh`: the pipeline, stage by stage.

## Installation

The results were produced with Python 3.10, PyTorch 2.0.1 (CUDA 11.8) and the package
versions in `requirements.txt`, on Linux with an NVIDIA GeForce RTX 4090.

```bash
conda create -n routing-explorer python=3.10
conda activate routing-explorer
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Without a CUDA GPU, install the default `torch==2.0.1` and `torchvision==0.15.2` builds
instead. Everything except the GPU timings of the cost benchmark runs on the CPU, but exact
ablation is slow there, and values differ slightly from the stored GPU results
(`experiments/PROTOCOL.md`, "Numerical precision").

Some stages need further programs:

| Stage | Needs |
|---|---|
| `figures` | the Latin Modern fonts (TeX Live package `lm`, loaded in LaTeX as `lmodern`) |
| `experiments` | Google Chrome, available as `google-chrome`, for the app timed in a browser |
| `captures` | Google Chrome, available as `google-chrome` |

## Model weights

The nine checkpoints (three training runs per dataset) are not stored in the git
repository because of their size. Download `capsule-routing-viewer-models.zip` (403 MB) from

https://drive.google.com/file/d/13cch-Kz7yyrZljOghqPvuElf_NDZs5Dj/view

place it in the repository root and unpack it there, which creates `models/`:

```bash
unzip capsule-routing-viewer-models.zip
md5sum -c models.md5
```

SHA-256 of `capsule-routing-viewer-models.zip`: `ef93fd2301f41f23a00321a3046b4a0473d47d78d4f29f3dd2d7051d35b50ea9`

| File in `models/` | Dataset | Seed | Test accuracy |
|---|---|---|---|
| `capsule_mnist_dynamic_seed42.pt` | MNIST | 42 | 99.30% |
| `capsule_mnist_dynamic_seed123.pt` | MNIST | 123 | 99.41% |
| `capsule_mnist_dynamic_seed456.pt` | MNIST | 456 | 99.38% |
| `capsule_fashionmnist_dynamic_seed42.pt` | Fashion-MNIST | 42 | 90.48% |
| `capsule_fashionmnist_dynamic_seed123.pt` | Fashion-MNIST | 123 | 90.74% |
| `capsule_fashionmnist_dynamic_seed456.pt` | Fashion-MNIST | 456 | 90.50% |
| `capsule_cifar10_dynamic_seed42.pt` | CIFAR-10 | 42 | 82.13% |
| `capsule_cifar10_dynamic_seed123.pt` | CIFAR-10 | 123 | 81.91% |
| `capsule_cifar10_dynamic_seed456.pt` | CIFAR-10 | 456 | 81.39% |

The md5 of every file is listed in `models.md5`; the result files record the same
checksums. The app, the tests, the case studies, the cost benchmark, the aggregation
analysis, the analyses of the misclassified set and the classification during group
deletion on the additivity set use only the most accurate run of each dataset: seed 123 for
MNIST and Fashion-MNIST, seed 42 for CIFAR-10 (`REFERENCE_VARIANT` in
`explorer/protocol.py`). The other analyses are run on all three runs of each dataset. The
gate analysis of the nine runs takes a little over two GPU-hours, and the additivity
analysis, on the same images for every run, about twenty-three GPU-hours on the machine named
above, as recorded in the result files. The additivity analysis of the other two runs of each
dataset is then repeated with the tolerances of the most accurate run
(`--reference-tolerance`), which takes about eighteen GPU-hours more.

## Datasets

```bash
./reproduce.sh datasets
```

downloads MNIST, Fashion-MNIST and CIFAR-10 through torchvision into `data/` (about 490 MB
on disk). The CIFAR-10 server can be slow; the download took close to half an hour in our
test. torchvision may print an HTTP error for a first MNIST mirror before it falls back to
the next one.

## Routing Explorer

With the weights and datasets in place:

```bash
streamlit run capsnet_routing_explorer.py
```

## Reproducing the results

`./reproduce.sh` runs every stage in order; `./reproduce.sh <stage>` runs one. Set `PY` to
use another interpreter, for example `PY="conda run -n routing-explorer python" ./reproduce.sh tests`.
Each stage reads the outputs of the stages before it.

| Stage | What it does | Writes |
|---|---|---|
| `datasets` | downloads the three datasets | `data/` |
| `tests` | correctness tests of the attribution engine and the statistics | |
| `experiments` | exact ablation and attributions on every run, margin check, gate analysis, ties in the activation baseline, randomisation check, additivity analysis, numerical precision, classification during group deletion, aggregation against routing, direction of short capsules in double precision, cost benchmark | `results/fidelity`, `results/margin`, `results/gates`, `results/ties`, `results/sanity`, `results/additivity`, `results/precision`, `results/outcomes`, `results/aggregation`, `results/cosine`, `results/cost.json`, `results/cost_browser.json` |
| `summary` | statistics over the experiment files | `results/summary.json`, `results/summary_margin.json`, `results/summary_outcomes.json`, `results/summary_aggregation.json` |
| `figures` | result figures and case studies | `results/cache`, `paper/minor_revision/figures` |
| `captures` | screenshots of the routing scene | `paper/minor_revision/figures` |
| `numbers` | every number printed in the manuscript, with its source | `paper/minor_revision/generated` |

Every stage from `tests` to `numbers` first checks that the datasets and the nine checkpoints are
present. If a checkpoint differs from `models.md5`, the stage names it in a warning and
continues, so that retrained weights can be used.

The repository already contains the result files, so two steps can be run without the
weights or the datasets. Both overwrite the files they rebuild (the four `results/summary*.json`
files; the figures in `paper/minor_revision/figures`). `summarize.py`
computes bootstrap intervals for every measure, runs for a long time and prints nothing
until `results/summary.json` is written; `make_figures.py` takes well under a minute.

```bash
python experiments/summarize.py        # statistics from the files under results/
(cd scripts && python make_figures.py) # result figures from results/
```

The cost benchmark times the GPU and the CPU of the same machine; its GPU timings, and the
numbers and figure built from them, need a CUDA GPU. The times of the app in `results/cost.json`
are server-side and leave out the transfer to the browser and the drawing there;
`results/cost_browser.json` holds the times of the served app opened in a headless Chrome on
the same machine. Timings differ between machines. The
experiments draw their image sets with fixed seeds and record, in every result file, the
command line, a fingerprint of the code, library versions and the device, and for the
experiments on images the image indices and the checksum of the checkpoint; the seeds are
constants of the fingerprinted `explorer/protocol.py`.

## Training

`training/train.py` is the training script of the released checkpoints, reduced to dynamic
routing. It needs the datasets (`./reproduce.sh datasets`). One call trains one run:

```bash
python training/train.py --dataset cifar10 --seed 42 --out retrained/
```

The settings are the constants at the top of the script: Adam with learning rate 0.001,
batch size 128, 300 epochs, margin loss plus 0.0005 times the mean squared reconstruction
error, and gradient clipping at norm 5. CIFAR-10 additionally uses random horizontal flips,
random crops with a padding of 4 pixels, and a learning rate that is multiplied by 0.5
when the best test accuracy has not improved for more than 150 epochs. The test split is evaluated
after every epoch and the weights of the first epoch that reaches the highest test accuracy are saved;
there is no separate validation split.

Training was not made deterministic on the GPU, so a retrained run need not reproduce the
released weights bit for bit. We checked that the script reproduces the original training code's
initial weights, batches and first updates for a given seed, and ran it for a few epochs;
we did not repeat the full 300-epoch runs with it. The script does not start if its
output file already exists. To run the pipeline on retrained weights, place them in `models/`.

## Licence

MIT, see `LICENSE`.
