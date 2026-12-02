#!/usr/bin/env bash
# Rebuilds every artifact from the CapsNet checkpoints (models/) and the datasets (data/).
#   ./reproduce.sh            everything
#   ./reproduce.sh <stage>    one of: datasets tests experiments summary figures captures numbers paper diff
# Order matters: each stage reads the previous stages' outputs.
# The checkpoints are downloaded separately (README.md); training/train.py retrains them
# and is not part of this pipeline.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DATASETS="mnist fashionmnist cifar10"
VARIANTS="seed42 seed123 seed456"

datasets()     {
  $PY -c "
from torchvision import datasets
for cls in (datasets.MNIST, datasets.FashionMNIST, datasets.CIFAR10):
    for train in (True, False):
        cls('data', train=train, download=True)"
}
inputs()       {
  local f missing=0
  for f in data/MNIST/raw data/FashionMNIST/raw data/cifar-10-batches-py; do
    [ -d "$f" ] || { echo "missing $f: run ./reproduce.sh datasets" >&2; missing=1; }
  done
  while read -r _ f; do
    [ -f "$f" ] || { echo "missing $f: see 'Model weights' in README.md" >&2; missing=1; }
  done < models.md5
  [ "$missing" -eq 0 ] || exit 1
  md5sum --quiet -c models.md5 2>/dev/null | sed 's/^/  /' >&2 \
    || echo "warning: these files differ from the released checkpoints (models.md5)" >&2
}
tests()        { inputs; $PY tests/test_engine.py && $PY tests/test_stats.py; }
experiments()  {
  inputs
  for d in $DATASETS; do
    for v in $VARIANTS; do $PY experiments/run_fidelity.py --dataset "$d" --variant "$v" --set main; done
    $PY experiments/run_fidelity.py --dataset "$d" --set misclassified   # the reference run
    for v in $VARIANTS; do $PY experiments/run_margin.py --dataset "$d" --variant "$v"; done
    for v in $VARIANTS; do $PY experiments/run_gates.py --dataset "$d" --variant "$v"; done
    for v in $VARIANTS; do $PY experiments/run_ties.py --dataset "$d" --variant "$v"; done
    for v in $VARIANTS; do $PY experiments/run_randomization.py --dataset "$d" --variant "$v"; done
    for v in $VARIANTS; do $PY experiments/run_additivity.py --dataset "$d" --variant "$v"; done
    reference=$($PY -c "from explorer.protocol import REFERENCE_VARIANT; print(REFERENCE_VARIANT['$d'])")
    for v in $VARIANTS; do
      [ "$v" = "$reference" ] || $PY experiments/run_additivity.py --dataset "$d" --variant "$v" --reference-tolerance
    done
    for v in $VARIANTS; do $PY experiments/run_precision.py --dataset "$d" --variant "$v"; done
    for v in $VARIANTS; do $PY experiments/run_outcomes.py --dataset "$d" --variant "$v" --set main; done
    $PY experiments/run_outcomes.py --dataset "$d" --set misclassified
    $PY experiments/run_outcomes.py --dataset "$d" --set additivity
    $PY experiments/run_aggregation.py --dataset "$d"
    for v in $VARIANTS; do $PY experiments/run_cosine.py --dataset "$d" --variant "$v"; done
  done
  $PY experiments/run_cost.py          # timing: run on an otherwise idle machine
}
summary()      { inputs; $PY experiments/summarize.py; }
figures()      {
  inputs
  $PY scripts/figure_data.py
  (cd scripts && $PY make_figures.py && $PY fig_cases.py)
}
captures()     {
  # Screenshot of the routing scene: headless Chrome loads the scene page that capture_app.py writes.
  inputs
  local tmp; tmp=$(mktemp -d)
  google-chrome --headless=new --remote-debugging-port=9333 --remote-allow-origins='*' \
    --user-data-dir="$tmp" --no-first-run --use-angle=swiftshader --enable-unsafe-swiftshader \
    --window-size=1440,900 about:blank >/dev/null 2>&1 & local chrome=$!
  trap 'kill $chrome 2>/dev/null || true' RETURN
  sleep 4
  (cd scripts && $PY capture_app.py mnist && $PY compose_app_figures.py)
}
numbers()      { inputs; $PY scripts/make_numbers.py; }
paper()        {
  # The manuscript sources are not part of the public repository; this stage builds the PDF where they are present.
  [ -f paper/revision/manuscript.tex ] || { echo "paper: paper/revision/manuscript.tex not present; skipped"; return 0; }
  $PY scripts/check_paper.py && (cd paper/revision && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null \
                   && bibtex manuscript >/dev/null && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null \
                   && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null) && echo "paper/revision/manuscript.pdf built"; }
diff()         {
  # The revised manuscript with its changes against the submitted one marked (latexdiff).
  [ -f paper/submitted/manuscript.tex ] && [ -f paper/revision/manuscript.tex ] \
    || { echo "diff: manuscript sources not present; skipped"; return 0; }
  $PY scripts/make_diff.py; }

if [ $# -eq 0 ]; then datasets; tests; experiments; summary; figures; captures; numbers; paper; diff
else "$@"; fi
