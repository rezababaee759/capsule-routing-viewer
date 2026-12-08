# Evaluation protocol

The evaluation asks whether the attribution that the Routing Explorer shows can
stand in for exact ablation, what it costs, and what it reveals about routing. The
constants named below live in `explorer/protocol.py`, except `ROUTING_ITERS`
(`explorer/registry.py`, with the model definitions) and `RANKINGS`
(`experiments/run_outcomes.py`); code and manuscript read them from there.

## Evaluation questions
- **Fidelity:** how well do gradient attributions computed through the unrolled routing
  recover exact single-capsule ablation, in ranking and in effect size?
- **Robustness:** does this hold across datasets and independently trained runs?
- **Collective removal:** what happens when the most important capsules are removed
  together, and does the sum of single effects describe it?
- **Cost:** what does each method cost per image, and how long does the tool take to
  respond?

## Models
- Datasets: MNIST, Fashion-MNIST and CIFAR-10, all with dynamic routing and
  `ROUTING_ITERS` iterations.
- Per dataset, three training runs with the same configuration and different seeds
  (`SEED_VARIANTS`). Fidelity, effect sizes, group deletion, routing measures, the margin
  check, the randomisation check and the gate analysis are computed on every run and
  reported per run or as the range over runs.
- Each run keeps the weights of the first epoch that reaches its highest test accuracy
  (`training/train.py`); on CIFAR-10 the learning rate is lowered on a plateau of that
  accuracy. There is no validation split, and every image set below is drawn from the test
  split, so the epoch, the schedule and the reference run are chosen on the split that the
  analyses use.
- The **reference run** of each dataset is the run with the highest full-test-split
  accuracy (`REFERENCE_VARIANT`). It carries every analysis of a single model: the
  confirmatory tests and the confidence intervals reported in the paper, the misclassified
  set, the classification during group deletion on the additivity set, aggregation against
  routing, the last iteration and routing entropy on the misclassified set (on the main set
  they are reported for every run), the cost benchmark, the case studies and the app.
  Group deletion against additivity is computed on every run of each dataset, on the
  additivity set as defined for the reference run.

## Image sets (test split only)
- **Pilot:** `PILOT_N` test images (`np.random.default_rng(PILOT_SEED)`), excluded from
  every set.
- **Main set:** `N_PER_CLASS` images per class, drawn with `SEED` outside the pilot; the
  same images for every run.
- **Misclassified set:** up to `MISCLASSIFIED_MAX` test images that the reference run
  misclassifies, drawn with `SEED + MISCLASSIFIED_SEED_OFFSET` outside the main set and the
  pilot. Descriptive only.
- **Additivity set:** every remaining test image, in index order. The misclassified set
  excluded is the one recorded in `results/fidelity/<dataset>_<reference>_misclassified.json`,
  because recomputing it on another device can change the seeded draw.

## Reference and methods
- **Reference:** exact single-capsule ablation Δ_i = φ(u) − φ(u with u_i = 0), φ = ‖v_ĵ‖,
  with routing re-run and ĵ the model's prediction.
- **Gradient methods** (`GRADIENT_METHODS`): the Taylor estimate ⟨∂φ/∂u_i, u_i⟩ through the
  unrolled routing, the same with the final couplings held constant (routing frozen), and
  the sensitivities ‖∂φ/∂u_i‖ and |∂φ/∂c_iĵ|.
- **Baselines** (`BASELINE_METHODS`): activation ‖u_i‖, coupling c_iĵ, their product, random.
- The ranking by exact Δ is called the single-capsule ranking, not an oracle.

## Metrics (per image)
- **P@1%:** the share of the true top-⌈0.01N⌉ capsules (by Δ) in the method's top set;
  also P@5% (`TOPK_FRACS`). Ties in a method's scores are broken by capsule index, lower
  index first, in the top sets and in the deletion order.
- **Rank correlations:** Kendall's τ_b and Spearman's ρ over all capsules, and Spearman's ρ
  on the union of the true and estimated top-`TOP_SET_FRAC` sets. The union is selected on
  both scores, so the reference value of that correlation is not zero: for untied scores
  whose order within each set is unrelated to the other score its expectation is close to −0.75(1−q)²/(1−q/2)² at
  an overlap q of the two sets (−0.75 for disjoint sets, about −0.71 for independent scores).
- **Effect size** (`MAGNITUDE_METHODS`): over the true top-`TOP_SET_FRAC` set, the
  least-squares slope of Δ̂ on Δ through the origin and the relative error
  Σ|Δ̂ − Δ| / Σ|Δ|; pooled over images, the quantiles of Δ̂/Δ and the share off by more than
  `FAR_FACTOR` or of the wrong sign.
- **Group deletion:** φ/φ0 after removing a method's top capsules together with routing
  re-run, on a log-spaced grid (`CURVE_STEPS`) and at the `BUDGETS`. Per image: the minimum,
  its location, the rebound (largest value at or after the minimum minus the minimum) and the area
  on the log grid. The curve is not monotone, so it is decomposed rather than reduced to an
  area.
- **Routing measures:** normalised routing entropy per iteration, for all capsules and for
  the true top 1%; consensus, the share of capsules whose coupling to ĵ exceeds every other
  class's (strictly: `TIE_EPS` is added to the largest other coupling but lies below the
  single-precision spacing and has no effect); ‖v_ĵ‖ per iteration and the change in the last iteration;
  concentration, the share of the total positive Δ held by the true top 1%; and the relative
  size of the routing term, ‖∂φ/∂u − ∂φ/∂u|_c‖ / ‖∂φ/∂u‖.
- **Breakdowns** by class, and Taylor P@1% by correct and incorrect prediction, are
  descriptive.

## Statistics
- Summaries per dataset and run: median, quartiles, 5th percentile and mean over images,
  each with a `CI_LEVEL` class-stratified bootstrap interval (`N_BOOT` resamples, seed
  `SEED`, common random numbers across measures). The interval is the percentile interval,
  or BCa when the absolute skewness of the per-image values exceeds `BCA_SKEW_THRESHOLD`,
  with the acceleration from an unstratified jackknife.
- Images are never pooled across runs; across runs, the per-run summaries and their range
  are reported.
- **Confirmatory tests** (`CONFIRMATORY`), on P@1% of the reference run: Taylor against the
  routing-frozen Taylor estimate (H1) and against the coupling (H2), on each dataset, six
  tests with Holm's correction at `ALPHA`. Each reports the paired mean difference with its
  bootstrap interval, a two-sided Wilcoxon signed-rank p-value with Pratt's treatment of
  zeros, the matched-pairs rank-biserial correlation under the same convention, and the
  number of images on which Taylor is better. A missing method stops `summarize.py`, so the
  family cannot shrink.
- No other p-values: every other comparison is a descriptive estimate with its interval.

## Randomisation check (descriptive)
- Cascading re-initialisation of the routing weights W_ij, then the primary-capsule
  convolution, then the first convolution (Gaussian with each tensor's original standard
  deviation, seed `SEED`), on the main set, for `SANITY_METHODS`, on every run
  (`run_randomization.py --variant`). The draw is the same for every run and is scaled by
  the standard deviations of that run's tensors.
- The maps of the trained model for its predicted class are compared with those of each
  randomised model for two target classes: the class the randomised model predicts
  (`own_class`) and the class the trained model predicts (`fixed_class`).
- Controls: on the trained model, the predicted class against the class the randomised
  model predicts (`class_only`, no parameter changed); trained against randomised model,
  both for the class the randomised model predicts (`other_class`); the two target classes
  on the same randomised model (`own_vs_fixed`); the trained map of an image against the
  fixed-class map of the previous image of the set (`other_image`), and against the trained
  map of that previous image (`other_image_trained`); the set is ordered by label, so the
  previous image mostly has the same label. The first three are defined where the
  randomised model predicts another class.
- Stored per image and, as medians, per file: Spearman's ρ over all capsules and the
  overlap of the top `TOPK_FRACS` capsules for every comparison, the agreement of the Taylor estimate with
  exact ablation on the randomised model for both target classes, the class each model
  predicts and the lengths of the class capsules of the randomised models. Reported: the
  median ρ, and for exact ablation the mean overlap of the top `TOPK_FRACS[0]`.

## Ties in the activation baseline
- `experiments/run_ties.py`, main set of every run. Where the squash saturates, many
  activation lengths ‖u_i‖ are equal in single precision, and the top sets of the activation
  baseline depend on the order of the tied capsules.
- Recorded per image: the norms before the squash, the lengths at and above one and the
  number of distinct lengths, in single precision and with the lengths recomputed in double
  precision; at both `TOPK_FRACS` cutoffs the capsules above and at the cutoff value, whether
  the top set depends on the order of the tied capsules and how many of its places that
  order fills.
- P@1% and P@5% against the exact effects of the fidelity run under lower index first (the
  rule of the pipeline), higher index first, a uniformly random order of the tied capsules
  (expectation), the largest and the smallest value over all orders, and for the order by the
  norm before the squash and by the double-precision length; the rank correlations for these
  scores; deletion curves for the two index rules, the order by the norm before the squash,
  the order by double-precision length and the mean over `TIE_RANDOM_ORDERS` seeded random
  orders of the tied capsules.
- For comparison, whether the scores of every other method and the exact effects tie at the
  cutoffs.

## Gate analysis
- `experiments/run_gates.py` rebuilds the network in double precision and, on the main set
  of every run, evaluates the gate f_i(α) = φ(u with u_i scaled by α), routing re-run and ĵ
  fixed (the class the network predicts), at `GATE_STEPS` values of α in [0, 1], for the
  capsules at true ranks 1, k, k+1 and ⌈`TOP_SET_FRAC`·N⌉, where k is the size of the true
  top 1%.
- Also recorded: the ratio of the smallest effect inside the true top 1% to the largest
  outside; Taylor/Δ around the cutoff, over true ranks ⌈k/2⌉ to k + ⌈k/2⌉, its median and
  the standard deviation of its logarithm; the share of pairs across the cutoff, over the
  same ranks, that Taylor orders correctly; the top-1% capsules Taylor misses; and the
  log–log fit of Taylor against Δ on the true top `TOP_SET_FRAC`.
- Noise reference: P@1% of the exact effects under multiplicative noise, with the fixed
  log-scale sizes `GATE_NOISE_SIGMAS` (one draw per image) and with the sizes of the Taylor
  error of the image itself, namely the standard deviation of log(Taylor/Δ) around the
  cutoff and the residual standard deviation of the log–log fit (mean over
  `GATE_MATCHED_DRAWS` draws). The draws are seeded by the image index and are therefore the
  same for the three runs of a dataset.
- Reported per run or as the range over runs; the figure of the gates shows the first
  `FIG_GATES_PER_CLASS` main-set image of each class on the reference run.

## Group deletion against additivity (additivity set)
- **Order and interventions:** capsules are removed in descending order of Δ (stable ties);
  S_k are the first k. For every k = 0..N: φ_R(S_k) with routing re-run, and φ_F(S_k) with the
  final couplings c* of the intact input held fixed, φ_F(S) = ‖squash(s_ĵ(S))‖ with
  s_ĵ(S) = Σ_{i∉S} c*_iĵ û_ĵ|i.
- **Single effects and interactions:** Δ_i (routing re-run) and Δ^F_i (couplings fixed);
  I_R(S) = [φ0 − φ_R(S)] − Σ_{i∈S} Δ_i and I_F(S) = [φ0 − φ_F(S)] − Σ_{i∈S} Δ^F_i, and
  R(S) = [φ_R(S) − φ_F(S)] / φ0. Since I_R − I_F = −R − Σ_{i∈S}(Δ_i − Δ^F_i)/φ0, the difference
  of the interactions includes the difference between the two kinds of single effect.
- **Markers:** k₊ = #{Δ > δ}; k₋, the first k whose removed set contains a capsule with
  Δ < −δ; and the first k at which Σ_{i∈S_k} Δ_i ≥ φ0.
- **Rise before k₊:** the largest rise of φ_R/φ0 over any earlier point, both within
  k ≤ k₊. An additive curve cannot rise there, so a rise above δ_c contradicts additivity for
  that image. The same is computed for φ_F, over the leading part of the order in which every
  Δ^F > δ, and for φ_F in its own Δ^F order.
- **Rebound budget:** an additive curve can rise by at most Σ_{Δ<0} |Δ| / φ0; reported is the
  share of images whose rebound on the deletion grid exceeds it by more than δ_c.
- **Direction:** the cosine between s_ĵ(S_k) and s_ĵ(∅) under fixed couplings, and between the
  class capsule after and before removal with routing re-run, at the minimum of φ_R before
  k₊, together with whether the predicted class has changed there.
- **Values at fixed points:** I_R, I_F and R at the `BUDGETS`, at the minimum of φ_R before k₊
  and at k₊; minimum, location and rebound on the deletion grid for φ_R, φ_F and φ_F in its
  own order.
- **Tolerances:** on the first `ADDITIVITY_CALIBRATION_PER_CLASS` main-set image(s) of each
  class, single precision on the run device is compared with double precision on the CPU (on the GPU
  with cuDNN's default TF32 convolutions, so τ and τ_c include that error).
  δ is `ADDITIVITY_TOL_FACTOR` times the `ADDITIVITY_TOL_QUANTILE` quantile of |Δ32 − Δ64|,
  and δ_c the same for |φ_R32 − φ_R64| / φ0 on the deletion grid. The markers, the rises and
  the shares of images with a rise above δ_c are also computed with both tolerances scaled
  by each factor in `ADDITIVITY_TOL_SENSITIVITY`; the fixed points use the main tolerances.
  From the stored records, the share of images with a rise is also given with one tolerance
  scaled alone, and the comparison with the rebound budget with δ_c scaled.
- **Other runs:** `run_additivity.py --variant` repeats the analysis on another run, on the
  same images as the reference run (the misclassified set left out is the one recorded for
  the reference run, so the set also contains errors of the analysed run), with tolerances
  calibrated on that run. The result records the run's own test accuracy and the number
  of its errors in the set; the summary holds these runs under `additivity_runs`. With
  `--reference-tolerance` the analysis of another run is repeated with the tolerances of the
  reference run, so that the three runs of a dataset are compared at one tolerance: τ decides
  which effects count as clearly positive or negative, and τ_c whether a rise counts. The
  minimum before k₊ and k₊ itself, and what is read there, follow this τ. The float32
  bounds stay the run's own (the routing share at every point, and the comparison of the
  rebound with the rebound budget). The result, written with the suffix
  `_reference_tolerance`, also holds the τ-dependent quantities at the run's own tolerance
  (`by_tau_own`, not summarised); the summary holds these results under
  `additivity_reference_tolerance`.
- **Statistics:** descriptive only, per dataset, with the bootstrap of the rest of the study;
  shares of images are means of indicators. Correct and incorrect predictions are broken
  down separately.

## Classification during group deletion (descriptive)
- `experiments/run_outcomes.py` removes capsules in descending order of Δ and of the Taylor
  estimate (`RANKINGS`), on the grid of group deletion, with routing re-run and ĵ fixed, and
  records at every point the lengths of all class capsules and the cosine between v_ĵ and its
  value for the intact input. Image sets: the main set on every run; the misclassified set
  and the additivity set on the reference run, with the image indices recorded by the
  fidelity and additivity runs.
- Readings at a point: the predicted class (ĵ unless another class capsule is strictly
  longer; exact ties are counted over the grid points after the intact input), whether it equals ĵ and whether it equals the true label,
  the margin ‖v_ĵ‖ − max_{j≠ĵ} ‖v_j‖, the longest length and the cosine. Removing every
  capsule leaves no prediction and no direction and is excluded.
- **Short capsules:** the cosine is computed at every partial deletion, whatever the length
  of v_ĵ; no image and no point is left out for a short capsule. The denominator
  ‖v_ĵ‖·‖v_ĵ(∅)‖ is bounded below by 1e-30, which acts only where every capsule is removed.
  With couplings held fixed the denominator ‖s_ĵ‖·‖s_ĵ(∅)‖ is bounded below by 1e-300, and
  the cosine is undefined only for a sum that is exactly zero. The summaries give the length
  of v_ĵ at every point where the cosine is read, with its smallest value and 1% quantile,
  and the share of images with a negative cosine. For fixed couplings the additivity
  summary gives, on every run, the cosine of s_ĵ and the share of images with a negative
  one at the minimum of φ_F on the grid, at the peak (the largest value of φ_F at or after
  that minimum on the grid), at the last partial count of the grid and at k₊, and the
  length of v_ĵ at the minimum of φ_R before k₊; the aggregation summary gives ‖s_ĵ‖, not
  divided by its intact value, for the intact input, at its minimum on the grid and at k₊.
- **Fixed removal counts:** the intact input, the `BUDGETS`, the largest partial count of the
  grid and, for the Δ order, k₊ (with the tolerance δ of the additivity analysis of the
  reference run). **Per-image extremes:** the minimum of ‖v_ĵ‖ on the grid, the largest value
  at or after it, and both over the grid points with k ≤ k₊ for the Δ order; on the additivity set
  also the minimum before k₊ over every k that the additivity run recorded. Each extreme is
  reported with its position k/N. Extremes are selected per image:
  the minimum is where a change of class is most likely and the peak where it is least.
- **Paths:** whether the prediction ever leaves ĵ, whether it is ĵ again at a later point
  (among all images and among those that left) and at the largest partial count, overall
  and up to k₊ (the grid points with k ≤ k₊, then k₊ itself); the number of images by the
  number of distinct predicted classes; whether the first other class is the runner-up of
  the intact input and, for misclassified images, the true label; among images whose
  peak exceeds the minimum, whether the peak lies at a count larger than k₊.
- The run compares ‖v_ĵ‖ with the stored group-deletion summaries and, on the additivity set,
  with the stored routed curve, the cosine and the change of class at the recorded minimum
  (`OUTCOMES_CURVE_TOL`, `OUTCOMES_COSINE_TOL`), and fails if they disagree; the summary
  refuses such a run.
- Shares are means of indicators and the other readings are medians. Both carry the
  bootstrap intervals of the rest of the study at the fixed counts and extremes, as do the
  shares of images that leave ĵ and that predict it again; values along the grid and the split by
  correctness of the intact prediction carry no interval. No tests. The grid is
  log-spaced, so locations and the number of class changes depend on its resolution.

## Aggregation against routing (reference run, additivity set; descriptive)
- `experiments/run_aggregation.py` removes capsules in descending order of Δ (the sets S_k of the
  additivity analysis), keeps ĵ fixed, and follows on the grid of group deletion:
  the **projection** p(S) = Σ_{i∉S} w_i·e / ‖s_ĵ(∅)‖ with w_i = c*_iĵ û_ĵ|i and e the intact
  direction of s_ĵ (a sum of scalars); the **sum** ‖s_ĵ(S)‖ / ‖s_ĵ(∅)‖; **fixed** couplings
  φ_F(S); **routed** φ_R(S), read from the classification analysis; **uniform** couplings
  c = 1/K (one routing iteration, no update); and **one update** of the logits instead of two,
  run again after every removal. Each is relative to its own value for the intact input.
- The squash is increasing in ‖s_ĵ‖, so the sum and the fixed curve fall and rise at the same
  k and differ in size only. The projection is additive in the removed capsules: it can rise
  only where capsules with negative projections are removed.
- **Own order:** for fixed and uniform couplings the capsules are also removed in descending
  order of the variant's own single effects, and the rise while only capsules with an effect
  above the tolerance are removed is recorded, with the sensitivity factors of the additivity
  analysis. The tolerance for uniform couplings comes from the calibration of the additivity
  analysis run with uniform couplings; fixed couplings use the tolerance of that analysis.
  With them, the share of images whose rebound in the own order exceeds the rise that the
  negative effects could produce together, −Σ_{effect<0} effect / φ(∅), by more than the
  tolerance.
- Readings per variant: minimum, its position and the rebound on the grid, the value and the
  cosine with the intact direction at k₊ and at the minimum; per image the rebound relative
  to the routed one and the difference of the minima; for uniform couplings and one update
  the length for the intact input and whether the predicted class is still ĵ; for uniform
  couplings the rise before k₊ in the order of Δ; for the projection the share of images on
  which it falls below zero at any removal count short of all capsules.
- Further readings: for every variant the largest rise over an earlier point on the grid up
  to k₊ (with the value at k₊ as last point), and the shares of images on which this rise and
  the rebound exceed the tolerance; the share of images with a negative projection at k₊.
  For fixed, routed, uniform and one update, minimum, rebound and the value at k₊ also as
  capsule lengths (not divided by the intact length), with the rebound over the routed one
  and the difference of the minima per image in that unit. Pointwise medians and quartiles
  of the curves, relative for the first four variants and as capsule lengths for the last
  four.
- The cosine is undefined where every capsule is removed; that point is not read. The
  calibration with uniform couplings follows the class these couplings predict for the
  calibration image.
- The checkpoints were trained with `ROUTING_ITERS` iterations; uniform couplings and one
  update are these networks evaluated with fewer iterations, not networks trained without
  routing. The run compares its fixed-coupling curves with the stored ones
  (`OUTCOMES_CURVE_TOL`, `OUTCOMES_COSINE_TOL`, both wide for these closed forms) and fails
  if they disagree; the other variants are covered by `tests/test_engine.py`. No tests of
  significance.

## Choice of score (margin check)
On the main set of every run, each capsule is also scored by its effect on the margin
m = ‖v_ĵ‖ − max_{j≠ĵ} ‖v_j‖, with the runner-up re-chosen after each ablation; the Taylor
margin estimate uses the intact runner-up. Reported: Taylor-margin against exact margin
(P@1%, τ), the exact length and exact margin rankings against each other (top-1% overlap,
τ), Taylor-length against exact margin (P@1%), and the share of single ablations that change
the runner-up or the prediction.

## Cost (descriptive)
One image per dataset (the first of the main set), batch size 1, reference run. GPU: the
forward pass, the gradient attributions and exact ablation (batched), with
`COST_WARMUP_GPU` warm-up and `COST_REPS_GPU` timed runs (`COST_REPS_EXACT_GPU` for exact
ablation). CPU of the same machine: `COST_WARMUP_CPU` warm-up and `COST_REPS_CPU` timed runs
(`COST_REPS_EXACT_CPU` for exact ablation). Medians and quartiles in milliseconds. Timings
are not compared across machines.

The app: `capsnet_routing_explorer.py` is run unmodified through Streamlit's test harness
(`streamlit.testing.v1.AppTest`), in a process of its own per dataset and device and with
the settings the app itself uses (no deterministic algorithms; the CPU runs see no GPU).
Images: `COST_IMAGES` per dataset, spread evenly over the main set, after `COST_APP_WARMUP`
warm-up images that are not among them. Per image, one run each:
- **new image:** the index is entered and "Load index" pressed; the time of the callback
  and the complete script run. Inside this run the functions the app calls are timed:
  routing trace with reconstruction; all attributions, of which the gradient attributions,
  exact ablation and the baselines; the deletion and insertion curves of the five rankings
  with their primary capsules; the scene page (building it, without storing it in the
  app's cache), with its size. The rest of the run (reading the image, the chapter
  figures, caching the scene page, Streamlit) is the difference, taken per image. The
  loads are repeated without the timers, and these repeated loads are the reference for
  the total.
- **rerun:** one chapter control is changed on the loaded image; no stage above runs, and
  the script builds every chapter figure again and takes the scene page from its cache.
- **first load:** a new process that loads the app on a fixed image, from creating the
  session to the end of the first script run, including the imports of the app, the
  start of the GPU, the model, the dataset and the complete work for that image, but not
  the start of Python and of Streamlit; `COST_FIRST_LOADS` processes, one after another,
  with the files already in the operating system's cache.
Reported: median, quartiles and range over the images (over the processes for the first
load). These are server-side times: sending the page to the browser and drawing it there
are not included, nor is the encoding of the messages that a served app sends (the scene
page of several megabytes among them). The harness compiles the script on every run and
reads the widget states from the element tree, which a served app does not; one session,
no other users. The repeated timings above and the stage timings inside the app follow
different protocols and are not compared with each other.

**Served app in a browser** (`run_cost.py --browser`, `results/cost_browser.json`): the
unmodified app is served by Streamlit, in a server process of its own per dataset and
device, and opened in a headless Chrome on the same machine with a window of
`COST_BROWSER_WINDOW` pixels (the viewport inside it is recorded with the results) and WebGL drawn by the graphics hardware. After the
`COST_APP_WARMUP` warm-up images, each of the `COST_IMAGES` images of the app runs is
opened once as a new page at the app's address for that image. Times run from the start of
the navigation to (i) the scene drawn, two animation frames after the scene script has set
it up, and (ii) the page complete: the moment from which the page shows the requested
image, the app no longer runs and no element of an earlier run remains, for
`COST_BROWSER_IDLE_MS` without interruption, and not before the scene is drawn. The
connections each page opens to the server are counted; a page that keeps its one
connection runs the app once. Reported: median, quartiles and range over the images. The page load includes the start of the page itself; the connection is the
loopback interface. Not measured: transfer over a network, other browsers, the first opening of the app in a browser, a new image
requested inside a running session, reruns and the interaction inside the scene.

## Figures and case studies
- Deletion curves use the first `FIG_CURVES_PER_CLASS` main-set images of each class; the
  magnitude scatter uses the first `FIG_MAGNITUDE_PER_CLASS`.
- Case studies are chosen by rule on the reference run: the correct main-set prediction with
  the largest φ, the correct one with the smallest margin between the two longest class
  capsules, and the misclassified-set image with the largest φ.
- The routing-scene screenshot is illustrative; WebGL rendering is not byte-reproducible.
  Every plotted value comes from a result file.

## Numerical precision
- All network computations are in single precision (float32), on the GPU where one is
  present. Double precision (float64) is used for: the whole network of the gate analysis
  (without the ε of the squash); the sums, squash and cosine of the fixed-coupling forms
  (the votes themselves are single precision); the reference of the tolerance calibration,
  of `run_precision.py` and of `run_cosine.py` (on the CPU); the routing of `run_cosine.py` on
  single-precision capsules; the primary capsules of the tie analysis; the
  statistics over images (the per-image values are formed from the single-precision arrays).
- The squash uses ε = 1e-8 under the square root of the squared norm.
- On a GPU, PyTorch's default (`torch.backends.cudnn.allow_tf32 = True`) lets cuDNN compute
  convolutions in TensorFloat-32 (TF32). No script changes this default, and none uses mixed
  precision. Matrix products do not use TF32 (`torch.backends.cuda.matmul.allow_tf32` is
  False by default), so routing runs in ordinary single precision.
- `experiments/run_precision.py`, on the calibration images of every run, repeats the
  computation as the experiments run it, with TF32 convolutions switched off, in single
  precision on the CPU, and in double precision on the CPU (the reference). Recorded: the
  differences from the reference of the two convolution outputs, the primary capsules, φ,
  the exact effects and the Taylor estimate; against the setting of the experiments, the
  predicted class, the true top-1% set, the rank metrics of the Taylor estimate and of the
  activation, and φ on the deletion grid in each setting's own order; τ and τ_c by the
  calibration rule in each setting; the predictions over the test set; whether a second
  process returns the same arrays; whether the values equal the stored fidelity records.
- `experiments/run_cosine.py`, on every run, measures the numerical error of the direction
  of v_ĵ where it is short. Images: by the stored additivity record of the run, the
  `COSINE_SHORTEST` images with the shortest v_ĵ at the minimum before k₊ and
  `COSINE_SPREAD` images at evenly spaced ranks among the others. The removal order and the
  two positions (that minimum, and k₊) are those of the computation as the experiments run
  it, which is repeated and compared with the stored record. Recorded at both positions:
  length and cosine, and the difference of the capsule vector from the reference relative
  to its length, as run, with TF32 convolutions switched off, with the primary capsules as
  run and the routing in double precision, and in double precision on the CPU (the
  reference); with couplings held fixed, norm and cosine of s_ĵ at its minimum on the grid,
  at k₊ and at the routed minimum, from the votes of each setting; and the minimum found
  again along the same order with the routing in double precision (its position, length
  and cosine). The reference keeps the removal set of the single-precision run, so the
  differences are those of the reported values. The largest differences are those observed
  on the sample, not bounds.
- Switching TF32 off, on the GPU or by moving to the CPU, changes values at the level of
  these differences. The grouping of forward passes into batches changes them less; the
  tolerances `OUTCOMES_CURVE_TOL` and `OUTCOMES_COSINE_TOL` allow for it.

## Provenance and determinism
The experiment scripts (`experiments/run_*.py`) and `scripts/figure_data.py` call
`set_determinism`: deterministic cuDNN kernels, no selection of convolution algorithms by
timing, and `torch.use_deterministic_algorithms(True, warn_only=True)`. The app, the tests,
the training script, the other figure scripts and the app runs of the cost benchmark do not.
Every result file records its command line, a fingerprint of the source code, library
versions and the device; the files of the experiments on images also the image indices and
the checkpoint md5. The files of `run_precision.py`, `run_cosine.py`, `run_outcomes.py` and
`run_aggregation.py` and the summary files also record the platform and the precision and
determinism settings in force. Seeds are constants of the fingerprinted
`explorer/protocol.py`. The summary files and the experiments that read stored results
record the md5 of the files they read, with two exceptions: `run_precision.py` records none
for the fidelity and additivity results it compares against, and `run_additivity.py`
records the md5 of the reference run's misclassified-set result and, with
`--reference-tolerance`, of the reference run's additivity result, but not of the main-set
fidelity result of the run it analyses, of which it checks the checkpoint md5. Paper
numbers are generated from these files, never typed by hand.
