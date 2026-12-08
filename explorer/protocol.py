"""
Single source of truth for the protocol constants (see PROTOCOL.md), except
ROUTING_ITERS, which lives with the model definitions in explorer/registry.py, and
RANKINGS, which lives in experiments/run_outcomes.py.

Code imports these names, and the numbers of the manuscript are generated from
them, so no protocol number is typed anywhere else.
Lives in the explorer package so the app and the experiments share it.
Each constant names where its value comes from.
"""

# ---------------------------------------------------------------- sampling (PROTOCOL.md, "Image sets")
SEED = 2026                  # main-set / bootstrap / randomisation seed
N_PER_CLASS = 50             # main set: images per class from the test split
MISCLASSIFIED_MAX = 100      # misclassified set: at most this many test errors per dataset
MISCLASSIFIED_SEED_OFFSET = 1
PILOT_SEED = 0               # pilot set, excluded from all sets
PILOT_N = 30

# ---------------------------------------------------------------- metrics (PROTOCOL.md, "Metrics")
TOPK_FRACS = (0.01, 0.05)    # top-k fractions for P@k; the first is the primary metric
TOP_SET_FRAC = 0.05          # top-set Spearman and magnitude metrics use the true top set of this size
FAR_FACTOR = 1.5             # a per-capsule estimate this far off Δ (either way), or of the wrong sign, counts as far
BUDGETS = (0.01, 0.02, 0.05, 0.10)   # group-deletion budgets
CURVE_STEPS = 40             # log-spaced deletion curve resolution

# ---------------------------------------------------------------- statistics (PROTOCOL.md, "Statistics")
N_BOOT = 5000
CI_LEVEL = 0.95
BCA_SKEW_THRESHOLD = 1.0     # BCa intervals when |skewness| exceeds this
ALPHA = 0.05                 # Holm family-wise level for the confirmatory tests
CONFIRMATORY = (("H1", "taylor_frozen"), ("H2", "coupling"))
PRIMARY_METRIC = "p1"

# ---------------------------------------------------------------- models / datasets
DATASETS = ("mnist", "fashionmnist", "cifar10")
SEED_VARIANTS = ("seed42", "seed123", "seed456")      # three training runs per dataset
VARIANTS = SEED_VARIANTS
# analyses on one run per dataset (tests, misclassified set, classification during deletion on the
# additivity set, aggregation, case studies, cost, app):
# the run with the highest test accuracy on each dataset
REFERENCE_VARIANT = {"mnist": "seed123", "fashionmnist": "seed123", "cifar10": "seed42"}

# ---------------------------------------------------------------- cost benchmark
COST_WARMUP_GPU, COST_REPS_GPU, COST_REPS_EXACT_GPU = 20, 200, 50
COST_WARMUP_CPU, COST_REPS_CPU, COST_REPS_EXACT_CPU = 3, 20, 3
COST_IMAGES, COST_APP_WARMUP, COST_FIRST_LOADS, COST_APP_TIMEOUT_S = 20, 2, 5, 600
# Served app in a browser: window of the browser, and how long the page must stay idle to count as complete.
COST_BROWSER_WINDOW, COST_BROWSER_IDLE_MS = (1440, 900), 1000
# Response-time limits in ms (Nielsen, Usability Engineering, 1993, ch. 5): about the limit
# for a reaction that feels instantaneous, for an uninterrupted flow of thought, and for
# keeping the user's attention on the dialogue.
RESPONSE_LIMITS_MS = (100, 1000, 10000)
INTERACTIVE_MS = RESPONSE_LIMITS_MS[0]


# ---------------------------------------------------------------- gate analysis (experiments/run_gates.py)
GATE_NOISE_SIGMAS = (0.1, 0.3, 0.5, 1.0, 0.02)   # each image draws its noise in this order
GATE_STEPS = 41        # gate α on a uniform grid over [0, 1]
GATE_MATCHED_DRAWS = 20   # noise draws per image at the sizes of its own Taylor error

# ---------------------------------------------------------------- ties in the activation baseline (experiments/run_ties.py)
TIE_RANDOM_ORDERS = 20     # random orders of the tied capsules per image, for the deletion curve

# ---------------------------------------------------------------- group deletion against additivity (PROTOCOL.md)
ADDITIVITY_CALIBRATION_PER_CLASS = 1     # calibration of float32 as run against float64: the first main-set image of each class
ADDITIVITY_TOL_QUANTILE = 0.999
ADDITIVITY_TOL_FACTOR = 10               # τ, τ_c = factor × that quantile of |float32 as run − float64| (on a GPU with cuDNN's TF32 convolutions)
ADDITIVITY_TOL_SENSITIVITY = (0.1, 1.0, 10.0)
OUTCOMES_CURVE_TOL = 1e-5                # classification during group deletion: agreement of φ/φ0 with the stored curves
OUTCOMES_COSINE_TOL = 1e-4               # and of the cosine with the stored one
COSINE_SHORTEST = 100                    # direction of short capsules in double precision (experiments/run_cosine.py):
COSINE_SPREAD = 100                      # the images with the shortest capsule at the minimum, and as many spread over the rest

# ---------------------------------------------------------------- figure data (scripts/figure_data.py)
FIG_CURVES_PER_CLASS = 10
FIG_MAGNITUDE_PER_CLASS = 5
FIG_GATES_PER_CLASS = 1

# ---------------------------------------------------------------- methods (PROTOCOL.md, "Reference and methods")
GRADIENT_METHODS = ("taylor", "taylor_frozen", "g_A", "g_C")
BASELINE_METHODS = ("activation", "coupling", "act_x_coupling", "random")
METHODS = GRADIENT_METHODS + BASELINE_METHODS
MAGNITUDE_METHODS = ("taylor", "taylor_frozen")   # methods that estimate Δ itself
SANITY_METHODS = ("exact", "taylor", "taylor_frozen", "g_A", "g_C", "activation", "coupling")
# (random is excluded from the randomisation check: its map does not depend on the model.)
DELETION_FIGURE_METHODS = ("exact", "taylor", "taylor_frozen", "g_C", "g_A", "activation")

# ---------------------------------------------------------------- numerical tolerances
TIE_EPS = 1e-9          # consensus: coupling to ĵ above every other class's plus this; below the float32 spacing, so a strict inequality
SOFTMAX_TOL = 1e-3      # app sanity check: |Σ_j c_ij − 1| below this counts as a valid softmax
STORED_CURVES = 20      # full deletion curves kept per run (first images), for inspection

# ---------------------------------------------------------------- app display
ROUTE_DRAW_MIN = 0.01   # the 3D scene draws a route only if its coupling exceeds this (display choice)
