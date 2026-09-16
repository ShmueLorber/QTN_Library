# QTN Library

A quantum-transport-network (QTN) engine for machine learning: a single-particle
layered-site-chain Hamiltonian, driven to a Lindblad steady state, reused as the
computational core for **classification** and **clustering** tasks. The physics
is trained end-to-end with an analytic adjoint gradient and Adam — no autodiff
framework required.
The research establishing these models is published in:

Lorber, S., Zimron, O., Zak, I. L., Milo, A., & Dubi, Y. (2024). Using quantum transport networks for classification: A path toward quantum computing for machine learning. Physical Review Applied, 22(1), 014041.‏

Lorber, S., & Dubi, Y. (2026). Qlustering for Data Clustering via Network-Based Quantum Transport. arXiv preprint arXiv:2605.10844.‏

## Classification vs. clustering

Both tasks reuse the exact same physics (`core/`) and training loop
(`training/adjoint.py`, `training/optimizers.py`); they differ only in `cost()`:

- **Classification** (`models/classification.py`): cost is the squared distance
  between normalized decoder-site populations and an external one-hot label —
  ordinary supervised learning.
- **Clustering** (`models/clustering.py`): unsupervised — `cost()` never looks at
  the ground-truth label. Instead it builds a pseudo-target from the model's own
  current readout (hard argmax, or a boundaries-based soft rule for exactly 2
  clusters) and trains toward that. Because a purely self-referential objective
  can collapse every sample onto one cluster, the default cost includes a
  diversity penalty that biases pseudo-target selection away from whatever
  cluster an exponential moving average says is overrepresented. Ground-truth
  labels are only used for reporting (Rand-Index / adjusted Rand-Index / purity
  in `training/metrics.py`), never inside the cost function.

**Adam vs. the hill-climbing search, for clustering:** the diversity penalty
above only *reduces* collapse empirically — it doesn't prevent it structurally,
and `adam_train` can still leave an output site completely empty (two true
clusters merged into one predicted cluster). `training/qlustering_search.py`'s
zeroth-order hill-climb avoids this by construction: it rejects any candidate
move that would leave an output-site cluster empty. Repeated runs of it,
combined via `training/consensus.py`, reproduced the reference paper's
position-task Rand-Index/adjusted Rand-Index numbers essentially exactly,
where `adam_train` alone fell noticeably short due to collapse. **For
clustering, prefer `qlustering_search_train` (with consensus over several
runs) over `adam_train`** — Adam remains the default/simpler path for
classification, where there's no self-referential objective to collapse.

For clustering, `training/consensus.py` also supports running many independent
trainings and combining them via UPGMA hierarchical clustering of their
co-association matrix — generally more robust than any single run, and the
recommended way to run whichever trainer you pick.

## The model contract

Every task is a `QTNModel` (`models/base.py`):

```python
class QTNModel(ABC):
    def topology(self) -> Topology: ...          # site-chain sizes
    def encode(self, x) -> np.ndarray: ...        # classical x -> psi_in
    def cost(self, rho, target) -> tuple[float, np.ndarray]: ...  # (value, dC/drho)
```

`training/adjoint.py` and `training/optimizers.py` know nothing about what a
specific model measures — they only call `encode()` and `cost()`. This is what lets
classification and clustering (and any future task) share one physics engine and
one optimizer.

## How it works

1. **Topology** — a chain of sites: `vacuum -> encoder -> [inter_k] -> latent -> [inter_q] -> decoder`.
   Only adjacent layers are coupled; skip connections are blocked by construction.
2. **Encode** — a classical feature vector is amplitude-encoded (L2-normalized) onto
   the encoder sites as `psi_in`.
3. **Steady state** — a trainable Hamiltonian `H(H_vec)` plus fixed input/output/dephasing
   Lindblad dissipators define a generator `L`. The single-particle steady state `rho_s`
   solves `L . vec(rho_s) = b` directly (rank-1 method), rather than propagating in time.
4. **Readout** — the normalized population on the decoder sites is the model's output
   distribution (used for both classification labels and cluster assignments).
5. **Cost + gradient** — each task defines `cost(rho_s, target) -> (value, dC/drho_s)`.
   `training/adjoint.py` implicitly differentiates the steady-state solve and pulls the
   gradient back through the Hamiltonian's parameterization, giving `dC/dH_vec` with one
   forward and one adjoint linear solve per sample (no per-parameter finite differences).
6. **Train** — `training/optimizers.py` runs Adam over `H_vec` for any model that
   implements the contract below.



## Repository layout

```
core/                       physics engine — task-agnostic, no ML concepts
  topology.py                 site-chain labelling, print_H_net
  hamiltonian.py               H_from_vec, random_H_vec, kron_all
  lindblad.py                  dissipator(), build_L_plain and its pieces
  dynamics.py                  compute_steady_state, propagate_expm/lindblad, final_rho
  observables.py                coherence_l1, uhlmann_fidelity, site_population

models/                     task heads — each defines encode()/cost(), reuses core/
  base.py                      QTNModel contract, Topology, shared population-distance cost
  classification.py             supervised: cross-entropy-like cost vs. a one-hot label
  clustering.py                 unsupervised: cost vs. a pseudo-target derived from the
                                 model's own readout, with a diversity penalty against
                                 collapsing every sample onto one cluster

training/                  generic optimizer + adjoint gradient, no task-specific code
  adjoint.py                    batch_cost_and_gradient — the implicit-diff adjoint solve
  optimizers.py                 adam_train, parameterized by a QTNModel
  splits.py                     train/val split utility
  metrics.py                    classification metrics (accuracy/precision/recall) and
                                 clustering metrics (Rand-Index, adjusted Rand-Index, purity)
  consensus.py                   consensus clustering: co-association matrix + UPGMA
  qlustering_search.py           zeroth-order search optimizer (MATLAB-faithful); usually
                                  preferred over adam_train for clustering, since it rejects
                                  any move that empties a cluster instead of just discouraging
                                  it -- see "Adam vs. the hill-climbing search" above

data/                       dataset construction / classical -> quantum encoding
  encodings.py                  amplitude_encode (L2-normalize onto the unit sphere)
  datasets.py                   synthetic generators (Overlap3D, IPR) + the Iris dataset

viz/                        plotting, decoupled from core/training internals
  dynamics_plots.py             coherence/population trajectories
  training_curves.py             cost + score curves from a training run
  confusion.py                    confusion-matrix heatmaps
  dataset_plots.py                 dataset sanity-check scatter plots
  consensus_plots.py                consensus-clustering dendrogram

examples/                  one runnable script per model/dataset combination
tests/                      mirrors the src layout (test_core_*, test_models_*, ...)
```

## Installation

Requires Python >= 3.10.

```bash
pip install -e .
```

Dependencies: `numpy`, `scipy`, `matplotlib`.

## Quickstart

```python
import numpy as np
from core.hamiltonian import random_H_vec
from data.datasets import generate_iris_dataset
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
from training.optimizers import adam_train
from training.splits import train_val_split

inputs, targets, labels = generate_iris_dataset()
inputs_train, targets_train, labels_train, inputs_val, targets_val, labels_val = train_val_split(
    inputs, targets, labels, val_fraction=0.25, seed=0,
)

topo = Topology(encoder_neurons=4, latent=4, decoder_neurons=3)
model = ClassificationModel(topo, gamma_in=np.ones(4), gamma_out=np.ones(3), gamma_dep=0.03)
H_vec_init = random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=0)

H_trained, train_history, checkpoints = adam_train(
    model, H_vec_init, inputs_train, targets_train,
    n_steps=300, lr=0.05, print_every=20,
    inputs_val=inputs_val, targets_val=targets_val,
    score_fn=classification_score_fn,
)

preds = np.array([model.predict_label(H_trained, x) for x in inputs_val])
print("val accuracy:", np.mean(preds == labels_val))
```

See `examples/` for complete, runnable scripts with visualization:

| Script | Task | Dataset |
|---|---|---|
| `classification_ipr.py` | classification | synthetic IPR (localization) |
| `classification_overlap3d.py` | classification | synthetic Overlap3D |
| `clustering_ipr.py` | clustering | synthetic IPR |
| `clustering_overlap3d.py` | clustering | synthetic Overlap3D |
| `clustering_iris.py` | clustering | Iris |
| `clustering_consensus.py` | consensus clustering (repeated runs + UPGMA) | Overlap3D |

Run any example directly, e.g.:

```bash
python examples/clustering_iris.py
```



## Testing

```bash
pytest
```

