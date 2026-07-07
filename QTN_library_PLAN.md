# QTN_library — architecture plan

Reusing the physics from QAutoencoder for new ML problems (classification, clustering)
on top of the same layered-site-chain Hamiltonian / Lindblad steady-state engine.

## Status (2026-07-07)

**Autoencoder is out of scope for now.** `QAutoencoder` was only a beta prototype;
`models/autoencoder.py` is not being ported. Current focus is **classification and
clustering**, built on top of:
- `core/` — done (migrated from `QAutoencoder`).
- `models/base.py` + `training/adjoint.py` + `training/optimizers.py` — the shared
  model/training contract, generalized from `QAutoencoder`'s `autoencoder_training.py`
  (`_pullback_H_grad` / `batch_cost_and_gradient` / `adam_train`) so it carries no
  autoencoder-specific slicing. See "Key design decision" below.
- `models/classification.py`, `models/clustering.py` — next, built on the above.

Revisit the autoencoder port later if/when it's needed again.

## Directory structure

```
QTN_library/
├── core/                       # physics engine — task-agnostic, no ML concepts
│   ├── topology.py             # site-chain / layer_mask builder, _site_labels, print_H_net
│   ├── hamiltonian.py          # H_build, H_from_vec, random_H_vec, kron_all
│   ├── lindblad.py             # dissipator, build_input_dissipators, build_output_dissipators,
│   │                           #   build_network_dephasing, build_L_plain, lindbladian
│   ├── dynamics.py             # compute_steady_state, propagate_expm, propagate_lindblad, final_rho
│   └── observables.py          # coherence_l1, uhlmann_fidelity, _sqrtm_psd, population readout
│
├── models/                     # task heads — each defines encode() + cost()/grad, reuses core
│   ├── base.py                 # abstract QTNModel: topology(), encode(x)->psi_in, cost(rho_s, target)
│   │                           #   -> (value, d(cost)/d(rho_s))   <- the shared contract
│   ├── autoencoder.py          # OUT OF SCOPE for now (beta prototype, not being ported)
│   ├── classification.py       # readout populations at labeled output nodes -> cross-entropy vs one-hot
│   └── clustering.py           # unsupervised: cost over batch readout distributions (open question, see below)
│
├── training/                   # generic optimizer + adjoint gradient, no task-specific code
│   ├── adjoint.py              # _pullback_H_grad generalized: d(rho_s)/dH_i pulled back against
│   │                           #   whatever model.cost supplies as d(cost)/d(rho_s)
│   ├── optimizers.py           # adam_train, parameterized by a QTNModel instance
│   └── splits.py               # train/val/test split utilities
│
├── data/                       # dataset construction / classical->quantum encoding
│   ├── encodings.py            # entangled_qubits, amplitude/basis encoding, gamma_in construction
│   ├── noise_channels.py       # noise.py's channel injection for robustness training
│   └── datasets.py             # synthetic + real dataset loaders returning (psi_in, target) pairs
│
├── viz/                         # all plotting, decoupled from core/training internals
│   ├── network.py               # print_H_net, topology diagrams
│   ├── dynamics_plots.py        # plot_coherence, plot_populations
│   └── training_curves.py       # loss/accuracy curves, phase diagrams
│
├── tests/                        # mirrors src layout: test_core_*, test_models_*, test_training_*
├── examples/                     # one runnable script per model: autoencoder/classification/clustering
└── pyproject.toml / README.md
```

## Key design decision: the model/training boundary

`training/adjoint.py` should know nothing about autoencoders vs. classifiers. The contract:
every model exposes `cost(rho_s, target) -> (value, dC/drho_s)`, and `training` does the
adjoint chain rule (`dC/dH_i = dC/drho_s . d(rho_s)/dH_i`) generically. Today
`_pullback_H_grad`/`batch_cost_and_gradient` in `autoencoder_training.py` have the autoencoder's
slicing baked in — that coupling needs to be broken during the port.

## Classification / clustering, concretely

- **Classification**: same topology, `psi_in` = encoded input, cost = cross-entropy (or MSE)
  between softmax of output-node populations and a one-hot label. No new physics — just a
  different `cost()`.
- **Clustering**: unsupervised, no label. Open design question to resolve before/while building:
  either (a) cost that maximizes inter-sample separation in output populations across a batch
  (e.g. negative variance/entropy objective), or (b) contrastive-style cost using assumed pair
  similarity. Decide once it's clear what "cluster" should mean physically (attractor states?
  population entropy?).

## Migration / dedup (do this first)

`H_build`, `dissipator`, `lindbladian`, `kron_all` etc. currently exist three times with drift:
`QAutoencoder_project.py` (monolith), `noise.py`, `steady_state_current.py`. Treat
`steady_state_current.py` as canonical (it's the `H_from_vec`/`random_H_vec` parameterized
version suited for optimization), pull plotting-only bits from `noise.py` into `viz`, and drop
the monolith's duplicates entirely rather than porting all three.
