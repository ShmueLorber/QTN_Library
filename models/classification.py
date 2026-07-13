"""
models.classification — port of Classification_matlab_files onto the shared
QTNModel contract (models/base.py).

Reuses core/ as-is: the MATLAB reference computes the steady state via
null(L_full) (full eigendecomposition) and optimizes with PSO; here the same
physics (core/hamiltonian.py:H_from_vec, core/lindblad.py:build_L_plain) is
solved via the rank-1 method (core/dynamics.py:compute_steady_state) and
trained via the generic adjoint gradient + Adam (training/), both already
validated against the null-space/finite-difference references.

Readout = decoder-site population ratios (core/observables.py:site_population)
— steady-state population and output current are the same observable here, so
no separate current-extraction path is needed. Cost = squared Euclidean
distance to a one-hot label, matching Classification_matlab_files/parallelCF.m's
sum(vecnorm(J_vec - J_TS, 2, 1).^2).
"""

import numpy as np

from core.dynamics import compute_steady_state
from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from core.observables import site_population
from data.encodings import amplitude_encode
from models.base import QTNModel, Topology, decoder_slice, population_squared_distance_cost
from training.metrics import accuracy_precision_recall


class ClassificationModel(QTNModel):
    def __init__(self, topo: Topology, gamma_in: np.ndarray, gamma_out: np.ndarray, gamma_dep: float):
        self._topo     = topo
        self.gamma_in  = gamma_in
        self.gamma_out = gamma_out
        self.gamma_dep = gamma_dep

    def topology(self) -> Topology:
        return self._topo

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Amplitude-encode the raw feature vector onto the k encoder sites."""
        return amplitude_encode(x)

    def cost(self, rho: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Squared Euclidean distance between normalized decoder-site populations
        and a one-hot target label.
        """
        d_sl = decoder_slice(self._topo)
        pop, total = site_population(rho, d_sl)
        return population_squared_distance_cost(pop, total, target, rho, d_sl)

    def predict_populations(self, H_vec: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Forward pass at a fixed H_vec: normalized decoder-site populations for input x."""
        topo = self._topo
        H_net = H_from_vec(H_vec, topo.encoder_neurons, topo.latent, topo.decoder_neurons,
                            topo.inter_k, topo.inter_q)
        L = build_L_plain(topo.encoder_neurons, topo.latent, topo.decoder_neurons, H_net,
                           self.gamma_in, self.gamma_out, self.gamma_dep, topo.inter_k, topo.inter_q)
        rho_s = compute_steady_state(self.encode(x), L, topo.encoder_neurons, topo.latent,
                                      topo.decoder_neurons, topo.inter_k, topo.inter_q)
        pop, _ = site_population(rho_s, decoder_slice(topo), normalize=True)
        return pop

    def predict_label(self, H_vec: np.ndarray, x: np.ndarray) -> int:
        """Predicted class = argmax of the decoder-site population readout."""
        return int(np.argmax(self.predict_populations(H_vec, x)))


def classification_score_fn(
    model: "ClassificationModel", H_vec: np.ndarray, inputs: list, targets: list,
) -> dict:
    """
    training.optimizers.adam_train's score_fn for ClassificationModel: macro
    accuracy/precision/recall (targets are one-hot, as elsewhere in this module).
    """
    n_classes = model.topology().decoder_neurons
    y_true = np.array([int(np.argmax(t)) for t in targets])
    y_pred = np.array([model.predict_label(H_vec, x) for x in inputs])
    m = accuracy_precision_recall(y_true, y_pred, n_classes)
    return {'accuracy': m.accuracy, 'precision': m.precision, 'recall': m.recall}
