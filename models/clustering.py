"""
models.clustering — port of Qlustering_matlab_files onto the shared QTNModel contract.

Same physics as models.classification (steady-state population readout on the q
output sites), but unsupervised: cost() derives its own pseudo-target from the
model's own current output-population readout instead of from an external label.

- General cost (Qlustering_matlab_files/QlusteringCost.m): pseudo-target = hard
  one-hot at argmax(p) -- whichever output site currently holds the most
  population. Rewards confident (near-one-hot) assignments with no ground truth
  involved.
- Margin-based cost (Q-means/QmeansCost3.m -- the actual function used for the
  reference paper's localization/IPR benchmark; confirmed against that paper's
  saved MATLAB workspaces, which all reference QmeansCost3 by name), only valid
  for output_sites == 2: pseudo-target is a soft 3-valued label from
  thresholding the two output populations p[0]/p[1] against a margins=(lo, hi)
  window -- p[0] > hi -> confidently site 0 -> [1,0]; p[1] > hi -> confidently
  site 1 -> [0,1]; otherwise (both within [lo, hi], the ambiguous band around
  0.5) -> [0.5, 0.5]. Selected by passing `margins` to __init__. QmeansCost3.m's
  own default is margins=(0.45, 0.55) -- lo+hi == 1 is the NORMAL, intended
  case here (an earlier version of this port compared p[0]/p[1] against the
  window with the branches inverted, which made lo+hi==1 degenerate instead;
  that was a porting bug, now fixed and covered by
  tests/test_models_clustering.py's regression tests).

Both the general and IPR-style costs are self-referential (each sample's
pseudo-target depends only on that sample's own populations), which lets
gradient descent (training/optimizers.adam_train) collapse every sample onto
the same single output site -- a global minimum (cost 0) just as valid as a
genuinely diverse clustering, since nothing in the per-sample objective
rewards diversity ACROSS samples. QlusteringFunction.m's original MATLAB
optimizer avoids this via a search-level rule (reject any candidate that
empties a cluster) rather than a cost-function change; that same search is
ported here as training/qlustering_search.py for anyone who wants the
literal MATLAB training algorithm.

For the default Adam/adjoint training path, the general cost instead defaults
to a diversity_penalty (opt-out via diversity_penalty=0.0, which recovers
QlusteringCost.m's exact math): pseudo-target selection is biased away from
whichever output site an exponentially-decayed running occupancy estimate
(_occupancy_ema) says is currently overrepresented, so confidently assigning
everyone to one site stops being cost-free. This is NOT in the MATLAB
reference -- empirically (see project notes) it avoids collapse and reaches
noticeably better Rand-Index/purity than both plain Adam and the ported
search optimizer, at the cost of ClusteringModel.cost() becoming a stateful
function of training history rather than a pure function of rho. Because of
that statefulness, cost() is not amenable to finite-difference gradient
checks with diversity_penalty > 0 (the running EMA drifts between the +eps
and -eps probes) -- use diversity_penalty=0.0 to validate the analytic
gradient, and diversity_penalty=0.0 in the margin-based branch always (the
penalty only ever applies when margins is None).

Ground-truth labels are never used inside either cost -- callers still pass
integer labels through adam_train's `targets` argument (see clustering_score_fn
below), but ClusteringModel.cost() ignores the `target` argument entirely.
"""

import numpy as np

from core.dynamics import compute_steady_state
from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from core.observables import site_population
from data.encodings import amplitude_encode
from models.base import QTNModel, Topology, output_slice, population_squared_distance_cost
from training.metrics import rand_index, adjusted_rand_index, cluster_purity


class ClusteringModel(QTNModel):
    def __init__(
        self, topo: Topology, gamma_in: np.ndarray, gamma_out: np.ndarray, gamma_dep: float,
        margins: tuple = None, diversity_penalty: float = 2.0, diversity_decay: float = 0.98,
    ):
        if margins is not None and topo.output_sites != 2:
            raise ValueError(
                "margins (QmeansCost3.m-style clustering cost) requires exactly 2 output sites, "
                f"got output_sites={topo.output_sites}"
            )
        self._topo             = topo
        self.gamma_in           = gamma_in
        self.gamma_out          = gamma_out
        self.gamma_dep          = gamma_dep
        self.margins            = margins
        self.diversity_penalty  = diversity_penalty
        self.diversity_decay    = diversity_decay
        self._occupancy_ema     = np.full(topo.output_sites, 1.0 / topo.output_sites)

    def topology(self) -> Topology:
        return self._topo

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Amplitude-encode the raw feature vector onto the k input sites."""
        return amplitude_encode(x)

    def cost(self, rho: np.ndarray, target) -> tuple[float, np.ndarray]:
        """
        Squared distance between normalized output-site populations and a
        pseudo-target derived from those same populations (see module
        docstring). `target` is accepted to satisfy the QTNModel contract but
        is never consulted -- clustering is unsupervised.
        """
        out_sl = output_slice(self._topo)
        pop, total = site_population(rho, out_sl)
        if abs(total) < 1e-12:
            return 1.0, np.zeros_like(rho)
        p = pop / total

        if self.margins is None:
            biased = p - self.diversity_penalty * self._occupancy_ema
            chosen = int(np.argmax(biased))
            pseudo_target = np.zeros_like(p)
            pseudo_target[chosen] = 1.0

            if self.diversity_penalty:
                onehot_chosen = np.zeros_like(self._occupancy_ema)
                onehot_chosen[chosen] = 1.0
                self._occupancy_ema = (
                    self.diversity_decay * self._occupancy_ema
                    + (1 - self.diversity_decay) * onehot_chosen
                )
        else:
            # Port of QmeansCost3.m's Cost Function section: confident when a
            # population clears the upper margin, ambiguous ([0.5, 0.5]) in
            # the band around 0.5 between lo and hi. lo+hi == 1 (e.g. the
            # reference's own (0.45, 0.55)) is the normal case, not a
            # degenerate one -- p[0] > hi and p[1] > hi are mutually
            # exclusive whenever hi >= 0.5, since p[0] + p[1] == 1.
            hi = max(self.margins)
            if p[0] > hi:
                pseudo_target = np.array([1.0, 0.0])
            elif p[1] > hi:
                pseudo_target = np.array([0.0, 1.0])
            else:
                pseudo_target = np.array([0.5, 0.5])

        return population_squared_distance_cost(pop, total, pseudo_target, rho, out_sl)

    def predict_populations(self, H_vec: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Forward pass at a fixed H_vec: normalized output-site populations for input x."""
        topo = self._topo
        H_net = H_from_vec(H_vec, topo.input_sites, topo.latent, topo.output_sites,
                            topo.inter_input, topo.inter_output)
        L = build_L_plain(topo.input_sites, topo.latent, topo.output_sites, H_net,
                           self.gamma_in, self.gamma_out, self.gamma_dep, topo.inter_input, topo.inter_output)
        rho_s = compute_steady_state(self.encode(x), L, topo.input_sites, topo.latent,
                                      topo.output_sites, topo.inter_input, topo.inter_output)
        pop, _ = site_population(rho_s, output_slice(topo), normalize=True)
        return pop

    def predict_label(self, H_vec: np.ndarray, x: np.ndarray) -> int:
        """Predicted cluster = argmax of the output-site population readout."""
        return int(np.argmax(self.predict_populations(H_vec, x)))


def clustering_score_fn(
    model: "ClusteringModel", H_vec: np.ndarray, inputs: list, targets: list,
) -> dict:
    """
    training.optimizers.adam_train's score_fn for ClusteringModel. `targets`
    here are ground-truth integer labels, read only for reporting -- never
    consulted by ClusteringModel.cost(). Rand-Index/purity are permutation
    invariant, so they're meaningful even though cluster indices carry no
    inherent correspondence to true labels.
    """
    n_clusters = model.topology().output_sites
    y_true = np.asarray(targets)
    y_pred = np.array([model.predict_label(H_vec, x) for x in inputs])
    return {
        'rand_index':          rand_index(y_true, y_pred),
        'adjusted_rand_index': adjusted_rand_index(y_true, y_pred),
        'purity':              cluster_purity(y_true, y_pred, n_clusters),
    }
