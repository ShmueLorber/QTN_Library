"""
data.datasets — synthetic classification dataset generators.

Ports of the user's MATLAB research generators. Both produce classical
feature vectors that are already unit-normalized, so models.classification's
encode() (L2-normalize) is a harmless no-op on top -- no separate encoding
step is needed here.
"""

import numpy as np


def generate_overlap3d_dataset(
    centers: np.ndarray, num_states: int, width: float, seed: int = None,
) -> tuple[list, list, np.ndarray]:
    """
    Port of Overlap3DWaveFunctionGenerator.m.

    centers: (q, 3) array, one direction per group (need not be pre-normalized).
    width:   0 = samples sit exactly on the group's center direction,
             1 = samples are uniform on the unit 2-sphere (center ignored).
    num_states is split across the q groups as evenly as possible (remainder
    distributed to the first groups), unlike the MATLAB round()-based split.

    Returns (inputs, targets, labels): inputs are unit vectors in R^3,
    targets are one-hot(q), labels are 0..q-1 ints.
    """
    rng = np.random.default_rng(seed)
    q = centers.shape[0]
    base, extra = divmod(num_states, q)
    counts = [base + 1 if i < extra else base for i in range(q)]

    inputs, targets, labels = [], [], []
    eye_q = np.eye(q)
    for i in range(q):
        n = counts[i]
        if n == 0:
            continue
        center_dir = centers[i] / np.linalg.norm(centers[i])

        uniform_points = rng.standard_normal((n, 3))
        uniform_points /= np.linalg.norm(uniform_points, axis=1, keepdims=True)

        interpolated = (1 - width) * center_dir + width * uniform_points
        interpolated /= np.linalg.norm(interpolated, axis=1, keepdims=True)

        inputs.extend(interpolated[j] for j in range(n))
        targets.extend([eye_q[i]] * n)
        labels.extend([i] * n)

    return inputs, targets, np.array(labels)


def ipr(psi: np.ndarray) -> float:
    """Inverse participation ratio: 1/sum(|psi_i|^4). k (uniform) down to 1 (one-hot)."""
    return 1.0 / np.sum(psi ** 4)


def generate_ipr_dataset(
    k: int, boundaries: tuple, num_states: int, seed: int = None, max_attempts: int = 100_000,
) -> tuple[list, list, np.ndarray]:
    """
    Port of IPRgenerator.m.

    boundaries = (b_hi, b_lo), b_hi > b_lo (NOT [low, high] despite the MATLAB
    docstring -- confirmed against a real IPRgenerator(10,[7 5],20) run: group 1
    rejection-samples until ipr >= b_hi (delocalized), group 2 until
    ipr <= b_lo (localized), leaving a gap between the two thresholds.

    First half of num_states = label 0 (delocalized/high-IPR), second half =
    label 1 (localized/low-IPR). Includes the same 3 hardcoded edge states
    (fully uniform, uniform-minus-one-site, one-hot) at the same relative
    positions (start of group 0, and end of group 1).

    Returns (inputs, targets, labels): inputs are unit vectors in R^k,
    targets are one-hot(2), labels are 0/1 ints.
    """
    b_hi, b_lo = boundaries
    rng = np.random.default_rng(seed)
    n0 = num_states // 2
    n1 = num_states - n0

    def sample_until(low, high, threshold, is_floor):
        for _ in range(max_attempts):
            raw = low + (high - low) * rng.random(k)
            psi = raw / np.linalg.norm(raw)
            psi_ipr = ipr(psi)
            if (psi_ipr >= threshold) if is_floor else (psi_ipr <= threshold):
                return psi
        raise RuntimeError(
            f"generate_ipr_dataset: could not reach IPR threshold {threshold} "
            f"for k={k} within {max_attempts} attempts"
        )

    group0 = [sample_until(0.2, 0.6, b_hi, is_floor=True) for _ in range(n0)]
    group1 = [sample_until(0.0, 0.6, b_lo, is_floor=False) for _ in range(n1)]

    group0[0] = np.sqrt(np.full(k, 1.0 / k))
    if n0 > 1:
        near_uniform = np.zeros(k)
        near_uniform[1:] = np.sqrt(1.0 / (k - 1))
        group0[1] = near_uniform
    one_hot = np.zeros(k)
    one_hot[0] = 1.0
    group1[-1] = one_hot

    inputs = group0 + group1
    labels = np.array([0] * n0 + [1] * n1)
    eye2   = np.eye(2)
    targets = [eye2[l] for l in labels]
    return inputs, targets, labels
