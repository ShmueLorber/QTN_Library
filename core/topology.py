"""
core.topology — site-chain layout and labelling for the layered network.

Site layout (l = 1 + k + ik + m + iq + q):
  index 0                    : vacuum
  index 1 .. k               : encoder neurons
  index k+1 .. k+ik          : intermediate encoder  (empty when ik=0)
  index k+ik+1 .. k+ik+m     : latent neurons
  index k+ik+m+1 .. k+ik+m+iq: intermediate decoder  (empty when iq=0)
  index k+ik+m+iq+1 .. l-1   : decoder neurons

When ik=0 and iq=0 the layout reduces to the original k / m / q structure.
"""

import numpy as np


def _site_labels(
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    inter_k:         int = 0,
    inter_q:         int = 0,
) -> list:
    """['vac', 'e1', ..., 'ik1', ..., 'l1', ..., 'iq1', ..., 'd1', ...]"""
    return (
        ['vac']
        + [f'e{i+1}'  for i in range(encoder_neurons)]
        + [f'ik{i+1}' for i in range(inter_k)]
        + [f'l{i+1}'  for i in range(latent)]
        + [f'iq{i+1}' for i in range(inter_q)]
        + [f'd{i+1}'  for i in range(decoder_neurons)]
    )


def print_H_net(
    H_net:           np.ndarray,
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    inter_k:         int = 0,
    inter_q:         int = 0,
    precision:       int = 3,
) -> None:
    """Print H_net as an aligned labelled table."""
    labels  = _site_labels(encoder_neurons, latent, decoder_neurons, inter_k, inter_q)
    is_real = np.max(np.abs(H_net.imag)) < 1e-10
    M       = H_net.real if is_real else H_net
    lw      = max(len(s) for s in labels)
    fw      = precision + 5
    print(' ' * (lw + 3) + ''.join(f'{s:>{fw}}' for s in labels))
    print(' ' * (lw + 2) + '+' + '-' * (fw * len(labels)))
    for i, lbl in enumerate(labels):
        row = f'{lbl:>{lw}} |'
        for j in range(len(labels)):
            v    = M[i, j]
            row += (f'{float(v):>{fw}.{precision}f}' if is_real
                    else f'{v.real:+.{precision}f}{v.imag:+.{precision}f}j'.rjust(fw))
        print(row)
