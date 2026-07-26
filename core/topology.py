"""
core.topology — site-chain layout and labelling for the layered network.

Site layout (l = 1 + k + ik + m + iq + q):
  index 0                    : vacuum
  index 1 .. k               : input sites
  index k+1 .. k+ik          : intermediate input sites  (empty when ik=0)
  index k+ik+1 .. k+ik+m     : latent sites
  index k+ik+m+1 .. k+ik+m+iq: intermediate output sites  (empty when iq=0)
  index k+ik+m+iq+1 .. l-1   : output sites

When ik=0 and iq=0 the layout reduces to the original k / m / q structure.
"""

import numpy as np


def _site_labels(
    input_sites:  int,
    latent:       int,
    output_sites: int,
    inter_input:  int = 0,
    inter_output: int = 0,
) -> list:
    """['vac', 'in1', ..., 'ii1', ..., 'lat1', ..., 'io1', ..., 'out1', ...]"""
    return (
        ['vac']
        + [f'in{i+1}'  for i in range(input_sites)]
        + [f'ii{i+1}'  for i in range(inter_input)]
        + [f'lat{i+1}' for i in range(latent)]
        + [f'io{i+1}'  for i in range(inter_output)]
        + [f'out{i+1}' for i in range(output_sites)]
    )


def print_H_net(
    H_net:        np.ndarray,
    input_sites:  int,
    latent:       int,
    output_sites: int,
    inter_input:  int = 0,
    inter_output: int = 0,
    precision:    int = 3,
) -> None:
    """Print H_net as an aligned labelled table."""
    labels  = _site_labels(input_sites, latent, output_sites, inter_input, inter_output)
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
