"""Recursive block error analysis of running estimates (numpy only).

Adapted from PyRETIS (Vervust et al., PyRETIS3 2024): running averages are
de-cumulated back into independent block values with

    k_r[j] = (j + 1) k[j] - j k[j - 1]

and the standard error over those blocks is evaluated for every block length.
The relative error is read off at the plateau, where the blocks have become
uncorrelated.

This module deliberately imports nothing but numpy, so it can be imported by
the ``inft`` command line tools without pulling in tistools.
"""

import numpy as np


def block_error(data, maxblock=None, blockskip=1):
    """
    Block error analysis via numpy reshape (no Python per-element loop).

    For each block length b, groups data[:n//b*b] into shape (-1, b),
    computes block means, then standard error of those means.
    Complexity: O(maxblock) Python iterations, each doing O(n/b) numpy work.
    The original used O(n) Python iterations × O(maxblock) numpy work.

    Returns
    -------
    blocklen, block_avg, block_err, block_err_avg, max_block_size, min_block_number
    """
    n = len(data)
    maxblock = min(maxblock or n // 2, n // 2)
    blocklen = np.arange(1, maxblock + 1, blockskip, dtype=np.intp)

    block_avg = np.empty(len(blocklen))
    block_err = np.empty(len(blocklen))

    for i, b in enumerate(blocklen):
        n_full = (n // b) * b
        bm = data[:n_full].reshape(-1, b).mean(axis=1)  # numpy — no Python loop
        nb_i = len(bm)
        block_avg[i] = bm.mean()
        block_err[i] = bm.std(ddof=1) / np.sqrt(nb_i) if nb_i > 1 else 0.0

    large_blocks = blocklen > maxblock // 2
    block_err_avg = (np.mean(block_err[large_blocks])
                     if np.any(large_blocks) else block_err[-1])
    return blocklen, block_avg, block_err, block_err_avg, maxblock, n // maxblock


def block_error_corr(data, maxblock=None, blockskip=1):
    """Block error analysis + correlation length estimates."""
    blen, bavg, berr, berr_avg, max_block_size, min_block_number = block_error(
        data, maxblock=maxblock, blockskip=blockskip
    )
    rel_err    = berr / abs(bavg[0])
    avg_rel_err = berr_avg / abs(bavg[0])
    ncor        = (berr / berr[0]) ** 2
    avg_ncor    = (berr_avg / berr[0]) ** 2
    return (blen, berr, berr_avg, rel_err, avg_rel_err,
            ncor, avg_ncor, max_block_size, min_block_number)


def rec_blocks_from_runav(runav, n):
    """
    Reconstruct block averages from a running-average time series (fully vectorized).

    b[0]   = runav[n-1]
    b[i>0] = (i+1)*runav[i*n-1] - i*runav[(i-1)*n-1]

    Parameters
    ----------
    runav : array-like   Running average time series.
    n : int              Block size (> 0).
    """
    assert n > 0
    runav_red = runav[n - 1::n]
    nb = len(runav_red)
    idx  = np.arange(nb, dtype=float)
    prev = np.empty(nb)
    prev[0]  = 0.0
    prev[1:] = runav_red[:-1]
    return (idx + 1) * runav_red - idx * prev   # no Python loop over blocks


def compute_absolute_error(runavfull, bestav, n):
    """Absolute error estimate for block size n from a running-average series."""
    assert n > 0
    blocks = rec_blocks_from_runav(runavfull, n)
    nb = len(blocks)
    assert nb > 1
    Aerr2 = np.sum((blocks - bestav) ** 2) / (nb * (nb - 1))
    return np.sqrt(Aerr2)


def compute_rel_errors_2d(runavfull, sizes, bestav=None):
    """
    Vectorized block error for 2D (or 1D) running-average data.

    Processes ALL interfaces simultaneously for each block size, avoiding the
    double loop (block_size × interfaces). For each block size n:
      - Extracts block averages for all interfaces at once: runavfull[n-1::n, :]
      - Reconstructs block values via vectorized diff (no inner Python loop)
      - Computes absolute error and normalises — all numpy

    Parameters
    ----------
    runavfull : array (T, n_intf) or (T,)
    sizes     : array of int   Block sizes to evaluate.
    bestav    : array (n_intf,) optional. Defaults to runavfull[-1].

    Returns
    -------
    rel_errors : array (len(sizes), n_intf) — or (len(sizes),) for 1D input.
    """
    flat = runavfull.ndim == 1
    if flat:
        runavfull = runavfull[:, None]
    if len(runavfull) == 0:
        raise ValueError("runavfull is empty: no running-estimate snapshots (check the number of paths and the trim)")
    if bestav is None:
        bestav = runavfull[-1]
    bestav      = np.asarray(bestav).ravel()       # (n_intf,)
    safe_bestav = np.where(bestav != 0, np.abs(bestav), 1.0)

    n_intf    = runavfull.shape[1]
    rel_errors = np.empty((len(sizes), n_intf))

    for i, n in enumerate(sizes):
        rr  = runavfull[n - 1::n, :]              # (T//n, n_intf)
        nb_i = rr.shape[0]
        if nb_i < 2:
            rel_errors[i, :] = 0.0
            continue
        idx  = np.arange(nb_i, dtype=float)[:, None]
        prev = np.empty_like(rr)
        prev[0]  = 0.0
        prev[1:] = rr[:-1]
        blocks   = (idx + 1) * rr - idx * prev     # (nb_i, n_intf)
        sq_diff  = np.sum((blocks - bestav[None, :]) ** 2, axis=0)
        Aerr     = np.sqrt(sq_diff / (nb_i * (nb_i - 1)))
        rel_errors[i, :] = Aerr / safe_bestav

    return rel_errors[:, 0] if flat else rel_errors


def plateau_error(rel_errors, sizes):
    """
    Relative error at the plateau and the statistical inefficiency.

    The plateau is taken as the mean over block lengths larger than half the
    maximum block length. Works on 1D (len(sizes),) or 2D (len(sizes), n)
    output of :func:`compute_rel_errors_2d`.

    Returns
    -------
    plateau : float or np.ndarray
        Mean relative error over the plateau.
    stat_ineff : float or np.ndarray
        (plateau / rel_error at block length 1)**2, 0 where undefined.
    """
    rel_errors = np.asarray(rel_errors, dtype=float)
    sizes = np.asarray(sizes)
    mask = sizes > sizes.max() // 2
    plateau = rel_errors[mask].mean(axis=0) if mask.any() else rel_errors[-1]
    first = rel_errors[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        stat_ineff = np.where(first != 0, (plateau / first) ** 2, 0.0)
    if np.ndim(stat_ineff) == 0:
        return float(plateau), float(stat_ineff)
    return plateau, stat_ineff
