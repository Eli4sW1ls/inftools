"""Running estimates of iSTAR quantities over a growing prefix of the paths.

Each snapshot rebuilds the weight matrices from the first ``n_rows`` paths
(vectorized, :class:`~inftools.istar.weights.PathTable`) and solves the MSM,
giving P_cross for every interface, the P and Q matrices and, with path
lengths, flux / MFPT / rate. Feed the result to
:func:`inftools.istar.block_errors.compute_rel_errors_2d` for block errors.
"""

from typing import Callable, Dict, Optional

import numpy as np

from .msm import RATE_LABELS, compute_plocs, compute_rates
from .weights import PathTable


def snapshot_rows(n_paths: int, interval: int, start: Optional[int] = None) -> np.ndarray:
    """Prefix sizes of the running estimates: start, start+interval, ... below n_paths."""
    start = max(10, interval) if start is None else int(start)
    return np.arange(start, n_paths, interval, dtype=np.intp)


def running_estimates(weight_results_or_table, rows, pathlengths: bool = False,
                      xi_running: Optional[np.ndarray] = None, time_fac: float = 1.0,
                      progress: Optional[Callable[[int], None]] = None) -> Dict[str, np.ndarray]:
    """
    iSTAR estimates for every prefix size in ``rows``.

    Parameters
    ----------
    weight_results_or_table : dict or PathTable
        Path data; needs path lengths (compute_path_taus) when pathlengths.
    rows : array of int
        Prefix sizes, e.g. from :func:`snapshot_rows`.
    pathlengths : bool
        Also compute flux / MFPT / rate (:func:`~inftools.istar.msm.compute_rates`).
    xi_running : np.ndarray, optional
        lm1 correction per prefix (``compute_xi_running``); xi of a snapshot
        is ``xi_running[n_rows - 1]``.
    time_fac : float
        Time per frame for the rates.
    progress : callable, optional
        Called with the snapshot index after every snapshot.

    Returns
    -------
    dict with 'cycles' (n,), 'pcross' (n, N), 'pmat' and 'qmat' (n, N, N),
    and 'rates' (n, len(RATE_LABELS), NaN without pathlengths).
    """
    table = (weight_results_or_table if isinstance(weight_results_or_table, PathTable)
             else PathTable(weight_results_or_table))
    if pathlengths and not table.has_taus:
        raise ValueError("pathlengths=True needs path lengths; run compute_path_taus first")
    rows = np.asarray(rows, dtype=np.intp)
    n, N = len(rows), table.n_int
    out = {
        "cycles": rows.copy(),
        "pcross": np.full((n, N), np.nan),
        "pmat": np.full((n, N, N), np.nan),
        "qmat": np.full((n, N, N), np.nan),
        "rates": np.full((n, len(RATE_LABELS)), np.nan),
    }
    for i, n_rows in enumerate(rows):
        plocs, (p, q, M) = compute_plocs(table, n_rows=int(n_rows), return_msm=True)
        out["pcross"][i] = plocs
        out["pmat"][i] = p
        out["qmat"][i] = q
        if pathlengths:
            xi = None if xi_running is None else xi_running[n_rows - 1]
            r = compute_rates(M, table.tau_matrices(int(n_rows)), plocs[-1], xi=xi, time_fac=time_fac)
            out["rates"][i] = [r[key] for key in RATE_LABELS]
        if progress is not None:
            progress(i)
    return out
