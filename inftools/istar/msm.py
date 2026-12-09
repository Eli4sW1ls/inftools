"""iSTAR Markov state model for infretis data: crossing probabilities and rates.

Thin layer over the MSM functions of tistools (``istar_analysis`` and
``istar_pathlengths``). The iSTAR MSM has ``2N - 1`` states for N interfaces
(:func:`tistools.istar_n_states`)::

    0            [0-]    in A
    1            [0->]   leaving A
    2 .. N-1     [i⊂]    turned at lambda_i, heading right
    N .. 2N-3    [i⊃]    turned at lambda_i, heading left
    2N-2         [B]     reached lambda_{N-1}
"""

import contextlib
import io
from typing import Dict, Optional

import numpy as np

from ._tistools import tistools  # noqa: F401  (safe import before `from tistools ...`)
from tistools import (
    construct_M_istar,
    construct_tau_matrix_staple,
    get_transition_probs_weights,
    global_pcross_msm_star,
    istar_n_interfaces,
    istar_n_states,
    mfpt_istar,
    mfpt_istar_balanced,
    mfpt_to_absorbing_staple,
    mfpt_to_absorbing_staple_balanced,
)

from .weights import PathTable


def build_msm(p: np.ndarray) -> np.ndarray:
    """iSTAR transition matrix M (2N-1 states) from the interface transition probabilities p (N x N)."""
    n_int = len(p)
    return construct_M_istar(p, istar_n_states(n_int), n_int)


def _maybe_quiet(verbose):
    """tistools prints the full p/q matrices and per-ensemble tables on every call."""
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def msm_from_weights(w_path: Dict[int, np.ndarray], verbose: bool = False):
    """(p, q, M) from a weight-matrix dict {ensemble: (N, N)}; verbose shows the tistools printout."""
    with _maybe_quiet(verbose):
        p, q = get_transition_probs_weights(w_path)
    return p, q, build_msm(p)


def global_pcross(M: np.ndarray) -> float:
    """
    Crossing probability P(lambda_{N-1} | lambda_0) of an iSTAR MSM, NaN if it cannot be solved.

    Same quantity as tistools' ``global_pcross_msm_star``, but solved without
    subtractions (:func:`inftools.istar.rpe.absorbing_solve`): the plain solve
    there returns round-off, or exactly 0, once P drops below ~1e-13.
    """
    from .rpe import absorbing_solve
    M = np.asarray(M, dtype=float)
    if len(M) < 3 or not np.all(np.isfinite(M)):
        return float("nan")
    T = np.arange(1, len(M) - 1)
    return float(absorbing_solve(M, T, M[T, -1])[0])


def compute_plocs(weight_results_or_table, n_rows: Optional[int] = None, n_int_max: Optional[int] = None,
                  return_msm: bool = False, verbose: bool = False):
    """
    Crossing probabilities P(lambda_i | lambda_0) for every interface i.

    For each i an MSM is built from the paths using only interfaces 0..i, as
    in ``ploc_memory`` of tistools, but with vectorized weight matrices
    (:class:`~inftools.istar.weights.PathTable`).

    Parameters
    ----------
    weight_results_or_table : dict or PathTable
    n_rows : int, optional
        Use only the first n_rows paths (running estimates).
    n_int_max : int, optional
        Stop at this number of interfaces.
    return_msm : bool
        Also return (p, q, M) of the full model (all interfaces).

    Returns
    -------
    plocs : np.ndarray, shape (N,)
    (p, q, M) : only when return_msm
    """
    table = (weight_results_or_table if isinstance(weight_results_or_table, PathTable)
             else PathTable(weight_results_or_table))
    N = table.n_int if n_int_max is None else int(n_int_max)
    plocs = np.ones(N)
    p = q = M = None
    for n_int in range(2, N + 1):
        p, q, M = msm_from_weights(table.weight_matrices(n_rows, n_int))
        plocs[n_int - 1] = global_pcross(M)
        if verbose:
            print(f"  n_int={n_int:2d}  lambda={table.interfaces[n_int - 1]:.4f}  ploc={plocs[n_int - 1]:.8g}")
    if return_msm:
        return plocs, (p, q, M)
    return plocs


def compute_plocs_efficient(weight_results, n_int_max=None, verbose=True):
    """Notebook name of :func:`compute_plocs` (returns a list)."""
    return list(compute_plocs(weight_results, n_int_max=n_int_max, verbose=verbose))


def calculate_binless_pcross(weight_results: Dict, max_points: Optional[int] = None, verbose: bool = False):
    """
    Binless crossing probability curve, one point per unique path maximum.

    For each unique lambda_max an extra interface is put at lambda_max, paths
    beyond it are cut back to it, and P_cross is read off the MSM of that
    reduced interface set. The weight matrices are built with
    :class:`~inftools.istar.weights.PathTable` (identical to
    :func:`compute_weight_matrices_weights`, much faster).

    Parameters
    ----------
    max_points : int, optional
        Evaluate at most this many lambda_max values, evenly spread over the
        sorted unique maxima (all of them when None).

    Returns
    -------
    x, y : np.ndarray
        lambda_max values and their P_cross estimates.
    """
    D = weight_results['path_data']
    maxops = D['maxop'].flatten()
    direction = np.asarray(D['direction'])
    start0 = np.asarray(D['start_intf']).astype(np.intp)
    end0 = np.asarray(D['end_intf']).astype(np.intp)
    intf_arr = np.array(weight_results['interfaces'])

    unique_vals = np.unique(maxops)
    unique_vals = unique_vals[unique_vals + 0.001 <= intf_arr[-1]]  # stop once all interfaces are below
    if max_points is not None and len(unique_vals) > max_points:
        unique_vals = unique_vals[np.unique(np.linspace(0, len(unique_vals) - 1, max_points).astype(int))]

    res_x, res_y = [], []
    for moi in unique_vals:
        interfaces = np.append(intf_arr[intf_arr < moi + 0.001], [moi])
        last = len(interfaces) - 1
        keep = ~((start0 > last) & (end0 > last))
        beyond = maxops > moi
        start = np.where(beyond & (direction == -1), last, start0)
        end = np.where(beyond & (direction == 1), last, end0)
        sub = {
            'path_data': {'pnr': D['pnr'][keep], 'start_intf': start[keep], 'end_intf': end[keep],
                          'path_f': D['path_f'][keep], 'path_w': D['path_w'][keep]},
            'interfaces': interfaces,
        }
        _, _, M = msm_from_weights(PathTable(sub).weight_matrices())
        pc = global_pcross(M)
        res_x.append(moi)
        res_y.append(pc)
        if verbose:
            print(f"Intermediate Pcross: {pc} at {moi}")

    return np.array(res_x), np.array(res_y)


RATE_LABELS = ["Flux", "Flux_nb", "MFPT_AB", "MFPT_nb_AB", "Rate", "Rate_nb"]


def compute_rates(M: np.ndarray, p_tau: Dict[str, np.ndarray], pcross: float,
                  xi: Optional[float] = None, time_fac: float = 1.0) -> Dict[str, float]:
    """
    Flux, MFPT(A -> B) and rate from the MSM and the path-length matrices.

    Balanced: tau1 and tau2 are pooled at every turn point, weighted by the MC
    weight behind each (``p_tau['weights']``); non-balanced (``_nb``): tau2
    only. See ``istar_pathlengths`` in tistools.

    * ``tau_0plus`` (excursion out of A) = h1[0][0] of the first/last solve;
    * ``flux = 1 / (tau[0-] + tau_0plus)``, ``rate = flux * pcross``;
    * ``MFPT_AB`` = h2[0][0] with only [B] absorbing and the dwell in A kept
      (``remove_initial_m=False``); ``1 / MFPT_AB`` equals ``rate``.

    Parameters
    ----------
    M : np.ndarray
        iSTAR transition matrix (2N-1 states).
    p_tau : dict
        (N+1, N) matrices 'tau', 'tau1', 'tau2', 'taum' and 'weights', e.g.
        from :meth:`PathTable.tau_matrices`.
    pcross : float
        Crossing probability of M.
    xi : float, optional
        lm1 correction: the [0-] time is divided by xi.
    time_fac : float
        Time per frame (timestep * subcycles * unit factor).

    Returns
    -------
    dict with the :data:`RATE_LABELS` keys plus 'tau_0plus', 'tau_0plus_nb', 'tau_0minus'
    (in frames), all NaN when the model cannot be solved.
    """
    keys = RATE_LABELS + ["tau_0plus", "tau_0plus_nb", "tau_0minus"]
    nan_out = dict.fromkeys(keys, float("nan"))
    if xi is not None and not (np.isfinite(xi) and xi > 0):
        return nan_out

    tau_0m = p_tau['tau'][0, 0]
    if xi is not None:
        tau_0m /= xi

    try:
        # the excursion out of A ends in A or B: a well-conditioned solve
        tau_0p = mfpt_istar_balanced(M, p_tau)[2][0][0]
        tau_0p_nb = mfpt_istar(M, p_tau)[2][0][0]
    except (np.linalg.LinAlgError, ValueError):
        return nan_out

    with np.errstate(divide="ignore", invalid="ignore"):
        flux = 1.0 / ((tau_0m + tau_0p) * time_fac)
        flux_nb = 1.0 / ((tau_0m + tau_0p_nb) * time_fac)
        # MFPT_AB = 1 / rate holds exactly in this model (checked against the direct solve with only B
        # absorbing, mfpt_to_absorbing_staple[_balanced], to all digits). The direct solve has a condition
        # number ~ 1 / P_cross and returns round-off once P_cross < ~1e-13, while pcross here comes from
        # the subtraction-free global_pcross.
        mfpt, mfpt_nb = 1.0 / (flux * pcross), 1.0 / (flux_nb * pcross)
    return {
        "Flux": flux, "Flux_nb": flux_nb,
        "MFPT_AB": mfpt, "MFPT_nb_AB": mfpt_nb,
        "Rate": flux * pcross, "Rate_nb": flux_nb * pcross,
        "tau_0plus": tau_0p, "tau_0plus_nb": tau_0p_nb, "tau_0minus": tau_0m,
    }


def msm_eigen_analysis(M: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Eigen-decomposition of an iSTAR transition matrix.

    Returns eigenvalues (sorted by magnitude), the implied timescales
    ``-1 / ln|lambda|`` of the non-trivial positive real eigenvalues (in MSM
    steps), and the stationary distribution.
    """
    vals, vecs = np.linalg.eig(M)
    order = np.argsort(np.abs(vals))[::-1]
    vals = vals[order]
    real = np.real(vals[1:])
    real = real[(real > 0) & (real < 1)]
    with np.errstate(divide="ignore"):
        timescales = -1.0 / np.log(real)
    vals_l, vecs_l = np.linalg.eig(M.T)
    pi = np.real(vecs_l[:, np.argmin(np.abs(vals_l - 1.0))])
    pi = pi / pi.sum() if pi.sum() != 0 else pi
    return {"eigenvalues": vals, "implied_timescales": timescales, "stationary": pi}
