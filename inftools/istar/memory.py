"""Memory analysis of infretis iSTAR simulations, using the tistools implementation.

The memory analysis of tistools (``istar_analysis.memory_analysis``, the
memory index, ``istar_plots.plot_memory_analysis`` / ``plot_memory_landscape``)
works on weight matrices {ensemble: (N, N)}, which infretis data gives as
well (:func:`~inftools.istar.weights.compute_weight_matrices_weights`). The
only part that needs PyRETIS path ensembles is the REPPTIS/iSTAR local
crossing probability table inside ``plot_memory_analysis``; this module
supplies an infretis version of it so the tistools plots can be used as is.

Errors on q(i, k) come from block error files, either from tistools
(``block_error_analysis_qstaple_<interval>.txt``) or from
``inft error_analysis_staple`` (``qmat_block_errors_<interval>.txt``).
"""

import contextlib
import copy
import io
import warnings
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np

from ._tistools import tistools  # noqa: F401  (safe import before `from tistools ...`)
import tistools.istar_plots as _istar_plots
from tistools import (
    calculate_memory_effect_index,
    read_block_rel_errors,
)
from tistools import memory_analysis as _memory_analysis


def _printout(verbose):
    """tistools prints the full matrices; keep that unless verbose."""
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def memory_analysis(w_path: Dict[int, np.ndarray], tr: bool = False, verbose: bool = False):
    """
    Conditional crossing probabilities q(i, k) from infretis weight matrices.

    Wraps ``tistools.memory_analysis`` on a copy (with ``tr=True`` it
    symmetrises the matrices in place). Returns ``(q_k, q_tot)``:
    ``q_tot[0]`` the probabilities and ``q_tot[1]`` the sample weights.
    """
    with _printout(verbose):
        return _memory_analysis(copy.deepcopy(w_path), tr=tr)


def load_q_errors(errors_file, q_probs: np.ndarray) -> Optional[np.ndarray]:
    """
    Absolute errors on q(i, k) from a block error file (relative errors x |q|).

    Accepts the tistools ``block_error_analysis_qstaple_*.txt`` and the
    ``qmat_block_errors_*.txt`` of ``inft error_analysis_staple``. Returns
    None (with a warning) when the file is missing or does not match.
    """
    try:
        rel = read_block_rel_errors(str(errors_file), q_probs.shape)
    except Exception as e:  # missing file, wrong layout
        warnings.warn(f"could not read q errors from {errors_file}: {e}; ignoring them")
        return None
    if rel.shape != q_probs.shape:
        warnings.warn(f"q errors in {errors_file} have shape {rel.shape}, expected {q_probs.shape}; ignoring them")
        return None
    return rel * np.abs(q_probs)


def memory_index(q_tot, q_errors=None, min_samples: int = 5, max_error: float = 0.1) -> Dict:
    """Memory effect index per target interface (``tistools.calculate_memory_effect_index``)."""
    return calculate_memory_effect_index(q_tot[0], q_tot[1], q_errors=q_errors,
                                         min_samples=min_samples, max_error=max_error)


def ploc_istar_from_weights(w_path: Dict[int, np.ndarray], weight_results: Optional[Dict] = None):
    """
    Local L/R crossing probabilities per ensemble from the iSTAR weight matrices.

    Infretis port of the iSTAR half of ``tistools.ploc_repptis_from_staples``:
    for ensemble i >= 1 the LML/LMR and RML/RMR probabilities follow from
    ``w_path[i]`` (``*tot`` keys: summed over the ensembles that sample them).
    Ensemble 0 uses the ptype counts of the [0-] paths when ``weight_results``
    is given. Values are ``[probability, weight]``.
    """
    n_int = len(w_path)
    X = w_path
    ploc = {}
    if weight_results is not None and 'ptype' in weight_results['path_data']:
        D = weight_results['path_data']
        ptype = np.asarray(D['ptype']).astype(str)
        fac = np.asarray(D['path_f'])[:, 0].astype(float)
        w = {t: float(fac[ptype == t].sum()) for t in ("LML", "LMR", "RML", "RMR")}
        lm, rm = w["LML"] + w["LMR"], w["RML"] + w["RMR"]
        ploc[0] = {
            "LML": [w["LML"] / lm if lm > 0 else np.nan, lm],
            "LMR": [w["LMR"] / lm if lm > 0 else np.nan, lm],
            "RMR": [w["RMR"] / rm if rm > 0 else np.nan, rm],
            "RML": [w["RML"] / rm if rm > 0 else np.nan, rm],
        }
    for i in range(1, n_int):
        lml_sum = np.sum(X[i][:max(1, i - 1), i - 1])
        lm_total = np.sum(X[i][:max(1, i - 1), i - 1:])
        rmr_sum = np.sum(X[i][i:, i - 1])
        rm_total = np.sum(X[i][i:, :i])
        p_lml = lml_sum / lm_total if lm_total > 0 else np.nan
        p_rmr = rmr_sum / rm_total if rm_total > 0 else np.nan
        ploc[i] = {"LML": [p_lml, lm_total], "LMR": [1 - p_lml, lm_total],
                   "RMR": [p_rmr, rm_total], "RML": [1 - p_rmr, rm_total]}

        lml = np.zeros(2)
        for ens in range(1, i + 1):
            lml += [np.sum(X[ens][:max(1, i - 1), i - 1]), np.sum(X[ens][:max(1, i - 1), i - 1:])]
        rmr = np.zeros(2)
        for ens in range(i, n_int):
            rmr += [np.sum(X[ens][i:, i - 1]), np.sum(X[ens][i:, :i])]
        p_lml_tot = lml[0] / lml[1] if lml[1] > 0 else np.nan
        p_rmr_tot = rmr[0] / rmr[1] if rmr[1] > 0 else np.nan
        ploc[i].update({"LMLtot": [p_lml_tot, lml[1]], "LMRtot": [1 - p_lml_tot, lml[1]],
                        "RMRtot": [p_rmr_tot, rmr[1]], "RMLtot": [1 - p_rmr_tot, rmr[1]]})
    return ploc


@contextlib.contextmanager
def _infretis_plocs(w_path, weight_results):
    """Make ``istar_plots.plot_memory_analysis`` take its ploc table from infretis weights."""
    original = _istar_plots.ploc_repptis_from_staples

    def _from_weights(pes, interfaces, n_int=None, staple_weights=None):
        n = len(interfaces) if n_int is None else n_int
        # infretis has no per-ensemble REPPTIS path types: NaN placeholders
        repptis = {k: dict.fromkeys(("LML", "LMR", "RML", "RMR"), np.nan) for k in range(n)}
        istar = ploc_istar_from_weights(w_path, weight_results) if w_path is not None else {}
        return repptis, istar

    _istar_plots.ploc_repptis_from_staples = _from_weights
    try:
        yield
    finally:
        _istar_plots.ploc_repptis_from_staples = original


def plot_memory_analysis(q_tot, p, interfaces=None, q_errors=None, w_path=None, weight_results=None,
                         verbose: bool = False):
    """
    The tistools memory-analysis figures for infretis data.

    Calls ``tistools.istar_plots.plot_memory_analysis`` without path
    ensembles. ``q_errors`` may be an array of absolute errors or a block
    error file path; ``verbose`` shows the tistools printout. Returns the four
    figures (matrices, probabilities, free energy / momentum, q(i, k) heatmap).
    """
    # rc_context: the tistools plots switch on text.usetex for good otherwise
    with plt.rc_context(), _infretis_plocs(w_path, weight_results), warnings.catch_warnings(), _printout(verbose):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _istar_plots.plot_memory_analysis(None, q_tot, p, interfaces=interfaces, q_errors=q_errors)


def plot_memory_landscape(interfaces, q_tot, q_errors=None, verbose: bool = False, **kwargs):
    """``tistools.plot_memory_landscape`` (memory index over lambda), leaving the global rcParams alone."""
    with plt.rc_context(), _printout(verbose):
        return _istar_plots.plot_memory_landscape(interfaces, q_tot, q_errors=q_errors, **kwargs)


def plot_q_matrix(q_probs, q_weights=None, q_errors=None, verbose: bool = False, **kwargs):
    """``tistools.plot_q_matrix`` (q(i, k) heatmap), leaving the global rcParams alone."""
    with plt.rc_context(), _printout(verbose):
        return _istar_plots.plot_q_matrix(q_probs, q_weights=q_weights, q_errors=q_errors, **kwargs)


# ---------------------------------------------------------------------------
# Extended (turn-based) memory
# ---------------------------------------------------------------------------
def extended_memory_analysis(weight_results: Dict, memory_orders: Iterable[int] = (0, 1),
                             verbose: bool = False) -> Dict[int, Dict]:
    """
    Turn-based extended-memory MSMs (``tistools.istar_extended_memory``) for infretis data.

    Needs the order parameters in ``weight_results['path_data']``
    (:func:`~inftools.istar.reading.load_path_order_data`). For every memory
    order returns the state space, per-ensemble weight matrices, p, q, M,
    P_cross (``pcross``, ``p_to_B``), the MFPT in MSM steps (``mfpt_AB``,
    ``mfpt_vec``) and how many paths tistools skipped because its turn
    classification disagreed with the ptype (``n_paths_mismatched``).
    """
    import contextlib
    import io

    import tistools.istar_extended_memory as iem

    if 'orders' not in weight_results['path_data']:
        raise ValueError("order parameters not loaded; run load_path_order_data first")
    n_interfaces = len(weight_results['interfaces'])
    results = {}
    for order in memory_orders:
        # tistools prints one warning per path and ensemble whose turn
        # classification from the order parameters disagrees with the ptype;
        # keep them out of the way and report how many there were.
        buf = io.StringIO()
        with (contextlib.nullcontext() if verbose else contextlib.redirect_stdout(buf)):
            ss = iem.ExtendedStateSpace(n_interfaces, memory_order=order)
            w = iem.compute_weight_matrices_extended_from_weight_results(weight_results, ss, verbose=verbose)
            p, q = iem.get_transition_probs_extended(w, ss, verbose=verbose)
            M = iem.construct_M_extended(q, ss)
            pcross, p_to_B = iem.global_pcross_extended(M, ss, verbose=verbose)
            mfpt_AB, mfpt_vec = iem.mfpt_extended(M, ss, verbose=verbose)
        mismatches = [line for line in buf.getvalue().splitlines() if "does not match explicit start/end" in line]
        results[order] = {
            'state_space': ss, 'w_matrices_per_ensemble': w, 'p_matrix': p, 'q_matrix': q,
            'M_matrix': M, 'pcross': pcross, 'p_to_B': p_to_B, 'mfpt_AB': mfpt_AB, 'mfpt_vec': mfpt_vec,
            'n_classification_mismatches': len(mismatches),
            'n_paths_mismatched': len({line.split()[2] for line in mismatches}),
        }
    return results
