"""Figures for the infretis iSTAR workflow.

Every function draws one figure and returns it (it never calls
``plt.show()``), so the notebook decides what to show or save. Memory-effect
figures come from tistools, see :mod:`inftools.istar.memory`.
"""

import functools
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .block_errors import plateau_error, rec_blocks_from_runav


def _plain_text(func):
    """
    Draw with matplotlib's own text rendering.

    Several tistools plots switch on ``text.usetex`` globally; a figure made
    while it is on fails on unicode, '%' or '_' in labels. Text objects fix
    usetex when they are created, so building the figure in this context is
    enough.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context({"text.usetex": False}):
            return func(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
def load_reference_pcross(path, usecols=(0, 1), rse_col: Optional[int] = None) -> Dict[str, np.ndarray]:
    """
    Reference crossing-probability curve (e.g. RETIS/WHAM ``Pcross.txt``).

    Returns {'x', 'y', 'rse'} with 'rse' the relative standard error per
    point when ``rse_col`` is given, else None.
    """
    data = np.loadtxt(path, usecols=usecols)
    rse = np.loadtxt(path, usecols=rse_col) if rse_col is not None else None
    return {"x": data[:, 0], "y": data[:, 1], "rse": rse}


def reference_at(ref: Dict[str, np.ndarray], interfaces, tol: float = 1e-4):
    """Reference values at the points closest to each interface, and the interfaces without a match within tol."""
    idx = np.array([np.argmin(np.abs(ref["x"] - lam)) for lam in interfaces])
    far = [lam for lam, i in zip(interfaces, idx) if abs(ref["x"][i] - lam) >= tol]
    return ref["y"][idx], far


def plot_reference(ax, ref: Optional[Dict[str, np.ndarray]], color, label="Reference (RETIS)",
                   band_label=r"RETIS $\pm$ 1 SE", **kw):
    """Reference curve and, when relative errors are known, a +-1 SE band."""
    if ref is None:
        return
    ax.plot(ref["x"], ref["y"], color=color, label=label, **kw)
    if ref.get("rse") is not None:
        err = ref["y"] * ref["rse"]
        lo = np.clip(ref["y"] - err, np.min(ref["y"][ref["y"] > 0]) * 1e-3, None)  # stay positive on log axes
        ax.fill_between(ref["x"], lo, ref["y"] + err, color=color, alpha=0.25, lw=0, label=band_label)


# ---------------------------------------------------------------------------
# Crossing probabilities
# ---------------------------------------------------------------------------
@_plain_text
def plot_pcross(interfaces, plocs, ref=None, repptis=None, ax=None):
    """P(lambda_i | lambda_0) at the interfaces, with optional reference curve and REPPTIS values."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    interfaces = np.asarray(interfaces)[:len(plocs)]
    ax.semilogy(interfaces, plocs, "bo-", lw=2, ms=8, label="iSTAR $P_{cross}$")
    if ref is not None:
        plot_reference(ax, ref, "g", ls="--", lw=2, alpha=0.5)
        matched, _ = reference_at(ref, interfaces)
        ax.semilogy(interfaces, matched, "ro", ms=8, label="Reference at interfaces")
    if repptis is not None:
        ax.semilogy(interfaces, np.asarray(repptis)[:len(interfaces)], "mo-", lw=2, ms=8, label="REPPTIS")
    ax.set_xlabel(r"Interface position $\lambda$")
    ax.set_ylabel("Crossing probability")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.figure.tight_layout()
    return ax.figure


@_plain_text
def plot_flux_ratios(interfaces, plocs, ref=None, repptis=None, ax=None, label="iSTAR"):
    """Local crossing probabilities P(lambda_{i+1}) / P(lambda_i)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    interfaces = np.asarray(interfaces)[:len(plocs)]
    plocs = np.asarray(plocs)
    ax.plot(interfaces[:-1], plocs[1:] / plocs[:-1], "bo-", label=label)
    if ref is not None:
        matched, _ = reference_at(ref, interfaces)
        ax.plot(interfaces[:-1], matched[1:] / matched[:-1], "go--", lw=2, ms=8, label="Reference")
    if repptis is not None:
        r = np.asarray(repptis)[:len(interfaces)]
        ax.plot(interfaces[:-1], r[1:] / r[:-1], "mo-", label="REPPTIS")
    ax.set_xlabel(r"Interface position $\lambda_i$")
    ax.set_ylabel(r"$P(\lambda_{i+1}) / P(\lambda_i)$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.figure.tight_layout()
    return ax.figure


@_plain_text
def plot_binless_comparison(x_binless, y_binless, interfaces, curves: Optional[Dict[str, Sequence]] = None,
                            ref=None):
    """Binless P_cross(lambda) together with interface-based curves {label: plocs} and a reference."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.semilogy(x_binless, y_binless, color="#1f77b4", lw=2.6, label=r"Binless $P_{\mathrm{cross}}(\lambda)$")
    styles = ["o-", "s--", "D-.", "^:"]
    colors = ["#d62728", "#9467bd", "#2ca02c", "#8c564b"]
    interfaces = np.asarray(interfaces)
    for (label, plocs), st, c in zip((curves or {}).items(), styles, colors):
        n = min(len(interfaces), len(plocs))
        ax.semilogy(interfaces[:n], np.asarray(plocs)[:n], st, ms=6, lw=1.8, color=c, label=label)
    plot_reference(ax, ref, "#ff7f0e", lw=2.2, alpha=0.9)
    for lam in interfaces:
        ax.axvline(lam, color="gray", ls=":", lw=0.6, alpha=0.18)
    ax.set_xlabel(r"Order parameter $\lambda$")
    ax.set_ylabel(r"Crossing probability $P_{\mathrm{cross}}$")
    ax.grid(True, which="both", ls="--", lw=0.6, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


@_plain_text
def plot_overview(M, interfaces, plocs, w_2d, ref=None):
    """2x2 overview: MSM matrix, P_cross, local crossing probabilities, 2D weight matrix."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    interfaces = np.asarray(interfaces)
    plocs = np.asarray(plocs)

    ax = axes[0, 0]
    im = ax.imshow(M, cmap="Blues", aspect="auto")
    ax.set_title(f"iSTAR transition matrix M ({len(M)} states)")
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    fig.colorbar(im, ax=ax)

    ax = axes[0, 1]
    ax.semilogy(interfaces[:len(plocs)], plocs, "bo-", lw=2, ms=8, label=r"iSTAR $P_{cross}$")
    plot_reference(ax, ref, "g", ls="--", lw=2, alpha=0.7)
    ax.axhline(plocs[-1], color="red", ls="--", lw=2, label=f"Global $P_{{cross}}$ = {plocs[-1]:.2e}")
    ax.set_xlabel(r"Interface position $\lambda$")
    ax.set_ylabel(r"$P_{cross}$")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ratios = plocs[1:] / plocs[:-1]
    labels = [rf"$\lambda_{i}\to\lambda_{{{i + 1}}}$" for i in range(len(ratios))]
    bars = ax.bar(labels, ratios, color="skyblue", edgecolor="navy", alpha=0.7)
    for bar, r in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{r:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_title("Local crossing probabilities")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1, 1]
    im = ax.imshow(w_2d, cmap="viridis", aspect="auto")
    n = len(interfaces)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([rf"$\lambda_{{{i}}}$" for i in range(n)])
    ax.set_yticklabels([rf"$\lambda_{{{i}}}$" for i in range(n)])
    ax.set_xlabel("End interface")
    ax.set_ylabel("Start interface")
    ax.set_title("2D transition weight matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


@_plain_text
def plot_state_mfpt(h2, n_interfaces: int):
    """MFPT to [0-] or [B] from every transient MSM state (h2 of ``mfpt_istar_balanced``)."""
    from tistools import generate_state_labels

    labels = generate_state_labels(n_interfaces)[1:-1]
    h2 = np.asarray(h2).ravel()
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(h2)), 4))
    ax.bar(range(len(h2)), h2, color="steelblue", edgecolor="navy")
    ax.set_xticks(range(len(h2)))
    ax.set_xticklabels(labels[:len(h2)], rotation=45, ha="right")
    ax.set_ylabel("MFPT to A or B [frames]")
    ax.set_title("Mean first passage time per MSM state")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Running estimates and block errors
# ---------------------------------------------------------------------------
@_plain_text
def plot_running_pcross(cycles, pcross, interfaces):
    """Running estimates of P(lambda_i | lambda_0) for every interface."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j in range(pcross.shape[1]):
        ax.plot(cycles, pcross[:, j], "-", lw=1.2, label=f"intf {j} ($\\lambda$={interfaces[j]:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("Paths")
    ax.set_ylabel(r"Running estimate $P(\lambda_i|\lambda_0)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    return fig


@_plain_text
def plot_block_error_summary(cycles, runav, sizes, rel_errors, label=r"$P_{\mathrm{cross}}$"):
    """
    Six-panel convergence summary of one running estimate.

    Running average, relative block error with its plateau, scaled block
    error, rolling std, deviation from the final value and the distribution
    of block values. ``runav`` is the 1D running estimate (e.g. P_cross at the
    last interface) and ``rel_errors`` its :func:`compute_rel_errors_2d`.
    """
    from scipy.stats import norm

    runav = np.asarray(runav, dtype=float)
    sizes = np.asarray(sizes)
    best = float(runav[-1])
    plateau, stat_ineff = plateau_error(rel_errors, sizes)
    maxbll = int(sizes.max())

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax = axes[0, 0]
    ax.plot(cycles, runav, "-", lw=1.6, color="C0")
    ax.set_yscale("log")
    ax.set_xlabel("Paths")
    ax.set_ylabel(f"{label} (running average)")
    ax.set_title(f"Running average, final = {best:.5g}")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(sizes, rel_errors, "b-", lw=0.9)
    ax.axhline(plateau, color="r", ls="--", label=f"Plateau = {plateau:.4f}")
    ax.axvline(maxbll // 2, color="gray", ls=":", alpha=0.6, label="Plateau start")
    ax.set_xlabel("Block length")
    ax.set_ylabel("Relative error")
    ax.set_title(f"Block error analysis, {label}")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(sizes, rel_errors * np.sqrt(sizes), color="C2", lw=0.9)
    ax.axvline(maxbll // 2, color="gray", ls=":", alpha=0.6)
    ax.set_xlabel("Block length")
    ax.set_ylabel(r"Relative error $\times \sqrt{b}$")
    ax.set_title(f"Scaled block error (stat. ineff. = {stat_ineff:.1f})")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    win = max(5, len(runav) // 50)
    roll_std = np.array([runav[max(0, i - win):i + 1].std() for i in range(len(runav))])
    ax.plot(cycles, roll_std, color="C3", lw=1.0, label=f"window {win}")
    ax.set_xlabel("Paths")
    ax.set_ylabel(f"Rolling std of {label}")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(cycles, (runav - best) / (abs(best) or 1.0) * 100, color="C4", lw=1.0)
    ax.axhline(0, color="k", lw=0.8)
    for s in (+1, -1):
        ax.axhline(s * plateau * 100, color="r", ls="--", lw=0.8, label=f"$\\pm${plateau * 100:.2f}%" if s > 0 else None)
    ax.set_xlabel("Paths")
    ax.set_ylabel("Deviation from final value [%]")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    n_block = max(1, maxbll // 2)
    blocks = rec_blocks_from_runav(runav, n_block)
    ax.hist(blocks, bins=max(8, len(blocks) // 3), color="C5", edgecolor="black", alpha=0.75, density=True)
    mu, sig = blocks.mean(), blocks.std()
    if sig > 0:
        xg = np.linspace(mu - 4 * sig, mu + 4 * sig, 200)
        ax.plot(xg, norm.pdf(xg, mu, sig), "r-", lw=1.8, label=f"N({mu:.4g}, {sig:.2g})")
        ax.legend(fontsize="small")
    ax.set_xlabel(f"Block {label}")
    ax.set_ylabel("Density")
    ax.set_title(f"Block values (block length {n_block})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


@_plain_text
def plot_rel_errors_grid(sizes, rel_errors_2d, titles, ncols: int = 4):
    """Relative block error against block length, one panel per column of rel_errors_2d, with its plateau."""
    rel_errors_2d = np.atleast_2d(np.asarray(rel_errors_2d).T).T
    n = rel_errors_2d.shape[1]
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, min(n, ncols), figsize=(4 * min(n, ncols), 3 * nrows), squeeze=False)
    plateaus, _ = plateau_error(rel_errors_2d, sizes)
    for j in range(nrows * min(n, ncols)):
        ax = axes.flat[j]
        if j >= n:
            ax.axis("off")
            continue
        ax.plot(sizes, rel_errors_2d[:, j], "b-", lw=0.8)
        ax.axhline(plateaus[j], color="r", ls="--", label=f"{plateaus[j]:.4f}")
        ax.set_title(titles[j], fontsize=10)
        ax.set_xlabel("Block length")
        ax.legend(fontsize="small")
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Relative error")
    fig.tight_layout()
    return fig


@_plain_text
def plot_running_rates(cycles, rates, labels):
    """Running estimates of flux, MFPT and rate (balanced and tau2-only)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    pairs = (("Flux", "Flux_nb"), ("MFPT_AB", "MFPT_nb_AB"), ("Rate", "Rate_nb"))
    for ax, keys in zip(axes, pairs):
        for key, st in zip(keys, ("-", "--")):
            ax.plot(cycles, rates[:, labels.index(key)], st, label=key)
        ax.set_xlabel("Paths")
        ax.set_title(keys[0])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# MSM structure
# ---------------------------------------------------------------------------
@_plain_text
def plot_eigen_spectrum(eigen: Dict[str, np.ndarray]):
    """Eigenvalues in the complex plane and implied timescales (output of ``msm_eigen_analysis``)."""
    vals = eigen["eigenvalues"]
    ts = eigen["implied_timescales"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.scatter(np.real(vals), np.imag(vals), c="steelblue", s=60, edgecolors="navy", zorder=3)
    ax1.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", ls="--", lw=1))
    ax1.set_xlabel(r"Re($\lambda$)")
    ax1.set_ylabel(r"Im($\lambda$)")
    ax1.set_title("Eigenvalue spectrum")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.3, 1.3)
    ax1.set_ylim(-1.3, 1.3)
    ax1.grid(True, alpha=0.3)
    n_show = min(10, len(ts))
    if n_show:
        ax2.bar(range(1, n_show + 1), ts[:n_show], color="coral", edgecolor="darkred", alpha=0.7)
        ax2.set_xticks(range(1, n_show + 1))
    ax2.set_xlabel("Mode")
    ax2.set_ylabel("Implied timescale [MSM steps]")
    ax2.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


@_plain_text
def plot_pcca_memberships(memberships):
    """Stacked PCCA+ membership probabilities per MSM state."""
    memberships = np.asarray(memberships)
    n_states, n_sets = memberships.shape
    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(n_states)
    colors = plt.cm.Set2(np.linspace(0, 1, n_sets))
    for j in range(n_sets):
        ax.bar(np.arange(n_states), memberships[:, j], bottom=bottom, color=colors[j],
               label=f"Metastable set {j}", alpha=0.8)
        bottom += memberships[:, j]
    ax.set_xlabel("iSTAR state")
    ax.set_ylabel("Membership probability")
    ax.set_xticks(np.arange(n_states))
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


@_plain_text
def plot_istar_network(P, figname="istar_network.png", source=None, target=None):
    """
    Network visualization of the iSTAR transition matrix.

    Generates three plots:
    1. Markov model with states sized by stationary distribution
    2. Gross flux with forward committor coloring
    3. Net flux between states

    Parameters
    ----------
    P : numpy.ndarray
        Transition matrix (must be row-stochastic).
    figname : str
        Base filename for saving figures.
    source : list, optional
        Source state indices (default: [0]).
    target : list, optional
        Target state indices (default: [len(P)-1]).
    """
    import matplotlib as mpl
    import networkx as nx
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    try:
        from deeptime.markov.msm import MarkovStateModel
        from deeptime.plots import plot_markov_model, Network, plot_flux
    except ImportError:
        print("⚠ deeptime not installed. Install with: pip install deeptime")
        print("  Skipping network visualization.")
        return

    if source is None:
        source = [0]
    if target is None:
        target = [len(P) - 1]

    f1, ax1 = plt.subplots(figsize=(14, 10))
    ax1.set_aspect('equal')
    f2, ax2 = plt.subplots(figsize=(14, 10))
    ax2.set_aspect('equal')
    f3, ax3 = plt.subplots(figsize=(14, 10))
    ax3.set_aspect('equal')

    # Plot 1: Markov model
    ax1.set_title('iSTAR Markov Model')
    try:
        plot_markov_model(P, ax=ax1)
    except Exception as e:
        ax1.text(0.5, 0.5, f"Could not plot: {e}", transform=ax1.transAxes,
                 ha='center', va='center')

    # Plot 2: Gross flux with committor
    ax2.set_title('Gross Flux (colored by forward committor)')
    try:
        flux_obj = MarkovStateModel(P).reactive_flux(
            source_states=source, target_states=target
        )
        positions = nx.multipartite_layout(nx.from_numpy_array(flux_obj.gross_flux))
        cmap = mpl.colormaps['coolwarm']
        network = Network(flux_obj.gross_flux, positions, edge_curvature=2.,
                          state_colors=flux_obj.forward_committor, cmap=cmap)
        network.plot(ax=ax2)
        norm = mpl.colors.Normalize(
            vmin=np.min(flux_obj.forward_committor),
            vmax=np.max(flux_obj.forward_committor)
        )
        divider = make_axes_locatable(ax2)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        f2.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
    except Exception as e:
        ax2.text(0.5, 0.5, f"Could not plot: {e}", transform=ax2.transAxes,
                 ha='center', va='center')

    # Plot 3: Net flux
    ax3.set_title('Net Flux')
    ax3.get_yaxis().set_visible(False)
    try:
        plot_flux(flux_obj, attribute_to_plot='net_flux', ax=ax3)
    except Exception as e:
        ax3.text(0.5, 0.5, f"Could not plot: {e}", transform=ax3.transAxes,
                 ha='center', va='center')

    return f1, f2, f3
