#!/usr/bin/env python3
"""
error_analysis_staple: running estimate + recursive block error analysis for
iSTAR/StapleTIS simulations run with infretis.

Reads `infretis_data.txt` + `infretis.toml` (same front end as
`tistools/scripts/infretis_memory_analysis.py`), computes running estimates
of P_cross, the Q and P (MSM) matrices (and optionally flux/MFPT/rate) every
`interval` paths, and performs vectorized recursive block error analysis on them.
The analysis itself lives in `inftools.istar`; this is its command line front end.

Outputs (in --outdir, default <simdir>):
  - pcross_runav.txt, qmat_runav.txt, pmat_runav.txt, rate_runav.txt
  - {pcross,qmat,pmat,rate}_block_errors_<interval>.{txt,png}
    (qmat/pmat as component_i_j, readable as q errors by the tistools memory plots)
  - with --wham (staple RPE, inftools.istar.rpe; hops cached in rpe_hops.npz):
    wham_{pcross,rate}_runav.txt, wham_{pcross,rate}_block_errors_<interval>.{txt,png},
    wham_{pcurve,prob,committor}_runav.txt and _block_errors_<interval>.txt,
    wham_pcurve_<interval>.txt (lambda, P_A, errors), wham_profile_<interval>.txt
    (lambda, F, sigma_F, committor, sigma_committor) and wham_profiles_<interval>.png

Usage:
    inft error_analysis_staple <simulation_dir> [options]

Example:
    inft error_analysis_staple /path/to/infretis_sim --interval 100 --nskip 1000
    inft error_analysis_staple /path/to/infretis_sim --interval 100 --wham --h5 archive.h5
"""

import contextlib
import io
import sys
import time
import warnings
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import typer

# numpy-only; re-exported because scripts import them from here
from inftools.istar.block_errors import (  # noqa: F401
    block_error,
    compute_rel_errors_2d,
    plateau_error,
    rec_blocks_from_runav,
)


# =============================================================================
# PROGRESS / OUTPUT HELPERS
# =============================================================================
@contextlib.contextmanager
def quiet(enabled=True):
    """Silence the very chatty weight/tistools analysis routines."""
    if not enabled:
        yield None
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield buf


def _fmt_time(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        return "--"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def make_progress(cycles, stream=sys.stderr, min_dt=0.2, work=None, unit="steps", label="cycle"):
    """
    Progress reporter for the running-estimate loop (and the path-length pass).

    The cost of each step grows with the number of paths it covers (every
    snapshot re-scans the paths from the start), so the ETA is weighted by
    paths done / paths total rather than by step count -- a step-count ETA
    would be wildly optimistic early on. Redraws are throttled to one per
    `min_dt` seconds, since with small intervals there can be many thousands
    of steps. Pass `work` to weight the ETA by something other than `cycles`
    (e.g. uniform per-path cost), and `unit`/`label` to relabel the bar.
    """
    cycles = np.asarray(cycles)
    work = np.cumsum(np.asarray(cycles if work is None else work, dtype=float))
    total = len(cycles)
    state = {"t0": time.time(), "last": -np.inf}

    def progress(idx):
        now = time.time()
        final = idx + 1 == total
        if not final and now - state["last"] < min_dt:
            return
        state["last"] = now
        frac = min(work[idx] / work[-1], 1.0) if work[-1] > 0 else 1.0
        elapsed = now - state["t0"]
        eta = elapsed / frac - elapsed if frac > 1e-9 else float("inf")
        width = 30
        filled = int(width * frac)
        bar = "#" * filled + "." * (width - filled)
        stream.write(f"\r  [{bar}] {idx + 1:>4}/{total} {unit}  {label} {int(cycles[idx]):>9}  "
                     f"elapsed {_fmt_time(elapsed):>7}  eta {_fmt_time(eta):>7}  ")
        stream.flush()
        if final:
            stream.write("\n")
            stream.flush()

    return progress


def _finite_tail(arr):
    """First row from which every later row is finite, plus the usual transient trim."""
    arr = arr.reshape(len(arr), -1)
    bad = np.flatnonzero(~np.all(np.isfinite(arr), axis=1))
    start = bad[-1] + 1 if len(bad) else 0
    return start + min(5, (len(arr) - start) // 1000)


def _wham_block_errors(wres, cycles, interval, outdir, interfaces, pcross_msm, lambdas, edges,
                       time_unit, log, verbose, echo):
    """Block errors of the running RPE (WHAM) estimates; returns the files written."""
    from tistools import write_plot_block_error
    from inftools.istar.rpe import RPE_B_LABELS, RPE_RATE_LABELS

    print("Computing RPE (WHAM) block errors...", file=sys.stderr)
    written = []
    plateau = {}
    small = ("pcross", "rates", "pcross_B", "rates_B")
    for key in ("pcross", "rates", "pcurve", "prob", "committor",
                "pcross_B", "rates_B", "pcurve_B", "prob_eq", "committor_eq", "tr_ratio"):
        data = wres.get(key)
        if data is None or data.shape[1] == 0:
            continue
        cols = np.isfinite(data[-1])            # e.g. equilibrium bins above lambda_{N-2}: always NaN
        if not cols.any():
            continue
        runav = data[:, cols][_finite_tail(data[:, cols]):]
        sizes = np.arange(1, len(runav) // 5 + 1, dtype=np.intp)
        if len(sizes) == 0:
            log(f"!! RPE {key}: only {len(runav)} finite running estimates, no block errors")
            continue
        err = compute_rel_errors_2d(runav, sizes)
        val, rel = np.full(data.shape[1], np.nan), np.full(data.shape[1], np.nan)
        val[cols], rel[cols] = runav[-1], plateau_error(err, sizes)[0]
        plateau[key] = (val, rel)
        name = f"wham_{key.replace('rates', 'rate')}_block_errors_{interval}"
        if key in small:
            with quiet(not verbose):
                write_plot_block_error(str(outdir / name), runav, err, interval)
            written.append(f"{name}.txt / .png")
        else:
            np.savetxt(outdir / f"{name}.txt", np.c_[sizes * interval, err],
                       header="relative error per block length (in paths); one column per point")
            written.append(f"{name}.txt")

    interfaces = np.asarray(interfaces, dtype=float)
    unit = "engine time units" if time_unit == 1.0 else f"engine time units x {time_unit:g}"
    lines = ["", "    RPE (WHAM) Block Error Summary:", "    ---------------------------------------------------"]
    if "pcross" in plateau:
        P, rel = plateau["pcross"]
        has_B = "pcross_B" in plateau
        PB, relB = plateau["pcross_B"] if has_B else (None, None)
        lines.append(f"    {'lambda':>10} {'P_A WHAM':>13} {'+- (rel)':>10} {'P_A MSM':>13} {'diff/err':>9}"
                     + (f" {'P_B(.|l_N-2)':>13} {'+- (rel)':>10}" if has_B else ""))
        for k, (lam, p, r, pm) in enumerate(zip(interfaces, P, rel, pcross_msm)):
            z = (p - pm) / (p * r) if r > 0 else 0.0
            lines.append(f"    {lam:>10.5g} {p:>13.6e} {r * 100:>9.2f}% {pm:>13.6e} {z:>9.2f}"
                         + (f" {PB[k]:>13.6e} {relB[k] * 100:>9.2f}%" if has_B else ""))
        if has_B:
            lines.append("    (P_A: reach lambda before A after leaving A; P_B: reach lambda before B after leaving B and\n"
                         "     reaching lambda_N-2 -- no ensemble samples the exits from B that return earlier)")
    if "rates" in plateau:
        val, rel = plateau["rates"]
        lines.append(f"    (MFPT/Rate/Flux: time in {unit}, from the RPE cycle time)")
        lines += [f"    {lab:<14}: {v:>13.6e}  +- {v * r:.3e}  ({r * 100:.2f}%)"
                  for lab, v, r in zip(RPE_RATE_LABELS, val, rel)]
    if "rates_B" in plateau:
        val, rel = plateau["rates_B"]
        lines.append(f"    B side (time in {unit}; nothing samples the inside of B or the exits from B that return before\n"
                     f"    lambda_N-2, so no k_BA, K or B population; P_BA_cond = P(lambda_A | lambda_N-2, from B)):")
        lines += [f"    {lab:<14}: {v:>13.6e}  +- {v * r:.3e}  ({r * 100:.2f}%)"
                  for lab, v, r in zip(RPE_B_LABELS, val, rel)]
        tab, tba = val[1], val[2]
        s = np.hypot(tab * rel[1], tba * rel[2])
        lines.append(f"    Time reversal: TPT_AB - TPT_BA = {tab - tba:.4g} ({(tab - tba) / s:+.2f} sigma, "
                     f"errors taken as independent)")
    if "pcurve" in plateau:
        P, rel = plateau["pcurve"]
        cols, head = [lambdas, P, rel, P * rel], "lambda P_A rel_err abs_err"
        if "pcurve_B" in plateau:
            PB, relB = plateau["pcurve_B"]
            cols += [PB, relB, PB * relB]
            head += " P_B rel_err_B abs_err_B"
        np.savetxt(outdir / f"wham_pcurve_{interval}.txt", np.column_stack(cols),
                   header="continuous crossing probabilities from the RPE\n" + head)
        written.append(f"wham_pcurve_{interval}.txt")
    x = None if edges is None else 0.5 * (edges[1:] + edges[:-1])
    if "prob" in plateau or "committor" in plateau:
        nan = np.full(len(x), np.nan)
        prob, sF = plateau.get("prob", (nan, nan))
        q, rq = plateau.get("committor", (nan, nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            F = -np.log(prob / np.nanmax(prob))
        np.savetxt(outdir / f"wham_profile_{interval}.txt", np.c_[x, F, sF, q, q * rq],
                   header="A-conditional RPE profiles between lambda_A and lambda_B (F in kT, error of F = relative "
                          "error of the density)\nlambda F_A sigma_F committor_A sigma_committor")
        written.append(f"wham_profile_{interval}.txt")
        lines.append(f"    A-cond. free energy  : max sigma_F = {np.nanmax(sF):.3f} kT "
                     f"(mean {np.nanmean(sF):.3f} kT over {len(x)} bins)")
        lines.append(f"    A-cond. committor    : max sigma_q = {np.nanmax(q * rq):.4f} "
                     f"(mean {np.nanmean(q * rq):.4f})")
    if any(k in plateau for k in ("prob_eq", "committor_eq", "tr_ratio")):
        nan = np.full(len(x), np.nan)
        prob, sF = plateau.get("prob_eq", (nan, nan))
        q, rq = plateau.get("committor_eq", (nan, nan))
        ratio, rr = plateau.get("tr_ratio", (nan, nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            F = -np.log(prob / np.nanmax(prob))
            z = np.log(ratio) / rr
        np.savetxt(outdir / f"wham_equilibrium_{interval}.txt", np.c_[x, F, sF, q, q * rq, ratio, ratio * rr, z],
                   header="equilibrium profiles from the A- and B-conditional RPEs (rho_eq = rho_A + rho_B; F in kT)\n"
                          "and the time-reversal check rho_AB / rho_BA (transition-path densities, 1 for reversible "
                          "dynamics; z = ln ratio / its error)\n"
                          "lambda F_eq sigma_F committor_eq sigma_committor ratio_AB_BA sigma_ratio z")
        written.append(f"wham_equilibrium_{interval}.txt")
        lines.append(f"    Equilibrium F        : max sigma_F = {np.nanmax(sF):.3f} kT (mean {np.nanmean(sF):.3f} kT)")
        lines.append(f"    Equilibrium committor: max sigma_q = {np.nanmax(q * rq):.4f} (mean {np.nanmean(q * rq):.4f})")
        if np.any(np.isfinite(z)):
            k = int(np.nanargmax(np.abs(z)))
            lines.append(f"    Time reversal rho_AB/rho_BA: chi2/bin = {np.nanmean(z ** 2):.2f} (1 expected), "
                         f"max |z| = {abs(z[k]):.2f} at lambda = {x[k]:.4g}")
    _plot_wham_profiles(outdir / f"wham_profiles_{interval}.png", plateau, interfaces, lambdas, edges)
    written.append(f"wham_profiles_{interval}.png")
    text = "\n".join(lines) + "\n"
    log(text)
    if echo:
        print(text)
    return written


def _plot_wham_profiles(fname, plateau, interfaces, lambdas, edges):
    """P(lambda), F, committor and the time-reversal ratio with their block-error bands."""
    import matplotlib.pyplot as plt

    x = None if edges is None else 0.5 * (edges[1:] + edges[:-1])

    def band(ax, xx, y, dy, color, label):
        ax.plot(xx, y, color=color, label=label)
        ax.fill_between(xx, y - dy, y + dy, color=color, alpha=0.3, lw=0)

    def free_energy(key):
        val, rel = plateau[key]
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.log(val / np.nanmax(val)), rel

    panels = []
    if "pcurve" in plateau:
        panels.append("P")
    if "prob" in plateau or "prob_eq" in plateau:
        panels.append("F")
    if "committor" in plateau or "committor_eq" in plateau:
        panels.append("q")
    if "tr_ratio" in plateau:
        panels.append("tr")
    n = max(len(panels), 1)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), squeeze=False)
    for ax, kind in zip(axes[0], panels):
        if kind == "P":
            for key, pkey, c, lab in (("pcurve", "pcross", "C0", "from A"), ("pcurve_B", "pcross_B", "C1", "from B")):
                if key not in plateau:
                    continue
                val, rel = plateau[key]
                band(ax, lambdas, val, val * rel, c, lab)
                if pkey in plateau:
                    P, r = plateau[pkey]
                    ax.errorbar(interfaces, P, yerr=P * r, fmt="o", ms=3, color=c)
            ax.set_yscale("log")
            ax.set_ylabel(r"$P(\lambda)$")
        elif kind == "F":
            for key, c, lab in (("prob", "C0", "A-conditional"), ("prob_eq", "C1", "equilibrium")):
                if key in plateau:
                    y, dy = free_energy(key)
                    band(ax, x, y, dy, c, lab)
            ax.set_ylabel("F / kT")
        elif kind == "q":
            for key, c, lab in (("committor", "C0", "A-conditional"), ("committor_eq", "C1", "equilibrium")):
                if key in plateau:
                    val, rel = plateau[key]
                    band(ax, x, val, val * rel, c, lab)
            ax.set_ylabel("committor")
        else:
            val, rel = plateau["tr_ratio"]
            band(ax, x, val, val * rel, "C2", None)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_ylabel(r"$\rho_{AB} / \rho_{BA}$")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        for lam in interfaces:
            ax.axvline(lam, color="0.85", lw=0.6, zorder=0)
        ax.set_xlabel(r"$\lambda$")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def error_analysis_staple(
    simdir: Annotated[str, typer.Argument(help="Path to the infretis simulation directory (containing infretis_data.txt and infretis.toml)")],
    data_file: Annotated[Optional[str], typer.Option("--data-file", help="Path to infretis_data.txt (default: <simdir>/infretis_data.txt)")] = None,
    toml_file: Annotated[Optional[str], typer.Option("--toml-file", help="Path to infretis.toml (default: <simdir>/infretis.toml)")] = None,
    nskip: Annotated[int, typer.Option("--nskip", help="Number of initial path entries to skip (default: 0)")] = 0,
    interval: Annotated[int, typer.Option("-i", "--interval", help="Interval between running estimates in paths (default: 1). Cost grows as ~n_paths^2/interval.")] = 1,
    pathlengths: Annotated[bool, typer.Option("--pathlengths", help="Also compute running flux/MFPT/rate estimates (balanced tau1/tau2) from the path lengths in <load-dir>/<pnr>/order.txt")] = False,
    wham: Annotated[bool, typer.Option("--wham", help="Also compute running estimates and block errors of the staple RPE (WHAM over hop classes, inftools.istar.rpe): P_A at the interfaces, P_A(lambda), MFPT/rate/flux, conditional free energy and committor. Reads the order parameters like --pathlengths")] = False,
    wham_npts: Annotated[int, typer.Option("--wham-npts", help="Number of lambda points between lambda_A and lambda_B for the continuous P_A(lambda) of --wham (0: off)")] = 50,
    wham_b: Annotated[bool, typer.Option("--wham-b/--no-wham-b", help="With --wham, also the B-conditional RPE (trajectories that last left B, by mirroring the simulation): P_B(lambda), the B -> A transition path time, the equilibrium free energy and committor (rho_eq = rho_A + rho_B) and the time-reversal check rho_AB / rho_BA")] = True,
    wham_bins: Annotated[int, typer.Option("--wham-bins", help="Number of order-parameter bins between lambda_A and lambda_B for the free energy and committor profiles of --wham (0: off)")] = 50,
    load_dir: Annotated[Optional[str], typer.Option("--load-dir", help="Directory with one <pnr>/order.txt per path, used by --pathlengths and --wham (default: <simdir>/load)")] = None,
    h5: Annotated[Optional[str], typer.Option("--h5", help="h5 archive with the order.txt of every path (`inft store_txt -order`), read instead of --load-dir (default: <simdir>/archive.h5 if it exists and --load-dir is not given)")] = None,
    time_unit: Annotated[float, typer.Option("--time-unit", help="Factor converting engine time units (timestep from infretis.toml) to the reported unit, e.g. 1e-12 for ps -> s (default: 1, report in engine time units)")] = 1.0,
    recompute_taus: Annotated[bool, typer.Option("--recompute-taus", help="Ignore the per-path caches (<outdir>/path_taus.npz, <outdir>/rpe_hops.npz) and reread every order.txt")] = False,
    outdir: Annotated[Optional[str], typer.Option("--outdir", help="Directory to save running estimates, block errors and plots in (default: <simdir>)")] = None,
    output: Annotated[Optional[str], typer.Option("-o", "--output", help="Output file for the report (default: stdout)")] = None,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="Do not suppress the (very chatty) output of the weight/tistools routines")] = False,
    quiet_progress: Annotated[bool, typer.Option("-q", "--quiet", help="Do not show the progress bar")] = False,
):
    # The block-error writer saves figures; pick a non-interactive backend
    # The block-error writer saves figures; pick a non-interactive backend
    # before tistools pulls in pyplot, or this dies on a headless machine.
    import matplotlib
    matplotlib.use("Agg")

    try:
        from inftools.istar._tistools import import_tistools
        import_tistools()
        from tistools import write_plot_block_error, write_running_estimates
        from inftools.istar.msm import RATE_LABELS
        from inftools.istar.reading import (
            calculate_infretis_weights, compute_path_taus, compute_xi_running, read_engine_settings,
        )
        from inftools.istar.running import running_estimates, snapshot_rows
        from inftools.istar.weights import PathTable
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    simdir = Path(simdir).resolve()
    if not simdir.exists():
        print(f"Error: Directory {simdir} does not exist", file=sys.stderr)
        sys.exit(1)

    outdir = Path(outdir).resolve() if outdir else simdir
    outdir.mkdir(parents=True, exist_ok=True)

    data_file = data_file or str(simdir / "infretis_data.txt")
    toml_file = toml_file or str(simdir / "infretis.toml")
    for f in (data_file, toml_file):
        if not Path(f).exists():
            print(f"Error: File not found: {f}", file=sys.stderr)
            sys.exit(1)

    out = open(output, "w") if output else sys.stdout

    def log(msg=""):
        print(msg, file=out)

    log("=" * 80)
    log("RUNNING ESTIMATE + RECURSIVE BLOCK ERROR ANALYSIS (infretis STAPLE)")
    log("=" * 80)
    log(f"Simulation      : {simdir}")
    log(f"Data file       : {data_file}")
    log(f"TOML file       : {toml_file}")
    log(f"Output dir      : {outdir}")
    log(f"Interval        : {interval} paths")
    log(f"Skip from start : {nskip}")
    time_fac = 1.0
    if pathlengths or wham:
        # the load folder usually only holds the paths still in use, the archive all of them
        if h5 is None and load_dir is None and (simdir / "archive.h5").exists():
            h5 = str(simdir / "archive.h5")
        load_dir = Path(load_dir).resolve() if load_dir else simdir / "load"
        if h5 is not None:
            h5 = Path(h5).resolve()
            if not h5.exists():
                print(f"Error: File not found: {h5}", file=sys.stderr)
                sys.exit(1)
            try:
                import h5py  # noqa: F401
            except ImportError:
                print("Error: --h5 needs the h5py package", file=sys.stderr)
                sys.exit(1)
        elif not load_dir.is_dir():
            print(f"Error: Directory {load_dir} does not exist (needed for --pathlengths / --wham; or pass --h5)", file=sys.stderr)
            sys.exit(1)
        engine = read_engine_settings(toml_file)
        time_fac = engine["timestep"] * engine["subcycles"] * time_unit
        log(f"Order params    : {h5 if h5 is not None else load_dir}" + (" (h5 archive)" if h5 is not None else ""))
        log(f"Time per frame  : {engine['timestep']} x {engine['subcycles']} subcycles x {time_unit} = {time_fac:.6g}"
            + (f"  (!! no {', '.join(engine['missing'])} in [engine], using 1)" if engine["missing"] else ""))
    log()

    # -------------------------------------------------------------------------
    # 1. READING (infretis_data.txt + infretis.toml)
    # -------------------------------------------------------------------------
    print("Reading infretis data...", file=sys.stderr)
    t_load = time.time()
    with quiet(not verbose):
        weight_results = calculate_infretis_weights(data_file, toml_file, nskip=nskip)
    lm1 = weight_results.get("lm1", None)

    D = weight_results['path_data']
    N_int = len(weight_results['interfaces'])
    N_paths = len(D['pnr'])
    log(f"Interfaces      : {N_int}  {weight_results['interfaces']}")
    log(f"lm1             : {lm1}")
    log(f"Paths available : {N_paths} (after skip)")

    xi_full = None
    if pathlengths:
        if 'ptype' not in D:
            print("Error: --pathlengths needs ptype information in infretis_data.txt", file=sys.stderr)
            sys.exit(1)
        print(f"  loaded in {_fmt_time(time.time() - t_load)}", file=sys.stderr)
        print("Computing path lengths...", file=sys.stderr)
        t_tau = time.time()
        tau_factory = None if quiet_progress else (
            lambda pn: make_progress(pn, work=np.ones(len(pn)), unit="paths", label="pnr"))
        tau_info = compute_path_taus(weight_results, load_dir, lm1=lm1, h5_file=h5,
                                     cache_file=outdir / "path_taus.npz",
                                     recompute=recompute_taus, progress_factory=tau_factory)
        print(f"  path lengths done in {_fmt_time(time.time() - t_tau)} "
              f"({tau_info['n_cached']} cached, {tau_info['n_read']} read)", file=sys.stderr)
        log(f"Path lengths    : {tau_info['n_with_tau']}/{N_paths} paths "
            f"({tau_info['n_cached']} from cache, {tau_info['n_read']} read from {'h5' if h5 is not None else 'order.txt'})")
        if tau_info['n_missing'] or tau_info['n_error']:
            log(f"  !! {tau_info['n_missing']} paths without order parameters and {tau_info['n_error']} "
                f"failed tau computations; these keep their weight in P/Q but are left out of the tau averages")
        # lm1 correction of the [0-] times: running xi from the ptype counts
        xi_full = compute_xi_running(D) if lm1 is not None else None

    hops = None
    if wham:
        from inftools.istar.rpe import extract_hops
        if not pathlengths:
            print(f"  loaded in {_fmt_time(time.time() - t_load)}", file=sys.stderr)
        intf = np.asarray(weight_results['interfaces'], dtype=float)
        wham_edges = np.linspace(intf[0], intf[-1], wham_bins + 1) if wham_bins > 0 else None
        wham_lambdas = np.linspace(intf[0], intf[-1], wham_npts) if wham_npts > 0 else None
        print("Extracting hops for the RPE (WHAM)...", file=sys.stderr)
        t_hops = time.time()
        hop_factory = None if quiet_progress else (
            lambda pn: make_progress(pn, work=np.ones(len(pn)), unit="paths", label="pnr"))
        hops = extract_hops(weight_results, load_dir=load_dir, h5_file=h5, edges=wham_edges,
                            cache_file=outdir / "rpe_hops.npz", recompute=recompute_taus,
                            progress_factory=hop_factory)
        st = hops["stats"]
        print(f"  hops done in {_fmt_time(time.time() - t_hops)} "
              f"({st['cached']} cached, {st['read']} read)", file=sys.stderr)
        log(f"RPE hops        : {len(hops['a'])} hops from {st['cached'] + st['read']} paths "
            f"({st['cached']} from cache, {st['read']} read); {st['label10']} paths labelled 1 -> 0 "
            f"use their 0 -> 1 twin")
        if st['missing'] or st['nolabel']:
            log(f"  !! {st['missing']} paths without order parameters and {st['nolabel']} whose "
                f"label is not in the trajectory are left out of the RPE")
        if st['missing'] > 0.01 * N_paths:
            print(f"WARNING: {st['missing']} of {N_paths} paths have no order parameters in "
                  f"{h5 if h5 is not None else load_dir}; the RPE (WHAM) estimates are meaningless. "
                  f"Use the archive (--h5, `inft store_txt -order`).", file=sys.stderr)
        xi_wham = compute_xi_running(D) if lm1 is not None else None
        hops_B = None
        if wham_b:
            print("Extracting hops for the B side...", file=sys.stderr)
            t_hops = time.time()
            hops_B = extract_hops(weight_results, load_dir=load_dir, h5_file=h5, edges=wham_edges,
                                  cache_file=outdir / "rpe_hops_B.npz", recompute=recompute_taus,
                                  progress_factory=hop_factory, side="B")
            stB = hops_B["stats"]
            print(f"  B-side hops done in {_fmt_time(time.time() - t_hops)} "
                  f"({stB['cached']} cached, {stB['read']} read)", file=sys.stderr)
            log(f"RPE hops (B)    : {len(hops_B['a'])} hops (B-conditional, mirrored simulation)")

    nskip_arr = snapshot_rows(N_paths, interval)
    start_cyc = max(10, interval)
    n_snapshots = len(nskip_arr)
    if n_snapshots == 0:
        print(f"Error: only {N_paths} paths after skip; need more than {start_cyc} "
              f"for a single running estimate.", file=sys.stderr)
        sys.exit(1)

    log(f"Running estimates: {n_snapshots} steps, {start_cyc} -> {N_paths} (step {interval})")

    # compute_rel_errors_2d sweeps block lengths up to n_estimates // 5, so
    # fewer than 5 estimates leaves nothing to analyse and fewer than ~25
    # leaves too few block lengths to show a plateau.
    if n_snapshots < 5:
        log()
        log(f"!! {n_snapshots} running estimates is below the minimum of 5 blocks: only the")
        log(f"!! running estimates will be written, NO block-error output. Use")
        log(f"!! --interval {max(N_paths // 25, 1)} or smaller.")
        print(f"WARNING: only {n_snapshots} estimates; no block-error output will be produced. "
              f"Try --interval {max(N_paths // 25, 1)}.", file=sys.stderr)
    elif n_snapshots < 25:
        log(f"  (note: only {n_snapshots} estimates; block lengths sweep to {n_snapshots // 5}, "
            f"which may be too few to show a plateau)")
    log()
    if pathlengths or wham:
        print(f"  {n_snapshots} running-estimate steps to go", file=sys.stderr)
    else:
        print(f"  loaded in {_fmt_time(time.time() - t_load)}; "
              f"{n_snapshots} running-estimate steps to go", file=sys.stderr)

    # -------------------------------------------------------------------------
    # 2. RUNNING ESTIMATES
    # -------------------------------------------------------------------------
    progress = None if quiet_progress else make_progress(nskip_arr)
    t0 = time.time()
    with quiet(not verbose):
        res = running_estimates(PathTable(weight_results), nskip_arr, pathlengths=pathlengths,
                                xi_running=xi_full, time_fac=time_fac if pathlengths else 1.0,
                                progress=progress)
    log(f"Running estimates completed in {_fmt_time(time.time() - t0)}.")

    cycles = list(res["cycles"])
    ploc_MSM_stored = res["pcross"]
    q_mat_stored = res["qmat"]
    p_mat_stored = res["pmat"]
    rate_stored = res["rates"]

    runav_files = {
        "pcross_runav.txt": (ploc_MSM_stored, "Pcross"),
        "qmat_runav.txt": (q_mat_stored.reshape(n_snapshots, -1), "Qmat"),
        "pmat_runav.txt": (p_mat_stored.reshape(n_snapshots, -1), "Pmat"),
    }
    # write_running_estimates dumps every array to stdout as a debug print
    with quiet(not verbose):
        for fname, (data, label) in runav_files.items():
            write_running_estimates(outdir / fname, cycles, data, label)
        if pathlengths:
            rate_cols = [x for i, lab in enumerate(RATE_LABELS) for x in (rate_stored[:, i], lab)]
            write_running_estimates(outdir / "rate_runav.txt", cycles, *rate_cols)
    written = list(runav_files) + (["rate_runav.txt"] if pathlengths else [])

    if wham:
        from inftools.istar.rpe import RPE_RATE_LABELS, running_rpe
        print("Running RPE (WHAM) estimates...", file=sys.stderr)
        t_w = time.time()
        progress = None if quiet_progress else make_progress(nskip_arr)
        wres = running_rpe(weight_results, hops, nskip_arr, lambdas=wham_lambdas,
                           xi_running=xi_wham, time_fac=time_fac, progress=progress, hops_B=hops_B)
        log(f"RPE (WHAM) running estimates completed in {_fmt_time(time.time() - t_w)}.")
        with quiet(not verbose):
            write_running_estimates(outdir / "wham_pcross_runav.txt", cycles, wres["pcross"], "Pcross_WHAM")
            write_running_estimates(outdir / "wham_rate_runav.txt", cycles,
                                    *[x for i, lab in enumerate(RPE_RATE_LABELS)
                                      for x in (wres["rates"][:, i], lab)])
        written += ["wham_pcross_runav.txt", "wham_rate_runav.txt"]
        if hops_B is not None:
            from inftools.istar.rpe import RPE_B_LABELS
            with quiet(not verbose):
                write_running_estimates(outdir / "wham_pcross_B_runav.txt", cycles, wres["pcross_B"], "Pcross_B_WHAM")
                write_running_estimates(outdir / "wham_rate_B_runav.txt", cycles,
                                        *[x for i, lab in enumerate(RPE_B_LABELS)
                                          for x in (wres["rates_B"][:, i], lab)])
            written += ["wham_pcross_B_runav.txt", "wham_rate_B_runav.txt"]
        # wide sets: plain tables (the tistools writer is quadratic in the number of rows)
        centers = None if wham_edges is None else 0.5 * (wham_edges[1:] + wham_edges[:-1])
        wide = [("pcurve_B", wham_lambdas, "P_B(lambda)"),
                ("prob_eq", centers, "normalised equilibrium density"),
                ("committor_eq", centers, "equilibrium committor"),
                ("tr_ratio", centers, "time-reversal ratio rho_AB / rho_BA")] if hops_B is not None else []
        for key, grid, what in wide + [("pcurve", wham_lambdas, "P_A(lambda)"),
                                       ("prob", centers, "normalised RPE density (prob)"),
                                       ("committor", centers, "conditional committor")]:
            if grid is None:
                continue
            np.savetxt(outdir / f"wham_{key}_runav.txt", np.c_[cycles, wres[key]],
                       header=f"running estimate of the {what}; first column: paths, then one column per point\n"
                              f"points: " + " ".join(f"{g:.6g}" for g in grid))
            written.append(f"wham_{key}_runav.txt")

    # -------------------------------------------------------------------------
    # 3. VECTORIZED BLOCK ERROR ANALYSIS
    # -------------------------------------------------------------------------
    # Trim nans if any
    valid_rows = ~np.any(np.isnan(ploc_MSM_stored), axis=1)
    
    # We skip early transients (e.g., first 5) for stable error bounds
    trim_start = min(5, len(valid_rows) // 1000)
    
    runav_pcross = ploc_MSM_stored[valid_rows][trim_start:]
    runav_qmat   = q_mat_stored[valid_rows][trim_start:]
    runav_pmat   = p_mat_stored[valid_rows][trim_start:]
    # Rates are NaN until every piece they need has been sampled (e.g. no
    # [0-] path has ended yet for xi), so they get their own valid rows
    rate_rows    = valid_rows & np.all(np.isfinite(rate_stored), axis=1)
    runav_rate   = rate_stored[rate_rows][trim_start:]
    
    maxbll = len(runav_pcross) // 5
    sizes  = np.arange(1, maxbll + 1, dtype=np.intp)
    maxbll_rate = len(runav_rate) // 5
    sizes_rate  = np.arange(1, maxbll_rate + 1, dtype=np.intp)

    if maxbll >= 1:
        print("Computing block errors...", file=sys.stderr)
        t_block = time.time()
        log()
        log(f"Using {len(valid_rows) - trim_start} valid snapshots for error analysis (skipping first {trim_start} for stability)")

        # The P and Q matrices keep their (N, N) shape so the files label
        # elements component_i_j, which tistools.read_block_rel_errors maps
        # back onto the matrix (q errors for the memory plots).
        block_sets = [
            ("pcross", runav_pcross),
            ("qmat", runav_qmat),
            ("pmat", runav_pmat),
        ]
        do_rates = pathlengths and maxbll_rate >= 1
        if do_rates:
            block_sets.append(("rate", runav_rate))
            log(f"Using {len(runav_rate)} snapshots with finite rates for the rate error analysis")
        elif pathlengths:
            log(f"!! Only {len(runav_rate)} snapshots with finite rates: skipping rate block errors")

        errs = {}
        with quiet(not verbose):
            for name, runav in block_sets:
                flat = runav.reshape(len(runav), -1)
                err = compute_rel_errors_2d(flat, sizes_rate if name == "rate" else sizes)
                errs[name] = err
                write_plot_block_error(str(outdir / f"{name}_block_errors_{interval}"), runav,
                                       err.reshape((len(err),) + runav.shape[1:]), interval)
                written.append(f"{name}_block_errors_{interval}.txt / .png")
        print(f"  block errors done in {_fmt_time(time.time() - t_block)}", file=sys.stderr)

        # ---------------------------------------------------------------------
        # 4. SUMMARY OUTPUT
        # ---------------------------------------------------------------------
        # P_cross final interface analysis
        best_pcross = runav_pcross[-1, -1]
        half_av_err, Nstat_ineff = plateau_error(errs["pcross"][:, -1], sizes)

        # Q / P Matrix average errors across all non-zero elements
        avg_qmat_err = np.nanmean(errs["qmat"][-1, :])
        avg_pmat_err = np.nanmean(errs["pmat"][-1, :])

        summary = f"""
    Block Error Summary:
    ---------------------------------------------------
    Data points analyzed          : {len(runav_pcross)}
    Max block length              : {maxbll}
    
    Final P_cross                 : {best_pcross:.6g}
    P_cross Rel. Error (Plateau)  : {half_av_err:.4f} ({half_av_err*100:.2f}%)
    P_cross Stat. Inefficiency    : {Nstat_ineff:.1f}
    
    Q Matrix Average Rel Error    : {avg_qmat_err:.4f}
    P Matrix Average Rel Error    : {avg_pmat_err:.4f}
    
    """
        if do_rates:
            # Per quantity: final running estimate and plateau relative error
            rel_rate, _ = plateau_error(errs["rate"], sizes_rate)
            best_rate = runav_rate[-1]
            unit = "engine time units" if time_unit == 1.0 else f"engine time units x {time_unit:g}"
            rows = [f"    {lab:<12}: {val:>13.6e}  +- {val * rel:.3e}  ({rel * 100:.2f}%)"
                    for lab, val, rel in zip(RATE_LABELS, best_rate, rel_rate)]
            summary += (
                f"\n    Rates (time in {unit}; _nb = tau2 only, not balanced):\n"
                f"    ---------------------------------------------------\n"
                + "\n".join(rows)
                + f"\n    1/MFPT_AB    : {1 / best_rate[2]:>13.6e}  (should match Rate)"
                + (f"\n    xi (lm1)     : {xi_full[nskip_arr[-1] - 1]:.6g}" if xi_full is not None else "")
                + "\n"
            )
        log(summary)
        # The report went to a file: still show the summary on the terminal.
        if output:
            print(summary)
    else:
        log()
        log(f"!! Only {len(runav_pcross)} valid running estimates: skipping block error analysis.")

    if wham:
        written += _wham_block_errors(wres, cycles, interval, outdir, weight_results['interfaces'],
                                      ploc_MSM_stored[-1], wham_lambdas, wham_edges, time_unit,
                                      log, verbose, bool(output))

    log(f"Written to {outdir}:")
    for fname in written:
        log(f"  {fname}")
    log()
    log("Read the relative error against block length and take the plateau: short")
    log("blocks are still correlated and underestimate the error, while very long")
    log("blocks leave too few of them for the standard error to be meaningful.")
    log("=" * 80)

    if output:
        out.close()
        print(f"Report written to {output}", file=sys.stderr)
