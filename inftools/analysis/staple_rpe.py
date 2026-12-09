"""Command line front end of :mod:`inftools.istar.rpe` (reweighted path ensemble for StapleTIS)."""

from typing import Annotated, Optional

import typer


def staple_rpe(
    toml: Annotated[str, typer.Option("-toml", help="The infretis.toml file")] = "infretis.toml",
    data: Annotated[str, typer.Option("-data", help="The infretis_data.txt file")] = "infretis_data.txt",
    h5: Annotated[Optional[str], typer.Option("-h5", help="inft store_txt archive with the order parameters")] = None,
    load: Annotated[str, typer.Option("-load", help="load folder with <pnr>/order.txt (when no -h5)")] = "load",
    nskip: Annotated[int, typer.Option("-nskip", help="Skip the first nskip lines of infretis_data.txt")] = 0,
    side: Annotated[str, typer.Option("-side", help="A: trajectories that last left A (A -> B); B: that last left B "
                                      "(B -> A, conditional on reaching lambda_N-2, since no ensemble holds the exits "
                                      "from B that return earlier); both: A and B, plus the equilibrium density, free "
                                      "energy and committor (frames with lambda <= lambda_N-2)")] = "A",
    out: Annotated[str, typer.Option("-out", help="Output: RPE weight of every hop (-side both: _A / _B appended)")] = "rpe_weights.txt",
    outP: Annotated[str, typer.Option("-outP", help="Output: continuous crossing probability")] = "rpe_pcross.txt",
    nP: Annotated[int, typer.Option("-nP", help="Number of lambda values for -outP")] = 400,
    outH: Annotated[str, typer.Option("-outH", help="Output: density, free energy and committor")] = "rpe_histogram.txt",
    col: Annotated[int, typer.Option("-col", help="order.txt column to histogram (1 = order parameter)")] = 1,
    col2: Annotated[Optional[int], typer.Option("-col2", help="Second column for a 2D histogram")] = None,
    bins: Annotated[int, typer.Option("-bins", help="Number of bins (per dimension)")] = 100,
    plot: Annotated[Optional[str], typer.Option("-plot", help="Save an overview figure (1D histograms)")] = None,
    plotfpt: Annotated[Optional[str], typer.Option("-plotfpt", help="Save a figure of the first-passage-time distribution "
                                                   "(A -> B; side B: from leaving B, without the time in B) and of the hop durations")] = None,
    nfpt: Annotated[int, typer.Option("-nfpt", help="Number of first passages sampled for -plotfpt")] = 100000,
    overw: Annotated[bool, typer.Option("-O", help="Force overwriting of files")] = False,
):
    """Reweighted path ensemble (RPE) of a StapleTIS simulation.

    Gives every staple path (every hop between two turns) the weight with
    which its phase points represent the trajectories that last visited A
    (-side A) or B (-side B), the StapleTIS counterpart of the RETIS path
    weights (`inft get_path_weights`). From these it writes the continuous
    crossing probability, and the conditional density, free energy
    (-ln rho, kT) and committor along any order.txt column(s). With -side
    both it also writes the equilibrium density rho_A + rho_B, free energy
    and committor, and the A -> B and B -> A transition-path densities
    (equal for time-reversible dynamics).

    Weights are per transition event: summed over frames, side A gives
    MFPT_AB in frames. See docs/staple_rpe.md for the method.
    """
    import os

    import numpy as np

    from inftools.istar.reading import OrderSource, calculate_infretis_weights
    from inftools.istar.rpe import equilibrium_histogram, extract_hops, solve_rpe

    side = side.strip()
    if side.lower() == "both":
        side = "both"
    elif side.upper() in ("A", "B"):
        side = side.upper()
    else:
        raise typer.BadParameter(f"-side must be A, B or both, not {side!r}")
    sides = ("A", "B") if side == "both" else (side,)
    root, ext = os.path.splitext(out)
    outW = {s: (f"{root}_{s}{ext}" if side == "both" else out) for s in sides}

    for f in (*outW.values(), outP, outH, plot, plotfpt):
        if f and not overw and os.path.exists(f):
            raise ValueError(f"Out file {f} exists! (use -O)")

    wr = calculate_infretis_weights(data, toml, nskip=nskip, verbose=False)
    src_kw = dict(load_dir=None if h5 else load, h5_file=h5)
    rpe = {}
    for s in sides:
        rpe[s] = solve_rpe(wr, extract_hops(wr, side=s, **src_kw))
        print(rpe[s].summary())
        rpe[s].save_weights(outW[s])
        print(f"Hop weights (side {s}) saved to {outW[s]}.")
    for s in sides:
        f = rpe[s].fpt()
        what = "A -> B (from entering A)" if s == "A" else "B -> A (from leaving B and reaching lambda_N-2)"
        print(f"First passage {what}: mean {f['mean']:.6g} frames, std {f['std']:.6g}, "
              f"CV {f['cv']:.3f} (1: single exponential)")
    if side == "both":
        tab, tba = rpe["A"].tp_frames, rpe["B"].tp_frames
        print(f"Mean transition path time: A -> B {tab:.6g}, B -> A {tba:.6g} frames "
              f"(equal for time-reversible dynamics)")

    intf = np.asarray(wr["interfaces"], dtype=float)
    lam = np.linspace(intf[0], intf[-1], nP)
    P = {s: rpe[s].pcross_curve(lam) for s in sides}
    head = {"A": "P_A(lambda)", "B": "P_B(lambda|lambda_N-2)"}
    np.savetxt(outP, np.column_stack([lam] + [P[s] for s in sides]),
               header="staple RPE crossing probabilities; P_A: reach lambda before A after leaving A; "
                      "P_B: reach lambda before B after leaving B and reaching lambda_N-2\n"
                      + " ".join(["lambda"] + [head[s] for s in sides]))
    print(f"P_cross saved to {outP}.")

    cols = (col - 1,) if col2 is None else (col - 1, col2 - 1)
    with OrderSource(**src_kw) as src:
        if side == "both":
            hist = equilibrium_histogram(rpe["A"], rpe["B"], src, bins=bins, cols=cols)
            names = ["rho_eq", "F", "committor", "rho_A", "rho_B", "rho_AB", "rho_BA"]
            what = (f"equilibrium from both sides, frames with lambda <= lambda_N-2 = {hist['lam_max']:.6g};\n"
                    "rho in frames per A -> B -> A cycle per unit, F_eq = -ln(rho_eq/max) (kT), committor to B,\n"
                    "rho_A / rho_B = conditional densities, rho_AB / rho_BA = transition-path densities\n")
            labels = ["rho_eq", "F_eq", "committor_eq", "rho_A", "rho_B", "rho_AB", "rho_BA"]
        else:
            hist = rpe[side].histogram(src, bins=bins, cols=cols)
            o = "B" if side == "A" else "A"
            names = ["rho", "F", "committor", "rho_reactive"]
            what = (f"rho_{side} in frames per {side}->{o} event per unit, F_{side} = -ln(rho_{side}/max) (kT),\n"
                    f"committor = conditional committor to B, rho_{side}{o} = density on paths {side} -> next {o}\n")
            labels = [f"rho_{side}", f"F_{side}", "committor", f"rho_{side}{o}"]
    if col2 is None:
        np.savetxt(outH, np.column_stack([hist["centers"]] + [hist[k] for k in names]),
                   header=f"column {col}; " + what + " ".join(["x"] + labels))
    else:
        cx, cy = hist["centers"]
        X, Y = np.meshgrid(cx, cy, indexing="ij")
        np.savetxt(outH, np.column_stack([X.ravel(), Y.ravel()] + [hist[k].ravel() for k in names]),
                   header=f"columns {col}, {col2}; " + what + " ".join(["x", "y"] + labels))
    print(f"Histograms saved to {outH}.")

    if plot and col2 is None:
        import matplotlib.pyplot as plt

        n = 4 if side == "both" else 3
        fig, ax = plt.subplots(1, n, figsize=(4.3 * n, 3.8))
        for s in sides:
            ax[0].plot(lam, P[s], label={"A": r"$P_A(\lambda)$", "B": r"$P_B(\lambda|\lambda_{N-2})$"}[s])
        ax[0].set_yscale("log")
        ax[0].set_xlabel(r"$\lambda$")
        ax[0].set_ylabel("crossing probability")
        ax[0].legend(frameon=False)
        tag = "eq" if side == "both" else side
        ax[1].plot(hist["centers"], hist["F"])
        ax[1].set_ylabel(rf"$F_{{{tag}}}$ (kT)")
        ax[2].plot(hist["centers"], hist["committor"])
        ax[2].set_ylabel("equilibrium committor" if side == "both" else "conditional committor")
        if side == "both":
            inside = hist["centers"] > intf[0]          # boundary frames of A follow a one-frame convention
            with np.errstate(divide="ignore", invalid="ignore"):
                ax[3].plot(hist["centers"][inside], (hist["rho_AB"] / hist["rho_BA"])[inside])
            ax[3].axhline(1, color="k", lw=0.8)
            ax[3].set_ylabel(r"$\rho_{AB}/\rho_{BA}$ (1: time reversal)")
        for a in ax:
            for x in intf:
                a.axvline(x, c="0.85", lw=0.6, zorder=0)
        for a in ax[1:]:
            a.set_xlabel(f"order.txt column {col}")
        fig.tight_layout()
        fig.savefig(plot, dpi=150)
        print(f"Figure saved to {plot}.")

    if plotfpt:
        _plot_fpt(plotfpt, rpe, sides, nfpt)
        print(f"Figure saved to {plotfpt}.")


def _plot_fpt(fname, rpe, sides, n):
    """Survival and shape of the first-passage-time distribution, and hop durations of three classes."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for s, c in zip(sides, ("C0", "C1")):
        r = rpe[s]
        f = r.fpt(n_samples=n, seed=0)
        t = np.sort(f["samples"])
        lab = "A -> B" if s == "A" else "B -> A (from $\\lambda_{N-2}$)"
        ax[0].plot(t, 1 - np.arange(len(t)) / len(t), color=c,
                   label=f"{lab}: mean {f['mean']:.4g}, CV {f['cv']:.3f}")
        ax[0].plot(t, np.exp(-t / f["mean"]), ":", color=c, lw=1)
        bins = np.linspace(-6, 2.5, 60)
        h, _ = np.histogram(np.log(t / f["mean"]), bins=bins, density=True)
        cc = 0.5 * (bins[1:] + bins[:-1])
        ax[1].plot(cc, h, color=c, label=lab)
    y = np.exp(cc)
    ax[1].plot(cc, y * np.exp(-y), ":", color="0.4", label="exponential")
    ax[0].set_yscale("log")
    ax[0].set_ylim(max(1.0 / n, 1e-4), 1.2)
    ax[0].set_xlabel("t (frames)")
    ax[0].set_ylabel("P(first passage > t)  (dotted: exponential)")
    ax[1].set_xlabel(r"$\ln(t\,/\,\mathrm{MFPT})$")
    ax[1].set_ylabel("density")
    # hop durations: three classes of the first side, in the original interface numbering
    r = rpe[sides[0]]
    h = r.hops
    a, d = h.get("a_orig", h["a"]), h.get("dir_orig", h["dir"])
    N = r.N
    mid = (N - 1) // 2
    first = (0, 1) if r.side == "A" else (N - 1, -1)
    classes = [(first, "leaving A" if r.side == "A" else "leaving B"),
               ((mid, 1), f"min-turn {mid}, heading right"), ((mid + 1, -1), f"max-turn {mid + 1}, heading left")]
    L = np.maximum(h["e"] - h["s"], 1)
    eL = np.unique(np.floor(np.logspace(0, np.log10(max(L.max(), 2)) + 0.01, 50))) + 0.5
    eL = np.r_[0.5, eL[eL > 0.5]]
    cc = 0.5 * (np.log10(eL[1:]) + np.log10(eL[:-1]))
    for (cls, name), c in zip(classes, ("C0", "C1", "C2")):
        m = (a == cls[0]) & (d == cls[1]) & (h["state"] > 0) & ~h["companion"]
        if not m.any() or h["W"][m].sum() == 0:
            continue
        hh, _ = np.histogram(L[m], bins=eL, weights=h["W"][m])
        mean = np.sum(h["W"][m] * L[m]) / h["W"][m].sum()
        ax[2].plot(cc, hh / hh.sum() / np.diff(np.log10(eL)), color=c, label=f"{name} (mean {mean:.4g})")
    ax[2].set_xlabel(r"$\log_{10}$ hop duration (frames)")
    ax[2].set_ylabel(f"density per decade (side {r.side}, WHAM weights)")
    for x in ax:
        x.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
