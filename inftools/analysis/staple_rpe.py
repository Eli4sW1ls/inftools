"""Command line front end of :mod:`inftools.istar.rpe` (reweighted path ensemble for StapleTIS)."""

from typing import Annotated, Optional

import typer


def staple_rpe(
    toml: Annotated[str, typer.Option("-toml", help="The infretis.toml file")] = "infretis.toml",
    data: Annotated[str, typer.Option("-data", help="The infretis_data.txt file")] = "infretis_data.txt",
    h5: Annotated[Optional[str], typer.Option("-h5", help="inft store_txt archive with the order parameters")] = None,
    load: Annotated[str, typer.Option("-load", help="load folder with <pnr>/order.txt (when no -h5)")] = "load",
    nskip: Annotated[int, typer.Option("-nskip", help="Skip the first nskip lines of infretis_data.txt")] = 0,
    out: Annotated[str, typer.Option("-out", help="Output: RPE weight of every hop")] = "rpe_weights.txt",
    outP: Annotated[str, typer.Option("-outP", help="Output: continuous crossing probability")] = "rpe_pcross.txt",
    nP: Annotated[int, typer.Option("-nP", help="Number of lambda values for -outP")] = 400,
    outH: Annotated[str, typer.Option("-outH", help="Output: density, free energy and committor")] = "rpe_histogram.txt",
    col: Annotated[int, typer.Option("-col", help="order.txt column to histogram (1 = order parameter)")] = 1,
    col2: Annotated[Optional[int], typer.Option("-col2", help="Second column for a 2D histogram")] = None,
    bins: Annotated[int, typer.Option("-bins", help="Number of bins (per dimension)")] = 100,
    plot: Annotated[Optional[str], typer.Option("-plot", help="Save an overview figure (1D histograms)")] = None,
    overw: Annotated[bool, typer.Option("-O", help="Force overwriting of files")] = False,
):
    """Reweighted path ensemble (RPE) of a StapleTIS simulation.

    Gives every staple path (every hop between two turns) the weight with
    which its phase points represent the trajectories that last visited A,
    the StapleTIS counterpart of the RETIS path weights (`inft
    get_path_weights`). From these it writes the continuous crossing
    probability P_A(lambda), and the conditional density, free energy
    (-ln rho_A, kT) and committor along any order.txt column(s).

    Weights are per A -> B event: summed over frames they give MFPT_AB in
    frames. See inftools/istar/rpe.py for the derivation.
    """
    import os

    import numpy as np

    from inftools.istar.reading import OrderSource, calculate_infretis_weights
    from inftools.istar.rpe import staple_rpe as build

    for f in (out, outP, outH, plot):
        if f and not overw and os.path.exists(f):
            raise ValueError(f"Out file {f} exists! (use -O)")

    wr = calculate_infretis_weights(data, toml, nskip=nskip, verbose=False)
    rpe = build(wr, load_dir=None if h5 else load, h5_file=h5)
    print(rpe.summary())

    rpe.save_weights(out)
    print(f"Hop weights saved to {out}.")

    intf = rpe.interfaces
    lam = np.linspace(intf[0], intf[-1], nP)
    P = rpe.pcross_curve(lam)
    np.savetxt(outP, np.c_[lam, P], header="lambda P_A(lambda) (staple RPE)")
    print(f"P_cross saved to {outP}.")

    cols = (col - 1,) if col2 is None else (col - 1, col2 - 1)
    with OrderSource(load_dir=None if h5 else load, h5_file=h5) as src:
        hist = rpe.histogram(src, bins=bins, cols=cols)
    if col2 is None:
        np.savetxt(outH, np.c_[hist["centers"], hist["rho"], hist["F"], hist["committor"], hist["rho_AB"]],
                   header=(f"column {col}; rho_A in frames per A->B event per unit, F_A = -ln(rho_A/max) (kT),\n"
                           "committor = conditional committor, rho_AB = density on paths A -> next B\n"
                           "x rho_A F_A committor rho_AB"))
    else:
        cx, cy = hist["centers"]
        X, Y = np.meshgrid(cx, cy, indexing="ij")
        np.savetxt(outH, np.c_[X.ravel(), Y.ravel(), hist["rho"].ravel(), hist["F"].ravel(),
                               hist["committor"].ravel(), hist["rho_AB"].ravel()],
                   header=f"columns {col}, {col2}\nx y rho_A F_A committor rho_AB")
    print(f"Histograms saved to {outH}.")

    if plot and col2 is None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        ax[0].plot(lam, P)
        ax[0].set_yscale("log")
        ax[0].set_xlabel(r"$\lambda$")
        ax[0].set_ylabel(r"$P_A(\lambda)$")
        ax[1].plot(hist["centers"], hist["F"])
        ax[1].set_ylabel(r"$F_A$ (kT)")
        ax[2].plot(hist["centers"], hist["committor"])
        ax[2].set_ylabel("conditional committor")
        for a in ax:
            for x in intf:
                a.axvline(x, c="0.85", lw=0.6, zorder=0)
        for a in ax[1:]:
            a.set_xlabel(f"order.txt column {col}")
        fig.tight_layout()
        fig.savefig(plot, dpi=150)
        print(f"Figure saved to {plot}.")
