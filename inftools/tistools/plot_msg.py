from typing import Annotated

import typer


def _read_msg(fname):
    """Return (step, op) from a worker msg file.

    Only the first two columns are parsed, comment lines are skipped and an
    incomplete last line (file still being written) is ignored, so the move
    that is currently running can be plotted too."""
    import numpy as np

    steps, ops = [], []
    with open(fname) as f:
        for line in f:
            if line.startswith("#") or not line.endswith("\n"):
                continue
            tok = line.split(None, 2)
            if len(tok) < 2:
                continue
            try:
                steps.append(float(tok[0]))
                ops.append(float(tok[1]))
            except ValueError:
                continue
    return np.array(steps), np.array(ops)


def plot_msg(
    toml: Annotated[str, typer.Option("-toml")] = "infretis.toml",
    add_markers: Annotated[bool, typer.Option("--add_markers",
        help = "Also plot markers on discrete phasepoints")] = False,
    out: Annotated[str, typer.Option("-out",
        help = "Save the figure to this file instead of showing it")] = "",
):
    """Plot the order printed in the worker*/msg* files, so we
    can visualize the progress of the shooting moves.

    Require that the user be in the root sim folder.

        TODO: color code last accepted WF subpath and the extension
        phase."""
    import os
    import re

    import matplotlib.pyplot as plt

    from inftools.misc.infinit_helper import read_toml

    intfs, cap = [], None
    # if toml, plot interfaces
    if os.path.isfile(toml):
        config = read_toml(toml)
        intfs = config["simulation"]["interfaces"]
        cap = config["simulation"]["tis_set"].get("interface_cap", None)

    # all worker folders, also when some numbers are missing
    wnums = sorted(
        int(m.group(1)) for d in os.listdir(".")
        if (m := re.fullmatch(r"worker(\d+)", d)) and os.path.isdir(d)
    )
    workers = len(wnums)
    if workers == 0:
        print("Not in the root infretis simulation folder!")
        return

    # Set grid size
    x_grid, y_grid = 1, 1
    while x_grid * y_grid < workers:
        x_grid += 1
        if x_grid * y_grid >= workers:
            break
        y_grid += 1

    fig, axes = plt.subplots(x_grid, y_grid, squeeze=False,
                             figsize=(4 * y_grid, 3 * x_grid))
    axes = axes.flatten()
    for ax in axes[workers:]:
        ax.set_visible(False)

    for i, wn in enumerate(wnums):
        wfolder = f"worker{wn}"
        ax = axes[i]
        col = f"C{wn % 10}"
        idx = 0
        ens = -1

        # msg files of the current move, in sub-path order
        files = [j for j in os.listdir(wfolder)
                 if re.fullmatch(r"msg-\d+_\d+_\d+_traj[FB]\.txt", j)]
        files.sort(key=lambda j: int(j.split("_")[-2]))

        for file in files:
            ens = int(file[4:7])
            step, op = _read_msg(os.path.join(wfolder, file))
            if len(op) == 0:
                print("cannot plot", wfolder + "/" + file,
                      "perhaps no op printed yet")
                continue
            if "trajB" in file:
                # backward segment: plot in forward time
                ax.plot(step + idx, op[::-1], ls="--", color=col,
                        marker="^" if add_markers else None)
                ax.scatter([step[0] + idx], [op[-1]], color=col,
                           marker="<", edgecolor="k", zorder=100)
                ax.scatter([step[-1] + idx], [op[0]], color="k",
                           marker="x", zorder=100)
            else:
                ax.plot(step + idx - 1, op, color=col,
                        marker="o" if add_markers else None)
                ax.scatter([step[-1] + idx - 1], [op[-1]], color=col,
                           marker=">", edgecolor="k", zorder=100)
            idx += len(step)

        if ens < 0:
            ax.set_title(f"worker{wn} (no msg)")
            continue
        ax.set_title(f"{ens:03}-worker{wn}  ({idx} frames)")
        # plt ensemble intfs
        if intfs:
            intf_idx = ens if ens == 0 else ens - 1
            ax.axhline(intfs[intf_idx], color=col, alpha=0.3)
            ax.axhline(intfs[0], color="k")
            ax.axhline(intfs[-1], color="k")
            if cap is not None:
                ax.axhline(cap, color="r", ls="--")

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=120)
        print("saved", out)
    else:
        plt.show()
