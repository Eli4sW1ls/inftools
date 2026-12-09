"""Figures for docs/staple_rpe.md.

    python docs/figures/make_rpe_figures.py SIMROOT [--cache DIR]

SIMROOT holds the 1D staple runs {bumps_x8,flat_x8,lgv_x8}/s*/ (infretis_data.txt,
infretis.toml, archive.h5), made with infretis/examples/staple_interface_optimum. The exact
references come from that example (exact_ref.py, systems.py; set INFRETIS_EXAMPLE) and
from the optimalrcs exact committors (set OPTIMALRCS_EXACT). Hops are cached in --cache.

Writes rpe_hops.png, rpe_wham.png, rpe_validation.png and rpe_fpt.png next to this script.
rpe_fpt.png compares with brute-force MD of the same 1D dynamics (cached in --cache).
"""
import argparse
import contextlib
import glob
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from inftools.istar.reading import OrderSource, calculate_infretis_weights  # noqa: E402
from inftools.istar.rpe import (equilibrium_profile, extract_hops, hop_sequence,  # noqa: E402
                                path_hops, solve_rpe)
from inftools.istar.weights import path_ensemble_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLE = os.environ.get("INFRETIS_EXAMPLE", "/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/APPTIS/"
                         "infretis/examples/staple_interface_optimum")
QEXACT = os.environ.get("OPTIMALRCS_EXACT", "/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/"
                        "optimalrcs/examples/figures_by_potential")
RUNS = {"bumps_x8": ("two_bumps", "1d_two_bumps/exact/q_exact_longmd_two_bumps.npz", "overdamped, two bumps"),
        "flat_x8": ("flat", "1d_flat/exact/q_exact_staple_flat_br10.npz", "overdamped, flat"),
        "lgv_x8": ("flat_lgv", None, "Langevin, flat")}
NBINS = 40


def load(d):
    with contextlib.redirect_stdout(io.StringIO()):
        return calculate_infretis_weights(f"{d}/infretis_data.txt", f"{d}/infretis.toml")


def hops(wr, d, cache, tag, side):
    intf = np.asarray(wr["interfaces"])
    edges = np.linspace(intf[0], intf[-1], NBINS + 1)
    name = "A" if side == "A" else "Bboth"
    return extract_hops(wr, h5_file=f"{d}/archive.h5", edges=edges, side=side,
                        cache_file=f"{cache}/h_{tag}_{name}.npz")


# ----------------------------------------------------------------------------- figure 1
def fig_hops(simroot):
    """Three stored paths of bumps_x8/s0 and the hops cut out of them."""
    d = f"{simroot}/bumps_x8/s0"
    wr = load(d)
    D = wr["path_data"]
    intf = np.asarray(wr["interfaces"])
    N = len(intf)
    a, b = np.asarray(D["start_intf"]).astype(int), np.asarray(D["end_intf"]).astype(int)
    pf = np.asarray(D["path_f"])
    wanted = [((0, 1), "excursion from A, label 0 -> 1:\nthe hop 0 -> 1 plus its 1 -> 0 companion"),
              ((3, 6), "turn-to-turn staple, label 3 -> 6:\none hop between two turn extrema"),
              ((N - 1, 4), f"from B, label {N - 1} -> 4:\nused by the B-conditional RPE")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    with OrderSource(h5_file=f"{d}/archive.h5") as src:
        for ax, ((la, lb), title) in zip(axes, wanted):
            rows = np.flatnonzero((a == la) & (b == lb) & (pf.sum(1) > 0))
            for n in rows:
                o = src.get(int(D["pnr"][n]))
                if o is None:
                    continue
                o = o[:, 0]
                found = path_hops(o, intf, la, lb)
                if found and 25 < len(o) < 400:
                    break
            t = np.arange(len(o))
            ax.plot(t, o, color="0.6", lw=1, label="stored path (overhangs grey)")
            for k, (ha, hb, s, e, comp) in enumerate(found):
                c = "C1" if comp else "C0"
                ax.plot(t[s:e + 1], o[s:e + 1], color=c, lw=2,
                        label=f"hop {ha} -> {hb}" + (" (companion)" if comp else "") + ": frames [s, e)")
                ax.plot([s], [o[s]], "o", color=c, ms=5)
            for i, lam in enumerate(intf):
                ax.axhline(lam, color="k" if i in (0, N - 1) else "0.85", lw=0.8 if i in (0, N - 1) else 0.6,
                           zorder=0)
            ax.axhspan(intf[0] - 1, intf[0], color="C2", alpha=0.08, zorder=0)
            ax.axhspan(intf[-1], intf[-1] + 1, color="C3", alpha=0.08, zorder=0)
            ax.set_ylim(intf[0] - 0.03, intf[-1] + 0.03)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("frame")
            ax.legend(fontsize=7, loc="upper left" if la != N - 1 else "lower left", frameon=False)
            ax.text(t[-1], intf[0] - 0.02, "A", color="C2", ha="right", fontsize=9)
            ax.text(t[-1], intf[-1] + 0.012, "B", color="C3", ha="right", fontsize=9)
    axes[0].set_ylabel(r"$\lambda$ (grey lines: interfaces)")
    fig.tight_layout()
    fig.savefig(HERE / "rpe_hops.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 2
def fig_wham(simroot, cache):
    """Class [0->] of bumps_x8/s0: per-window reach distributions and their WHAM combination."""
    d = f"{simroot}/bumps_x8/s0"
    wr = load(d)
    intf = np.asarray(wr["interfaces"])
    H = hops(wr, d, cache, "bumps_x8_s0", "A")
    r = solve_rpe(wr, H)
    wk, _ = path_ensemble_weights(wr["path_data"])
    m = (H["a"] == 0) & (H["dir"] == 1) & (H["state"] == 1) & ~H["companion"]
    reach, member = H["reach"][m], H["member"][m]
    c = wk[H["row"][m]][:, 1:] * member
    lam = np.linspace(intf[0], intf[-1], 300)
    P_w = r.class_P[(0, 1)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for e in range(len(intf) - 1):
        ce = c[:, e]
        if ce.sum() == 0:
            continue
        cond = np.array([ce[reach >= x].sum() for x in lam]) / ce.sum()
        cond[lam < intf[e]] = np.nan
        col = plt.cm.viridis(e / (len(intf) - 2))
        axes[0].plot(lam, cond, color=col, label=f"window {e}" if e < 5 or e == len(intf) - 2 else None)
        axes[1].plot(lam, cond * P_w[e], color=col, lw=3, alpha=0.5)
    axes[1].plot(lam, r.class_pcross(0, 1, lam), "k", lw=1, label=r"WHAM $P_{[0\to]}(\lambda)$")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$ (reach of the hop)")
        for x in intf:
            ax.axvline(x, color="0.85", lw=0.6, zorder=0)
    axes[0].set_ylabel(r"fraction of the window's hops reaching $\lambda$")
    axes[0].set_title("each window samples the class beyond its own\nmiddle interface (raw MC weights)", fontsize=9)
    axes[1].set_title(r"scaled by the WHAM $P(\lambda_e)$ they fall onto one" "\n"
                      r"binless curve; $W(X) \propto \sum_e c_e(X) / \sum_e n_e / P(\lambda_e)$", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "rpe_wham.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 3
def exact_refs(run, intf, cache):
    """Exact P_A at the interfaces and P_B(lambda_i | lambda_{N-2}) by mirror symmetry, and V(x)."""
    f = Path(cache) / f"exact_{run}.json"
    if f.exists():
        return json.loads(f.read_text())
    sys.path.insert(0, EXAMPLE)
    from systems import SYSTEMS
    from fast1d_engine import make_force
    sysd = SYSTEMS[RUNS[run][0]]
    _, V = make_force(sysd["potential"], sysd["potential_kwargs"])
    x = np.linspace(intf[0], intf[-1], 401)
    out = {"x": x.tolist(), "V": [float(V(t)) / sysd["kT"] for t in x]}
    if sysd["integrator"] == "overdamped":
        from exact_ref import exact_overdamped
        P = lambda l: 1.0 if l <= sysd["A"] + 1e-12 else exact_overdamped({**sysd, "B": float(l)}, 1500)[0]  # noqa
        c = sysd["A"] + sysd["B"]
        out["PA"] = [P(l) for l in intf]
        PB = np.array([P(c - l) for l in intf])
        out["PB"] = (PB / PB[len(intf) - 2]).tolist()
    f.write_text(json.dumps(out))
    return out


def fig_validation(simroot, cache):
    fig, axes = plt.subplots(len(RUNS), 4, figsize=(15, 3.3 * len(RUNS)))
    for row, (run, (_, qfile, label)) in zip(axes, RUNS.items()):
        seeds = sorted(glob.glob(f"{simroot}/{run}/s*"))
        res = []
        for d in seeds:
            if not os.path.exists(f"{d}/archive.h5"):
                continue
            wr = load(d)
            intf = np.asarray(wr["interfaces"])
            tag = f"{run}_{Path(d).name}"
            rA = solve_rpe(wr, hops(wr, d, cache, tag, "A"))
            rB = solve_rpe(wr, hops(wr, d, cache, tag, "B"))
            eq = equilibrium_profile(rA, rB)
            lam = np.linspace(intf[0], intf[-1], 120)
            res.append({"PA": rA.pcross_curve(lam), "PB": rB.pcross_curve(lam), "FA": rA.profile()["prob"],
                        "eq": eq["rho_eq"], "qA": rA.profile()["committor"], "qeq": eq["committor"],
                        "tr": eq["rho_AB"] / eq["rho_BA"]})
        ex = exact_refs(run, intf, cache)
        x = eq["centers"]
        valid = eq["valid"]
        ns = len(res)

        def ms(key, f=lambda v: v):
            v = np.array([f(r[key]) for r in res])
            return np.nanmean(v, 0), np.nanstd(v, 0, ddof=1) / np.sqrt(ns)

        def band(ax, xx, mean, err, c, lab):
            ax.plot(xx, mean, color=c, label=lab)
            ax.fill_between(xx, mean - err, mean + err, color=c, alpha=0.3, lw=0)

        ax = row[0]
        m, e = ms("PA")
        band(ax, lam, m, e, "C0", r"$P_A(\lambda)$")
        m, e = ms("PB")
        band(ax, lam, m, e, "C1", r"$P_B(\lambda\,|\,\lambda_{N-2})$")
        if "PA" in ex:
            ax.plot(intf, ex["PA"], "o", color="C0", mfc="none", label="exact")
            ax.plot(intf[:-1], ex["PB"][:-1], "s", color="C1", mfc="none", label="exact (mirror symmetry)")
        ax.set_yscale("log")
        ax.set_ylabel(label + "\n\ncrossing probability")
        # free energies: -ln of the density, shifted to zero mean on the valid bins
        ax = row[1]
        V = np.interp(x, ex["x"], ex["V"])
        for key, c, lab in (("eq", "C1", r"equilibrium $-\ln(\rho_A+\rho_B)$"), ("FA", "C0", r"A-conditional $-\ln\rho_A$")):
            F = np.array([-np.log(r[key]) for r in res])
            F -= np.nanmean(F[:, valid], 1, keepdims=True)
            band(ax, x, np.nanmean(F, 0), np.nanstd(F, 0, ddof=1) / np.sqrt(ns), c, lab)
        ax.plot(x[valid], V[valid] - V[valid].mean(), "k--", lw=1, label=r"$\beta V(x)$ (exact equilibrium)")
        ax.set_ylabel("F / kT")
        ax = row[2]
        m, e = ms("qA")
        band(ax, x, m, e, "C0", "A-conditional")
        m, e = ms("qeq")
        band(ax, x, m, e, "C1", "equilibrium (both sides)")
        if qfile:
            q = np.load(f"{QEXACT}/{qfile}")
            ax.plot(q["x"], q["q"], "k--", lw=1, label="exact")
        ax.set_ylabel("committor")
        ax = row[3]
        m, e = ms("tr")
        band(ax, x, m, e, "C2", None)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylim(0.8, 1.2)
        ax.set_ylabel(r"$\rho_{AB}/\rho_{BA}$ (1: time reversal)")
        for ax in row:
            ax.set_xlabel(r"$\lambda$")
            for lv in intf:
                ax.axvline(lv, color="0.88", lw=0.6, zorder=0)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False)
        row[0].set_title(f"{ns} independent runs: mean and standard error", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "rpe_validation.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 4
def _integrator(sysd, rng):
    """The example's dynamics, vectorised over walkers (walls, two bumps; overdamped or BAOAB)."""
    dt, g, kT, m = sysd["dt"], sysd["gamma"], sysd["kT"], sysd.get("mass", 1.0)
    pk = sysd["potential_kwargs"]

    def force(x):
        out = np.where(x < pk["left"], -pk["k"] * (x - pk["left"]), 0.0)
        out = np.where(x > pk["right"], -pk["k"] * (x - pk["right"]), out)
        if sysd["potential"] == "two_bumps":
            c = 2 * np.pi / pk["w"]
            out = np.where((x >= pk["a"]) & (x <= pk["b"]), -0.5 * pk["h"] * c * np.sin(c * (x - pk["a"])), out)
        return out

    lgv = sysd["integrator"] != "overdamped"
    c1 = np.exp(-g * dt)
    sv, s_od = np.sqrt(kT / m * (1 - c1 * c1)), np.sqrt(2 * kT * dt / (m * g))

    def step(x, v):
        if lgv:
            v = v + 0.5 * dt * force(x) / m
            x = x + 0.5 * dt * v
            v = c1 * v + sv * rng.standard_normal(len(x))
            x = x + 0.5 * dt * v
            v = v + 0.5 * dt * force(x) / m
        else:
            x = x + dt / (m * g) * force(x) + s_od * rng.standard_normal(len(x))
        return x, v
    return step, lgv


def md_reference(run, intf, cache, n_fpt=20000, walkers=40, steps=125000):
    """Brute-force MD: A -> B first-passage times from the first frame in A, and hops of free MD."""
    f = Path(cache) / f"md_{run}.npz"
    if f.exists():
        z = np.load(f)
        return z["fpt"], z["hops"]
    sys.path.insert(0, EXAMPLE)
    from systems import SYSTEMS
    sysd = SYSTEMS[RUNS[run][0]]
    rng = np.random.default_rng(0)
    step, lgv = _integrator(sysd, rng)
    A, B, kT = sysd["A"], sysd["B"], sysd["kT"]
    x = np.full(n_fpt, A - 1e-12)
    v = -np.sqrt(kT) * np.sqrt(-2 * np.log(rng.random(n_fpt))) if lgv else np.zeros(n_fpt)  # flux-weighted entry
    t, idx, k = np.zeros(n_fpt), np.arange(n_fpt), 0
    while idx.size:
        k += 1
        x[idx], v[idx] = step(x[idx], v[idx])
        hit = x[idx] >= B
        t[idx[hit]] = k
        idx = idx[~hit]
    x = rng.uniform(A, B, walkers)
    v = rng.normal(0, np.sqrt(kT), walkers)
    traj = np.empty((steps, walkers))
    for k in range(steps):
        x, v = step(x, v)
        traj[k] = x
    hops = np.array([(a, b, e - s) for w in range(walkers) for a, b, s, e in hop_sequence(traj[:, w], intf)])
    np.savez(f, fpt=t, hops=hops)
    return t, hops


def fig_fpt(simroot, cache, n_samples=50000):
    fig, axes = plt.subplots(len(RUNS), 3, figsize=(14, 3.4 * len(RUNS)))
    summary = {}
    for row, (run, (_, _, label)) in zip(axes, RUNS.items()):
        rs = []
        for d in sorted(glob.glob(f"{simroot}/{run}/s*")):
            if os.path.exists(f"{d}/archive.h5"):
                wr = load(d)
                rs.append(solve_rpe(wr, hops(wr, d, cache, f"{run}_{Path(d).name}", "A")))
        intf, N = rs[0].interfaces, rs[0].N
        md_t, md_h = md_reference(run, intf, cache)
        fp = [r.fpt(n_samples=n_samples, seed=i) for i, r in enumerate(rs)]
        means = np.array([f["mean"] for f in fp])
        cvs = np.array([f["cv"] for f in fp])
        sem = lambda a: a.std(ddof=1) / np.sqrt(len(a))  # noqa: E731
        summary[run] = dict(mean=means.mean(), mean_err=sem(means), cv=cvs.mean(), cv_err=sem(cvs),
                            md_mean=md_t.mean(), md_mean_err=md_t.std() / np.sqrt(len(md_t)),
                            md_cv=md_t.std() / md_t.mean())
        # survival
        ax = row[0]
        tg = np.linspace(0, np.quantile(md_t, 0.999), 300)
        S = np.array([[np.mean(f["samples"] > x) for x in tg] for f in fp])
        m, e = S.mean(0), S.std(0, ddof=1) / np.sqrt(len(S))
        ax.plot(tg, m, color="C0", label=f"RPE chain ({len(rs)} runs)")
        ax.fill_between(tg, m - e, m + e, color="C0", alpha=0.3, lw=0)
        ax.plot(tg, [np.mean(md_t > x) for x in tg], "k--", lw=1, label=f"MD ({len(md_t)} walkers)")
        ax.plot(tg, np.exp(-tg / md_t.mean()), ":", color="0.5", label="exp(-t / MFPT$_{MD}$)")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.2)
        ax.set_xlabel("t (frames)")
        ax.set_ylabel(label + "\n\nP(FPT > t)")
        s_ = summary[run]
        ax.set_title(f"MFPT {s_['mean']:.0f} $\\pm$ {s_['mean_err']:.0f} (RPE) vs {s_['md_mean']:.0f} $\\pm$ "
                     f"{s_['md_mean_err']:.0f} (MD)\nCV {s_['cv']:.3f} $\\pm$ {s_['cv_err']:.3f} vs {s_['md_cv']:.3f}",
                     fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        # shape: distribution of ln(t / mean)
        ax = row[1]
        bins = np.linspace(-6, 2.5, 60)
        H = np.array([np.histogram(np.log(f["samples"] / f["mean"]), bins=bins, density=True)[0] for f in fp])
        c = 0.5 * (bins[1:] + bins[:-1])
        m, e = H.mean(0), H.std(0, ddof=1) / np.sqrt(len(H))
        ax.plot(c, m, color="C0", label="RPE chain")
        ax.fill_between(c, m - e, m + e, color="C0", alpha=0.3, lw=0)
        ax.plot(c, np.histogram(np.log(md_t / md_t.mean()), bins=bins, density=True)[0], "k--", lw=1, label="MD")
        y = np.exp(c)
        ax.plot(c, y * np.exp(-y), ":", color="0.5", label="exponential")
        ax.set_xlabel(r"$\ln(t\,/\,\mathrm{MFPT})$")
        ax.set_ylabel("density")
        ax.legend(fontsize=7, frameon=False)
        # hop durations of three classes
        ax = row[2]
        mid = (N - 1) // 2
        classes = [((0, 1), "[0$\\to$] (leaving A)"), ((mid, 1), f"min-turn {mid}, heading right"),
                   ((mid + 1, -1), f"max-turn {mid + 1}, heading left")]
        ma, mb, ml = md_h[:, 0], md_h[:, 1], md_h[:, 2].astype(float)
        mdir = np.where((mb > ma) | ((ma == 0) & (mb == 0)), 1, -1)
        # durations are whole frames: bin edges at half-integers, roughly log-spaced
        eL = np.unique(np.floor(np.logspace(0, np.log10(max(ml.max(), 2)) + 0.01, 50))) + 0.5
        eL = np.r_[0.5, eL[eL > 0.5]]
        dlog = np.diff(np.log10(eL))
        cc = 0.5 * (np.log10(eL[1:]) + np.log10(eL[:-1]))

        def dens(Lv, w=None):
            h_, _ = np.histogram(Lv, bins=eL, weights=w)
            return h_ / h_.sum() / dlog
        for (cls, name), col in zip(classes, ("C0", "C1", "C2")):
            Hs = []
            for r in rs:
                h_ = r.hops
                m_ = (h_["a"] == cls[0]) & (h_["dir"] == cls[1]) & (h_["state"] > 0) & ~h_["companion"]
                Ls = np.maximum(h_["e"][m_] - h_["s"][m_], 1)
                Hs.append(dens(Ls, h_["W"][m_]))
            Hs = np.array(Hs)
            ax.plot(cc, Hs.mean(0), color=col, label=name)
            ax.fill_between(cc, Hs.mean(0) - Hs.std(0, ddof=1) / np.sqrt(len(Hs)),
                            Hs.mean(0) + Hs.std(0, ddof=1) / np.sqrt(len(Hs)), color=col, alpha=0.3, lw=0)
            mm = (ma == cls[0]) & (mdir == cls[1])
            ax.plot(cc, dens(np.maximum(ml[mm], 1)), "--", color=col, lw=1.2)
        ax.set_xlabel(r"$\log_{10}$ hop duration (frames)")
        ax.set_ylabel("density per decade\n(solid: WHAM-weighted hops, dashed: MD)")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "rpe_fpt.png", dpi=130)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("simroot")
    p.add_argument("--cache", default=str(HERE / ".cache"))
    args = p.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    fig_hops(args.simroot)
    fig_wham(args.simroot, args.cache)
    fig_validation(args.simroot, args.cache)
    for run, v in fig_fpt(args.simroot, args.cache).items():
        print(run, {k: round(float(x), 4) for k, x in v.items()})
