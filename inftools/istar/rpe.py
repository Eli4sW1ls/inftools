"""Reweighted path ensemble (RPE) for StapleTIS / iSTAR.

The RETIS RPE (Rogal, Lechner, Juraszek, Ensing, Bolhuis, JCP 133, 174109
(2010)) gives every sampled path a weight with which its phase points
represent the equilibrium distribution of trajectories that last visited A.
This module derives the same for staple paths.

Derivation
----------
Cut an (A-conditional, recycled at B) equilibrium trajectory at the extrema
of its turns. Between two consecutive turn extrema lies one *hop*
``a -> b``: from the turn at interface a to the turn at interface b. A
staple path is exactly one hop plus the overhangs that complete its two
turns, so the extrema-to-extrema pieces ``[s_ext, e_ext)`` of the staples
tile the trajectory without overlap; the dwell in A is tiled by the [0-]
paths.

1. *Hop classes.* A hop starts in a state s of the iSTAR MSM: [0->]
   (leaving A, a = 0), a min-turn at a heading right, or a max-turn at a
   heading left. Its *reach* r is its maximum (right-going) or minimum
   (left-going). Window e (ensemble ``pe = e + 1``, middle interface
   lambda_e) contains a hop iff ``min(a, b) <= e <= max(a, b)``: for a
   right-going class, window e holds exactly the hops of the class with
   ``b >= e``, i.e. ``r >= lambda_e``. Each class therefore is a small TIS
   problem with nested "interfaces" lambda_a, lambda_{a+1}, ..., and WHAM
   over those windows gives the class-conditional hop distribution
   W_s(X) (sum 1 over the class) and the class crossing function
   ``P_s(lambda) = sum_{r(X) >= lambda} W_s(X)``.

2. *Class frequencies.* ``p[a][b] = sum_{X in s, b(X) = b} W_s(X)`` are the
   MSM transition probabilities. The fundamental matrix of the MSM (B
   absorbing, entered from [0-]) gives nu_s, the expected number of visits
   to state s per A -> B event.

3. *RPE weight.* A hop X of class s gets ``F(X) = nu_s W_s(X)``, a [0-]
   path ``F = nu_[0-] W_0(X) / xi``. Then

   * ``sum_X F(X) |seg(X)|`` is the mean A -> B cycle time in frames
     (MFPT_AB, A dwell included);
   * ``rho_A(x) ~ sum_X F(X) sum_{t in seg(X)} delta(x - x_t)`` is the
     density of phase points whose last visited state is A, so
     ``-ln rho_A`` is the conditional free energy;
   * with h the MSM committor of the end-turn state of X, the conditional
     committor is ``sum F h / sum F`` per bin, and ``sum F h`` per bin is
     the density on trajectories from A that next reach B.

4. *Continuous P_cross.* ``P_A(lambda)`` follows from the MSM truncated
   at lambda: a right-going hop with ``r >= lambda`` is absorbed at lambda,
   all other hops move on as before (memory loss at turns, the iSTAR
   assumption).

The only assumptions beyond those of the iSTAR MSM are that each window
samples each hop class proportional to the equilibrium path measure, and
that hops are Markovian at turns. Classes follow the path labels, as the
iSTAR weight matrices do. An excursion A -> max in [lambda_1, lambda_2)
-> A is both the hop 0 -> 1 and the hop 1 -> 0 (same frames): its 1 -> 0
half is weighted like its 0 -> 1 half, and paths labelled 1 -> 0 are not
used (adding them to class [0->] biases P(lambda_1) by +4%, 2.4 sigma,
against the exact value of the overdamped two-bump system).

This module only needs numpy (h5py for archives); the MSM layout is that
of :func:`tistools.construct_M_istar`.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .reading import OrderSource, compute_xi, compute_xi_running
from .weights import path_ensemble_weights

__all__ = [
    "turn_scan", "hop_sequence", "path_hops", "wham_class", "msm_matrix",
    "StapleRPE", "extract_hops", "solve_rpe", "staple_rpe", "running_rpe",
]


# --------------------------------------------------------------------------- turns and hops
def turn_scan(orders: np.ndarray, interfaces: np.ndarray):
    """
    Turn at the start of ``orders``, exactly as infretis' ``_turn_from_end``.

    Returns ``(ok, turn_interface, extremum_index)``.
    """
    first = orders[0]
    if len(orders) < 2 or orders[1] == first:
        return False, None, None
    lr = 1 if orders[1] > first else -1
    ext, ext_idx = first, 0
    for idx in range(1, len(orders)):
        v = orders[idx]
        if lr * v > lr * ext:
            ext, ext_idx = v, idx
            continue
        if lr == 1:
            elig = np.flatnonzero((interfaces >= first) & (interfaces <= ext))
            if len(elig) >= 2 and v <= interfaces[elig[-2]]:
                return True, int(elig[-1]), int(ext_idx)
        else:
            elig = np.flatnonzero((interfaces <= first) & (interfaces >= ext))
            if len(elig) >= 2 and v >= interfaces[elig[1]]:
                return True, int(elig[0]), int(ext_idx)
    return False, None, None


def hop_sequence(orders: np.ndarray, interfaces: Sequence[float]):
    """
    All complete hops of a trajectory piece, as a list of ``(a, b, s_ext, e_ext)``.

    a and b are the start and end turn interfaces (0 = A, N-1 = B), s_ext
    and e_ext the frame indices of the turn extrema. For a turn in A the
    extremum is the last frame of the A visit, for B the first frame in
    B, and a hop into A or B ends at its first frame in A or B. The first
    turn of the piece is found as infretis does (:func:`turn_scan`), the
    following ones by the same rule run forwards: after a min-turn a
    max-turn at j (lambda_j <= max < lambda_{j+1}) completes when the
    trajectory drops to lambda_{j-1}, and vice versa.
    """
    o = np.asarray(orders, dtype=float)
    intf = np.asarray(interfaces, dtype=float)
    N, L = len(intf), len(o)
    lam_a, lam_b = intf[0], intf[-1]
    hops = []

    def leave(idx, inside):
        """Index of the last frame of the A/B visit containing idx, None if the piece ends inside."""
        out = np.flatnonzero(~inside(o[idx:]))
        return None if out.size == 0 else idx + int(out[0]) - 1

    in_a = lambda x: x <= lam_a  # noqa: E731
    in_b = lambda x: x >= lam_b  # noqa: E731

    if L < 2:
        return hops
    if in_a(o[0]):
        turn, t, d = 0, leave(0, in_a), 1
    elif in_b(o[0]):
        turn, t, d = N - 1, leave(0, in_b), -1
    else:
        ok, turn, t = turn_scan(o, intf)
        if not ok:
            return hops
        d = -1 if o[t] > o[0] else 1          # after a max-turn the hop heads down
    while t is not None and t < L - 1:
        ext, k_ext, nxt = o[t], t, None
        for idx in range(t + 1, L):
            v = o[idx]
            if in_b(v):
                if d == -1:
                    j = int(np.searchsorted(intf, ext, side="left"))
                    if j <= N - 2:            # min-turn at j completes here, then j -> B
                        hops.append((turn, j, t, k_ext))
                        hops.append((j, N - 1, k_ext, idx))
                    else:
                        hops.append((turn, N - 1, t, idx))
                else:
                    hops.append((turn, N - 1, t, idx))
                nxt = (N - 1, leave(idx, in_b), -1)
                break
            if in_a(v):
                if d == 1:
                    j = int(np.searchsorted(intf, ext, side="right") - 1)
                    if j >= 1:                # max-turn at j completes here, then j -> A
                        hops.append((turn, j, t, k_ext))
                        hops.append((j, 0, k_ext, idx))
                    else:
                        hops.append((turn, 0, t, idx))
                else:
                    hops.append((turn, 0, t, idx))
                nxt = (0, leave(idx, in_a), 1)
                break
            if d * v > d * ext:
                ext, k_ext = v, idx
                continue
            if d == 1:
                j = int(np.searchsorted(intf, ext, side="right") - 1)
                if j >= 1 and v <= intf[j - 1]:
                    hops.append((turn, j, t, k_ext))
                    nxt = (j, k_ext, -1)
                    break
            else:
                j = int(np.searchsorted(intf, ext, side="left"))
                if j + 1 <= N - 1 and v >= intf[j + 1]:
                    hops.append((turn, j, t, k_ext))
                    nxt = (j, k_ext, 1)
                    break
        if nxt is None:
            break
        turn, t, d = nxt
    return hops


def path_hops(orders: np.ndarray, interfaces: Sequence[float], a: int, b: int):
    """
    The hops a stored staple path stands for, as a list of ``(a, b, s_ext, e_ext, companion)``.

    Normally the one hop matching its label (a, b), companion False. A
    path labelled 0 -> 1 is an excursion A -> max in [lambda_1, lambda_2)
    -> A, which is also the hop 1 -> 0: that second hop is returned with
    companion True (it has the same MC weight as the first). Returns []
    if the label is not found in the trajectory.
    """
    hops = hop_sequence(orders, interfaces)
    pairs = [(h[0], h[1]) for h in hops]
    if (a, b) == (0, 1) and pairs == [(0, 1), (1, 0)]:
        return [hops[0] + (False,), hops[1] + (True,)]
    return [h + (False,) for h in hops if (h[0], h[1]) == (a, b)][:1]


# --------------------------------------------------------------------------- WHAM
def wham_class(c: np.ndarray, member: np.ndarray, max_iter: int = 10000, tol: float = 1e-12,
               P0: Optional[np.ndarray] = None):
    """
    WHAM for one hop class.

    Parameters
    ----------
    c : (n_hops, n_windows) MC weight of every hop in every window.
    member : (n_hops, n_windows) bool, hop belongs to the window (it lies
        beyond the window's threshold); ``c`` must be zero outside.
    P0 : (n_windows,), optional
        Starting guess for P (e.g. the previous running estimate); NaN
        entries start at 1.

    Returns
    -------
    W : (n_hops,) unbiased hop weights, summing to 1.
    P : (n_windows,) probability of the class to reach each window
        (NaN for windows without samples).
    """
    c = np.asarray(c, dtype=float)
    member = np.asarray(member, dtype=bool)
    n = c.sum(axis=0)
    use = n > 0
    P = np.full(c.shape[1], np.nan)
    if not use.any():
        return np.zeros(len(c)), P
    cu, mu, nu = c[:, use], member[:, use], n[use]
    C = cu.sum(axis=1)
    lnP = np.zeros(use.sum())
    if P0 is not None:
        start = np.asarray(P0, dtype=float)[use]
        ok = np.isfinite(start) & (start > 0)
        lnP[ok] = np.log(start[ok])
    for _ in range(max_iter):
        denom = mu @ (nu * np.exp(-lnP))
        with np.errstate(divide="ignore", invalid="ignore"):
            W = np.where(denom > 0, C / denom, 0.0)
        W /= W.sum()
        Pn = mu.T @ W
        lnP_new = np.log(np.maximum(Pn, 1e-300))
        done = np.max(np.abs(lnP_new - lnP)) < tol
        lnP = lnP_new
        if done:
            break
    P[use] = np.exp(lnP)
    return W, P


# --------------------------------------------------------------------------- MSM
def msm_matrix(p: np.ndarray) -> np.ndarray:
    """iSTAR transition matrix (2N-1 states), same layout as tistools' construct_M_istar."""
    N = len(p)
    NS = 2 * N - 1
    M = np.zeros((NS, NS))
    M[0, 1] = 1.0
    M[1, 0] = p[0, 0]
    M[1, N:] = p[0, 1:]
    M[-1, 0] = 1.0
    M[N:-1, 0] = p[1:-1, 0]
    for i in range(1, N - 1):
        M[1 + i, N - 1 + i:] = p[i, i:]
        M[N - 1 + i, 2:1 + i] = p[i, 1:i]
    return M


def state_of(a: int, direction: int, N: int) -> int:
    """MSM state of a hop start: [0->] = 1, min-turn at a = 1 + a, max-turn at a = N - 1 + a."""
    if a == 0:
        return 1
    return 1 + a if direction > 0 else N - 1 + a


def end_state(b: int, direction: int, N: int) -> int:
    """MSM state a hop ends in: [0-] for A, [B], or the turn state at b heading back."""
    if b == 0:
        return 0
    if b == N - 1:
        return 2 * N - 2
    return state_of(b, -direction, N)


def visits_per_cycle(M: np.ndarray) -> np.ndarray:
    """Expected visits to each state per A -> B event, starting in [0-] (B counted once)."""
    NS = len(M)
    T = np.arange(NS - 1)
    Q = M[np.ix_(T, T)]
    e0 = np.zeros(NS - 1)
    e0[0] = 1.0
    nu = np.linalg.lstsq((np.eye(NS - 1) - Q).T, e0, rcond=None)[0]
    return np.append(nu, 1.0)


def committor_states(M: np.ndarray) -> np.ndarray:
    """Probability to reach [B] before [0-] from every state (0 for [0-], 1 for [B])."""
    NS = len(M)
    T = np.arange(1, NS - 1)
    h = np.zeros(NS)
    h[-1] = 1.0
    A = np.eye(len(T)) - M[np.ix_(T, T)]
    h[T] = np.linalg.lstsq(A, M[T, -1], rcond=None)[0]
    return h


def pcross_absorbing(M: np.ndarray) -> float:
    """P(lambda_{N-1} | lambda_0) of an MSM: committor of [0->]."""
    return float(committor_states(M)[1])


# --------------------------------------------------------------------------- the RPE
class StapleRPE:
    """
    Reweighted path ensemble of a StapleTIS simulation.

    Build it with :func:`staple_rpe`. Main attributes:

    hops : dict of per-hop arrays ('row' into path_data, 'pnr', 'a', 'b',
        'dir', 's', 'e' (frames [s, e) of the hop), 'reach', 'state',
        'end_state', 'W' (class-conditional weight), 'F' (RPE weight per
        A -> B event), 'h' (committor of the end state)); [0-] paths are
        hops with a = -1.
    p, M : transition probabilities (N x N) and MSM (2N-1 states).
    nu : visits per state per A -> B event.
    h_states : committor of each MSM state.
    pcross : P(lambda_B | lambda_A).
    mfpt_frames : sum_X F |seg X|, the A -> B cycle time in frames.
    """

    def __init__(self, interfaces, hops, class_P, p, xi, lm1, info, counts=None, edges=None):
        self.interfaces = np.asarray(interfaces, dtype=float)
        self.N = len(self.interfaces)
        self.hops = hops
        self.class_P = class_P
        self.p = p
        self.xi = xi
        self.lm1 = lm1
        self.info = info
        self.counts = counts
        self.edges = edges
        self.M = msm_matrix(p)
        self.nu = visits_per_cycle(self.M)
        self.h_states = committor_states(self.M)
        self.pcross = float(self.h_states[1])
        st = hops["state"]
        F = np.zeros(len(st))
        ok = st >= 0
        F[ok] = self.nu[st[ok]] * hops["W"][ok]
        z = hops["a"] == -1
        F[z] /= xi
        hops["F"] = F
        hops["h"] = np.where(hops["end_state"] >= 0, self.h_states[np.maximum(hops["end_state"], 0)], 0.0)
        self.mfpt_frames = float(np.sum(F * (hops["e"] - hops["s"])))

    # ---------------------------------------------------------------- crossing probability
    def pcross_curve(self, lambdas) -> np.ndarray:
        """
        Continuous crossing probability P_A(lambda) = P(reach lambda before A | left A).

        Uses the class-conditional hop distributions (binless) and the MSM
        truncated at each lambda.
        """
        H = self.hops
        N = self.N
        intf = self.interfaces
        sel = (H["a"] >= 0) & (H["state"] >= 0)
        d, r, W, st, es = (H[k][sel] for k in ("dir", "reach", "W", "state", "end_state"))
        out = np.zeros(len(np.atleast_1d(lambdas)))
        NS = 2 * N - 1
        for n, lam in enumerate(np.atleast_1d(lambdas)):
            if lam <= intf[0]:
                out[n] = 1.0
                continue
            # states that can occur before lambda is reached: hops absorbed at lambda go to a sink
            hit = (d > 0) & (r >= lam)
            dest = np.where(hit, NS, es)             # index NS = lambda reached
            M = np.bincount(st * (NS + 1) + dest, weights=W,
                            minlength=(NS + 1) ** 2).reshape(NS + 1, NS + 1)
            M[0, 1] = 1.0                            # [0-] -> [0->]
            for i in range(1, N - 1):                # unsampled turn states, as for self.p
                if i < N - 2 and M[1 + i].sum() == 0:
                    M[1 + i, NS] = 1.0               # heading right: on to B, so past lambda
                if M[N - 1 + i].sum() == 0:
                    M[N - 1 + i, 0] = 1.0            # heading left: back to A
            # absorbing: [0-] (returned to A) and lambda; B cannot be reached without lambda <= lambda_B
            T = np.arange(1, NS)
            Q = M[np.ix_(T, T)]
            rhs = M[T, NS]
            hT = np.linalg.lstsq(np.eye(len(T)) - Q, rhs, rcond=None)[0]
            out[n] = hT[0]
        return out

    def class_pcross(self, a: int, direction: int, lambdas) -> np.ndarray:
        """P_s(lambda) of hop class (a, direction): reach beyond lambda (right) or below it (left)."""
        H = self.hops
        m = (H["a"] == a) & (H["dir"] == direction) & (H["state"] >= 0)
        r, W = H["reach"][m], H["W"][m]
        lam = np.atleast_1d(lambdas)
        if direction > 0:
            return np.array([W[r >= x].sum() for x in lam])
        return np.array([W[r <= x].sum() for x in lam])

    # ---------------------------------------------------------------- phase points
    def iter_frames(self, source: OrderSource, cols=(0,), cv=None):
        """
        Yield ``(values, F, h)`` per hop with a nonzero weight.

        values are the per-frame CVs of the hop's frames [s, e): the
        order.txt columns ``cols`` (0 = order parameter, time column
        already dropped) or ``cv(order_array)`` if given.
        """
        H = self.hops
        idx = np.flatnonzero(H["F"] > 0)
        by_pnr = {}
        for i in idx:
            by_pnr.setdefault(int(H["pnr"][i]), []).append(i)
        for pnr, rows in by_pnr.items():
            order = source.get(pnr)
            if order is None:
                continue
            if cv is None and max(cols) >= order.shape[1]:
                raise ValueError(f"order.txt of path {pnr} has {order.shape[1]} order parameter column(s) "
                                 f"(after the time column); column index {max(cols)} requested")
            vals = cv(order) if cv is not None else order[:, list(cols)]
            vals = np.asarray(vals)
            if vals.ndim == 1:
                vals = vals[:, None]
            for i in rows:
                yield vals[H["s"][i]:H["e"][i]], H["F"][i], H["h"][i]

    def histogram(self, source: OrderSource, bins, cols=(0,), cv=None, range=None) -> Dict:
        """
        Reweighted phase-point histograms in one or two CVs.

        Returns a dict with 'edges', 'centers', 'rho' (time density of
        trajectories last in A, frames per A -> B event per unit CV),
        'F' = -ln(rho / max rho) (conditional free energy, kT),
        'committor' (conditional committor, NaN in empty bins) and
        'rho_AB' (density on trajectories from A that next reach B).
        """
        samples, weights, hw = [], [], []
        for v, F, h in self.iter_frames(source, cols=cols, cv=cv):
            samples.append(v)
            weights.append(np.full(len(v), F))
            hw.append(np.full(len(v), F * h))
        X = np.concatenate(samples)
        w = np.concatenate(weights)
        wh = np.concatenate(hw)
        dim = X.shape[1]
        if dim == 1:
            H, edges = np.histogram(X[:, 0], bins=bins, range=range, weights=w)
            Hh, _ = np.histogram(X[:, 0], bins=edges, weights=wh)
            edges = [edges]
        else:
            H, edges = np.histogramdd(X, bins=bins, range=range, weights=w)
            Hh, _ = np.histogramdd(X, bins=edges, weights=wh)
        vol = np.ones_like(H)
        for k, e in enumerate(edges):
            shape = [1] * dim
            shape[k] = -1
            vol = vol * np.diff(e).reshape(shape)
        rho = H / vol
        with np.errstate(divide="ignore", invalid="ignore"):
            F = -np.log(rho / rho.max())
            comm = np.where(H > 0, Hh / H, np.nan)
        centers = [0.5 * (e[1:] + e[:-1]) for e in edges]
        return {"edges": edges if dim > 1 else edges[0], "centers": centers if dim > 1 else centers[0],
                "rho": rho, "F": F, "committor": comm, "rho_AB": Hh / vol,
                "total_weight": float(w.sum())}

    def profile(self) -> Dict:
        """
        Order-parameter profiles from the per-hop bin counts of :func:`extract_hops`
        (``edges``), without rereading the trajectories.

        Returns a dict with 'edges', 'centers', 'rho' (frames per A -> B
        event per unit lambda), 'prob' (rho normalised over the binned
        range, so ``-ln prob`` is the conditional free energy up to a
        constant), 'F' (= -ln(rho / max rho), kT) and 'committor'.
        """
        if self.counts is None:
            raise ValueError("no per-hop bin counts: pass edges to extract_hops")
        H = self.hops
        n = len(H["F"])
        cnt = self.counts[:n]
        dx = np.diff(self.edges)
        w = H["F"] @ cnt
        wh = (H["F"] * H["h"]) @ cnt
        rho = w / dx
        with np.errstate(divide="ignore", invalid="ignore"):
            prob = rho / np.sum(w)
            F = -np.log(rho / rho.max())
            comm = np.where(w > 0, wh / w, np.nan)
        return {"edges": self.edges, "centers": 0.5 * (self.edges[1:] + self.edges[:-1]),
                "rho": rho, "prob": prob, "F": F, "committor": comm}

    # ---------------------------------------------------------------- output
    def save_weights(self, fname: str):
        """Write one line per hop: pnr a b first_frame last_frame+1 W F committor."""
        H = self.hops
        np.savetxt(fname, np.c_[H["pnr"], H["a"], H["b"], H["s"], H["e"], H["W"], H["F"], H["h"]],
                   fmt=["%10d", "%4d", "%4d", "%8d", "%8d", "%16.8e", "%16.8e", "%12.6f"],
                   header=("staple RPE weights (F = weight per A->B event; frames [s, e) of the path)\n"
                           "pnr a b s e W_class F committor"))

    def summary(self) -> str:
        lines = [f"staple RPE: {len(self.hops['a'])} hops, N = {self.N} interfaces",
                 f"  P(lambda_B | lambda_A) = {self.pcross:.6e}",
                 f"  A -> B cycle (MFPT_AB) = {self.mfpt_frames:.6g} frames, xi = {self.xi:.4g}"]
        for k, v in self.info.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


# hop status per path (cached ones: OK, NOLABEL)
_OK, _NOLABEL, _MISSING, _LABEL10, _ZERO = 0, 1, 2, 3, 4
_HOP_KEYS = ("a", "b", "s", "e", "reach", "companion")


def _hops_of_path(o: np.ndarray, intf: np.ndarray, a_lab: int, b_lab: int, edges):
    """(status, [(a, b, s, e, reach, companion, counts), ...]) of one path."""
    o = np.asarray(o, dtype=float)
    o = o[:, 0] if o.ndim > 1 else o
    nb = 0 if edges is None else len(edges) - 1

    def hist(s, e):
        return np.histogram(o[s:e], bins=edges)[0] if nb else np.zeros(0)

    if a_lab == -1:
        # interior frames; the last one is the first frame of the next hop when the path leaves A
        e = max(len(o) - 2 if o[-1] > intf[0] else len(o) - 1, 1)
        return _OK, [(-1, 0, 1, e, np.nan, False, hist(1, e))]
    found = path_hops(o, intf, a_lab, b_lab)
    if not found:
        return _NOLABEL, []
    out = []
    for a, b, s, e, comp in found:
        seg = o[s:e + 1]
        right = b > a or (a == b == 0)
        out.append((a, b, s, e, seg.max() if right else seg.min(), comp, hist(s, e)))
    return _OK, out


def extract_hops(weight_results: Dict, load_dir=None, h5_file=None, orders: Optional[Dict] = None,
                 edges=None, cache_file=None, recompute: bool = False,
                 progress_factory=None) -> Dict:
    """
    Hops of every path (the expensive, trajectory-reading part of the RPE).

    Parameters
    ----------
    weight_results : dict
        From :func:`inftools.istar.reading.calculate_infretis_weights`.
    load_dir, h5_file, orders
        Where the order parameters come from (see :func:`staple_rpe`).
    edges : array, optional
        Bin edges in the order parameter; the frames of every hop are
        binned so :meth:`StapleRPE.profile` needs no second pass.
    cache_file : path, optional
        ``.npz`` cache of the hops by path number; only paths missing from
        it are read, so reruns on a growing simulation only read the new
        paths. Discarded when the interfaces or edges changed.
    progress_factory : callable, optional
        ``progress_factory(pnrs_to_read)`` returns a ``progress(step)``
        callback.

    Returns
    -------
    dict of per-hop arrays ('row', 'pnr', 'a', 'b', 's', 'e', 'reach',
    'companion', 'dir', 'state', 'end_state', 'member' (hop in window e),
    'counts' (n_hops, n_bins) or None), sorted by row, plus 'edges' and
    'stats' (number of paths per status and how many were read).
    """
    D = weight_results["path_data"]
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    N = len(intf)
    pnrs = np.asarray(D["pnr"]).ravel().astype(np.int64)
    a_lab = np.asarray(D["start_intf"]).astype(int)
    b_lab = np.asarray(D["end_intf"]).astype(int)
    wk, _ = path_ensemble_weights(D)
    edges = None if edges is None else np.asarray(edges, dtype=float)
    nb = 0 if edges is None else len(edges) - 1

    cache = {}
    if cache_file is not None and not recompute and Path(cache_file).exists():
        try:
            c = np.load(cache_file)
            c_edges = c["edges"]
            same = (np.allclose(c["interfaces"], intf) and len(c_edges) == (0 if edges is None else len(edges))
                    and (edges is None or np.allclose(c_edges, edges)))
            if same:
                hop_start = np.searchsorted(c["hop_pnr"], c["path_pnr"], side="left")
                hop_end = np.searchsorted(c["hop_pnr"], c["path_pnr"], side="right")
                cols = [c[k] for k in _HOP_KEYS] + [c["counts"]]
                for pn, st, i0, i1 in zip(c["path_pnr"], c["path_status"], hop_start, hop_end):
                    cache[int(pn)] = (int(st), [tuple(col[i] for col in cols) for i in range(i0, i1)])
        except Exception:
            cache = {}

    status = np.full(len(pnrs), _ZERO)
    per_row = [None] * len(pnrs)
    todo = []
    n_cached = 0
    for n, pn in enumerate(pnrs):
        if not np.any(wk[n] != 0):
            continue
        if (a_lab[n], b_lab[n]) == (1, 0):
            status[n] = _LABEL10
            continue
        hit = cache.get(int(pn))
        if hit is None:
            todo.append(n)
        else:
            status[n], per_row[n] = hit
            n_cached += 1

    source = None
    get = orders.get if orders is not None else None
    if todo and orders is None:
        source = OrderSource(load_dir=load_dir, h5_file=h5_file)
        get = source.get
    progress = progress_factory(pnrs[todo]) if (progress_factory and todo) else None
    try:
        for step, n in enumerate(todo):
            order = get(int(pnrs[n]))
            if order is None:
                status[n], per_row[n] = _MISSING, None
            else:
                status[n], per_row[n] = _hops_of_path(order, intf, a_lab[n], b_lab[n], edges)
                cache[int(pnrs[n])] = (status[n], per_row[n])
            if progress is not None:
                progress(step)
    finally:
        if source is not None:
            source.close()

    if cache_file is not None and todo:
        keys = sorted(cache)
        hop_rows = [(pn, h) for pn in keys for h in cache[pn][1]]
        arrays = {k: np.array([h[j] for _, h in hop_rows]) for j, k in enumerate(_HOP_KEYS)}
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, path_pnr=np.array(keys, dtype=np.int64),
                 path_status=np.array([cache[pn][0] for pn in keys], dtype=int),
                 hop_pnr=np.array([pn for pn, _ in hop_rows], dtype=np.int64),
                 counts=np.array([h[6] for _, h in hop_rows], dtype=float).reshape(len(hop_rows), nb),
                 interfaces=intf, edges=np.zeros(0) if edges is None else edges, **arrays)

    rows = [(n, h) for n in range(len(pnrs)) if per_row[n] for h in per_row[n]]
    H = {"row": np.array([n for n, _ in rows], dtype=int)}
    H["pnr"] = pnrs[H["row"]]
    for j, k in enumerate(_HOP_KEYS):
        dtype = {"reach": float, "companion": bool}.get(k, int)
        H[k] = np.array([h[j] for _, h in rows], dtype=dtype)
    H["counts"] = (np.array([h[6] for _, h in rows], dtype=float).reshape(len(rows), nb)
                   if edges is not None else None)

    a, b = H["a"], H["b"]
    direction = np.where((b > a) | ((a == 0) & (b == 0)), 1, -1)
    direction[a == -1] = 0
    H["dir"] = direction
    # MSM start / end states; hops from B and from the min-turn at N-2 (only reachable via B) get none
    state = np.full(len(a), -1)
    endst = np.full(len(a), -1)
    for i in range(len(a)):
        if a[i] == -1:
            state[i], endst[i] = 0, 0          # frames in A: committor 0
        elif not (a[i] == N - 1 or (a[i] == N - 2 and direction[i] > 0)):
            state[i] = state_of(a[i], direction[i], N)
            endst[i] = end_state(b[i], direction[i], N)
    H["state"], H["end_state"] = state, endst
    # window e = ensemble e + 1 holds a hop iff min(a, b) <= e <= max(a, b)
    e_idx = np.arange(N - 1)
    H["member"] = ((e_idx[None, :] >= np.minimum(a, b)[:, None])
                   & (e_idx[None, :] <= np.maximum(a, b)[:, None]))
    H["edges"] = edges
    H["stats"] = {"read": len(todo), "cached": n_cached,
                  "missing": int(np.sum(status == _MISSING)), "nolabel": int(np.sum(status == _NOLABEL)),
                  "label10": int(np.sum(status == _LABEL10))}
    return H


def solve_rpe(weight_results: Dict, hops: Dict, n_rows: Optional[int] = None,
              xi: Optional[float] = None, init: Optional["StapleRPE"] = None) -> StapleRPE:
    """
    RPE of the first ``n_rows`` paths from the hops of :func:`extract_hops`.

    Cheap compared to the extraction, so running estimates call it once per
    prefix. ``xi`` is the lm1 correction of the prefix (default: from the
    prefix when the simulation has lm1, else 1); ``init``, an RPE of a
    shorter prefix, warm-starts WHAM.
    """
    D = weight_results["path_data"]
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    N = len(intf)
    n_paths = len(np.asarray(D["pnr"]).ravel())
    n_rows = n_paths if n_rows is None else int(n_rows)
    lm1 = weight_results.get("lm1")
    # the weights of a prefix are normalised over the prefix
    wk, _ = path_ensemble_weights({"path_f": np.asarray(D["path_f"])[:n_rows],
                                   "path_w": np.asarray(D["path_w"])[:n_rows]})
    if xi is None:
        xi = float(compute_xi_running(D)[n_rows - 1]) if lm1 is not None else 1.0

    m = int(np.searchsorted(hops["row"], n_rows))      # hops are sorted by row
    H = {k: hops[k][:m] for k in ("row", "pnr", "a", "b", "s", "e", "reach", "companion",
                                  "dir", "state", "end_state")}
    a, b, comp, direction, state = H["a"], H["b"], H["companion"], H["dir"], H["state"]
    member = hops["member"][:m]
    wh = wk[H["row"]][:, 1:]
    c = wh * member
    real = (a >= 0) & ~comp
    sampled = real & (state > 0)
    n_outside = float(np.sum(wh[sampled] * ~member[sampled]))

    W = np.zeros(len(a))
    class_P = {}
    p = np.zeros((N, N))
    for s_key in sorted(set(zip(a[sampled].tolist(), direction[sampled].tolist()))):
        msk = sampled & (a == s_key[0]) & (direction == s_key[1])
        P0 = None if init is None else init.class_P.get(s_key)
        Wc, Pc = wham_class(c[msk], member[msk], P0=P0)
        W[msk] = Wc
        class_P[s_key] = Pc
        np.add.at(p[s_key[0]], b[msk], Wc)
    if comp.any():
        # the 1 -> 0 half of an excursion labelled 0 -> 1: the 0 -> 1 hops ending at 1, renormalised
        parent = np.flatnonzero(~comp[:-1] & comp[1:])
        Wp = W[parent]
        W[parent + 1] = Wp / Wp.sum() if Wp.sum() > 0 else 0.0
        p[1, :1] = 1.0
    z = state == 0
    w0 = wk[H["row"][z], 0]
    W[z] = w0 / w0.sum() if w0.sum() > 0 else 0.0
    H["W"] = W
    for i in range(1, N - 1):                   # unsampled turn states: as tistools' q (to B / to A)
        if i < N - 2 and p[i, i + 1:].sum() == 0:
            p[i, N - 1] = 1.0
        if p[i, :i].sum() == 0:
            p[i, 0] = 1.0

    st = hops["stats"]
    info = {"paths without order parameters": st["missing"],
            "paths whose label is not in the trajectory": st["nolabel"],
            "paths labelled 1 -> 0 (weighted via their 0 -> 1 twin)": st["label10"],
            "MC weight outside the hop's windows (dropped)": n_outside}
    counts = None if hops.get("counts") is None else hops["counts"][:m]
    return StapleRPE(intf, H, class_P, p, xi, lm1, info, counts=counts, edges=hops.get("edges"))


def staple_rpe(weight_results: Dict, load_dir=None, h5_file=None, orders: Optional[Dict] = None,
               verbose: bool = False, edges=None) -> StapleRPE:
    """
    Reweighted path ensemble of a StapleTIS simulation.

    Parameters
    ----------
    weight_results : dict
        From :func:`inftools.istar.reading.calculate_infretis_weights`.
    load_dir, h5_file : str, optional
        Where the order parameters are read from (see
        :class:`~inftools.istar.reading.OrderSource`).
    orders : dict, optional
        ``{pnr: (n_frames, n_op)}`` already in memory, used instead.
    edges : array, optional
        Bin edges for :meth:`StapleRPE.profile`.

    Returns
    -------
    StapleRPE

    Notes
    -----
    Hop classes follow the path labels (ptype), as the iSTAR weight
    matrices do. A path labelled 1 -> 0 is an excursion A -> lambda_1.. -> A
    that the [0*] ensemble also holds labelled 0 -> 1; counting it in
    class [0->] as well biases P(lambda_1 | lambda_0) upwards (checked
    against the exact value on the overdamped two-bump system), so such
    paths get no weight, and the 1 -> 0 half of every path labelled 0 -> 1
    is weighted like its 0 -> 1 half.

    This is :func:`extract_hops` followed by :func:`solve_rpe`; call those
    directly for running estimates.
    """
    hops = extract_hops(weight_results, load_dir=load_dir, h5_file=h5_file, orders=orders, edges=edges)
    lm1 = weight_results.get("lm1")
    xi = compute_xi(weight_results["path_data"]) if lm1 is not None else 1.0
    rpe = solve_rpe(weight_results, hops, xi=xi)
    if verbose:
        print(rpe.summary())
    return rpe


# --------------------------------------------------------------------------- running estimates
RPE_RATE_LABELS = ("Pcross", "MFPT_AB", "Rate", "Flux")


def running_rpe(weight_results: Dict, hops: Dict, rows, lambdas=None,
                xi_running: Optional[np.ndarray] = None, time_fac: float = 1.0,
                progress=None) -> Dict[str, np.ndarray]:
    """
    RPE (WHAM) estimates for every prefix size in ``rows``, for block errors.

    Parameters
    ----------
    hops : dict
        From :func:`extract_hops` (with ``edges`` for the profiles).
    rows : array of int
        Prefix sizes (e.g. :func:`inftools.istar.running.snapshot_rows`).
    lambdas : array, optional
        Where to evaluate the continuous P_A(lambda).
    xi_running : array, optional
        lm1 correction per prefix (``compute_xi_running``); default 1.
    time_fac : float
        Time per frame for MFPT, rate and flux.
    progress : callable, optional
        Called with the snapshot index after every snapshot.

    Returns
    -------
    dict with 'cycles' (n,), 'pcross' (n, N) = P_A(lambda_i),
    'rates' (n, 4) = RPE_RATE_LABELS, 'pcurve' (n, len(lambdas)) and, with
    edges, 'prob' (n, n_bins) normalised density and 'committor' (n, n_bins).
    """
    rows = np.asarray(rows, dtype=np.intp)
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    lambdas = np.zeros(0) if lambdas is None else np.asarray(lambdas, dtype=float)
    nb = 0 if hops.get("edges") is None else len(hops["edges"]) - 1
    n = len(rows)
    out = {"cycles": rows.copy(),
           "pcross": np.full((n, len(intf)), np.nan),
           "rates": np.full((n, len(RPE_RATE_LABELS)), np.nan),
           "pcurve": np.full((n, len(lambdas)), np.nan),
           "prob": np.full((n, nb), np.nan),
           "committor": np.full((n, nb), np.nan)}
    prev = None
    for i, n_rows in enumerate(rows):
        xi = 1.0 if xi_running is None else float(xi_running[n_rows - 1])
        try:
            with np.errstate(all="ignore"):
                r = solve_rpe(weight_results, hops, n_rows=int(n_rows), xi=xi, init=prev)
        except (np.linalg.LinAlgError, ValueError):
            r = None
        if r is not None and np.isfinite(xi) and xi > 0:
            prev = r
            pc = r.pcross_curve(np.concatenate([intf, lambdas]))
            out["pcross"][i] = pc[:len(intf)]
            out["pcurve"][i] = pc[len(intf):]
            mfpt = np.float64(r.mfpt_frames * time_fac)
            with np.errstate(divide="ignore", invalid="ignore"):
                # no path has reached B yet: P = 0, MFPT infinite -> NaN, dropped from the block errors
                rate = np.where(np.isfinite(mfpt) & (mfpt > 0) & (r.pcross > 0), 1.0 / mfpt, np.nan)
                out["rates"][i] = [r.pcross, mfpt if r.pcross > 0 else np.nan, rate, rate / r.pcross]
            if nb:
                with np.errstate(all="ignore"):
                    prof = r.profile()
                out["prob"][i] = prof["prob"]
                out["committor"][i] = prof["committor"]
        if progress is not None:
            progress(i)
    return out
