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

5. *B side and equilibrium.* The same construction on the mirrored
   simulation (lambda -> -lambda, :func:`mirror_weight_results`) gives
   the B-conditional RPE: hops leaving B, the same interior turn classes,
   absorbed at A. Two things have no mirror image: [0-] (nothing samples
   the inside of B) and [0+] (nothing samples the exits from B that return
   before lambda_{N-2}; the last window only holds paths crossing its
   middle interface lambda_{N-2}). So the B side is conditional on
   reaching lambda_{N-2}: it gives P_B(lambda | lambda_{N-2}) and, per
   B -> A event, the density below lambda_{N-2} and the complete B -> A
   transition-path density. Since A -> B and B -> A events alternate in
   equilibrium and both RPEs are per event, ``rho_eq = rho_A + rho_B``
   is the equilibrium density below lambda_{N-2} (no flux or dwell time
   needed), with equilibrium committor ``sum F q / sum F`` over both
   sides; :func:`equilibrium_profile`. Rates from B, the equilibrium
   constant and anything inside B need the time in B, which is not
   sampled. For time-reversible dynamics the A -> B and B -> A
   transition-path densities (``sum F h`` per bin) must agree: a check of
   convergence and of the memory loss at turns that RETIS has no analogue
   of within one simulation. On the B side infretis stores the excursion
   B -> (lambda_{N-3}, lambda_{N-2}] -> B labelled either way round with
   equal frequency, so both labels are used there.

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
    "turn_scan", "hop_sequence", "path_hops", "wham_class", "msm_matrix", "absorbing_solve",
    "StapleRPE", "extract_hops", "solve_rpe", "staple_rpe", "running_rpe",
    "mirror_weight_results", "equilibrium_profile", "equilibrium_histogram", "RPE_RATE_LABELS", "RPE_B_LABELS",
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


def absorbing_solve(M: np.ndarray, T, rhs) -> np.ndarray:
    """
    Solve ``(I - M[T, T]) x = rhs`` for a Markov chain with transient states T.

    M is (sub)stochastic with non-negative entries; the mass that leaves T
    is absorbed. ``rhs`` (len(T),) or (len(T), m) must be non-negative.
    Gaussian elimination in the GTH (Grassmann-Taksar-Heyman) form: every
    pivot ``1 - Q_kk`` is formed as the sum of the outflows of k, so no
    subtraction ever happens and the solution keeps full relative accuracy
    however small it is. A plain ``solve`` loses everything once the result
    drops below ~1e-13 of its largest entry (condition number ~ 1 / P_cross):
    crossing probabilities of 1e-16 and below came out as round-off, and
    the visit numbers (~1 / P_cross) with them.
    States without any outflow are treated as absorbing.
    """
    M = np.asarray(M, dtype=float)
    T = np.asarray(T, dtype=int)
    Q = M[np.ix_(T, T)].copy()
    out = np.ones(len(M), bool)
    out[T] = False
    # Only the explicit flows out of T are absorbed. A row deficit 1 - sum(M[k]) must NOT be: rows of a
    # normalised M miss 1 by round-off (~1e-16), and absorbing that leaks more than P_cross ~ 1e-17 itself
    # (visits per event ~ 1 / P were 137x too small, so MFPT, flux, rho_A and TPT_AB with them).
    e = M[np.ix_(T, np.flatnonzero(out))].sum(axis=1) if out.any() else np.zeros(len(T))
    diag = np.diag(Q).copy()
    dead = (e + Q.sum(axis=1) - diag) <= 0
    e[dead] = 1.0                                        # no outflow at all: absorbed
    Q[dead] = 0.0
    B = np.array(rhs, dtype=float, copy=True)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    n = len(T)
    d = np.zeros(n)
    for k in range(n):
        d[k] = e[k] + Q[k, k + 1:].sum()                 # = 1 - Q_kk without subtraction
        if k + 1 < n:
            f = Q[k + 1:, k] / d[k]
            Q[k + 1:, k + 1:] += np.outer(f, Q[k, k + 1:])
            e[k + 1:] += f * e[k]
            B[k + 1:] += np.outer(f, B[k])
            Q[k + 1:, k] = 0.0
    X = np.zeros_like(B)
    for k in range(n - 1, -1, -1):
        X[k] = (B[k] + Q[k, k + 1:] @ X[k + 1:]) / d[k]
    return X[:, 0] if vec else X


def visits_per_cycle(M: np.ndarray) -> np.ndarray:
    """Expected visits to each state per A -> B event, starting in [0-] (B counted once)."""
    NS = len(M)
    T = np.arange(NS - 1)
    G = absorbing_solve(M, T, np.eye(NS - 1))           # fundamental matrix, B absorbing
    return np.append(G[0], 1.0)


def committor_states(M: np.ndarray) -> np.ndarray:
    """Probability to reach [B] before [0-] from every state (0 for [0-], 1 for [B])."""
    NS = len(M)
    T = np.arange(1, NS - 1)
    h = np.zeros(NS)
    h[-1] = 1.0
    h[T] = absorbing_solve(M, T, M[T, -1])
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

    def __init__(self, interfaces, hops, class_P, p, xi, lm1, info, counts=None, edges=None, side="A"):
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
        self.side = side
        self._sign = 1.0 if side == "A" else -1.0      # lambda -> internal (mirrored for B)
        self.M = msm_matrix(p)
        self.h_states = committor_states(self.M)
        self.pcross = float(self.h_states[1])
        if not self.pcross > 1e-300:
            # the far state is never reached (e.g. early in a run): no cycle, no weights
            self.nu = np.full(len(self.M), np.nan)
        else:
            self.nu = visits_per_cycle(self.M)
        st = hops["state"]
        F = np.zeros(len(st))
        ok = st >= 0
        F[ok] = self.nu[st[ok]] * hops["W"][ok]
        z = hops["a"] == -1
        F[z] /= xi
        hops["F"] = F
        hops["h"] = np.where(hops["end_state"] >= 0, self.h_states[np.maximum(hops["end_state"], 0)], 0.0)
        # committor to (original) B; h is the probability to reach the far state of this side
        hops["q"] = hops["h"] if side == "A" else 1.0 - hops["h"]
        self.mfpt_frames = float(np.sum(F * (hops["e"] - hops["s"])))
        self.tp_frames = float(np.sum(F * hops["h"] * (hops["e"] - hops["s"])))

    # ---------------------------------------------------------------- crossing probability
    def pcross_curve(self, lambdas) -> np.ndarray:
        """
        Continuous crossing probability P_A(lambda) = P(reach lambda before A | left A).

        Side B: P_B(lambda | lambda_{N-2}) = P(reach lambda before B | left B
        and reached lambda_{N-2}); exits from B that return earlier are not
        sampled by any ensemble.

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
        for n, lam in enumerate(self._sign * np.atleast_1d(np.asarray(lambdas, dtype=float))):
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
            out[n] = absorbing_solve(M, T, M[T, NS])[0]
        return out

    def hop_times(self) -> Dict:
        """
        Mean hop durations (frames), the path lengths of the semi-Markov MSM.

        A hop runs from turn extremum to turn extremum, and the hops tile the
        trajectory, so these need no tau1 / tau2 balancing. Within one
        transition cell (a, b) every window holds the same hops, so the WHAM
        weights are the pooled MC weights rescaled and 'tau_cell' is the
        plain MC-weighted mean hop length of the cell; WHAM matters for the
        weights between cells (p, nu), not within them.

        Returns 'tau_cell' (N x N, original interface numbering; NaN for
        cells without hops), 'p_cell' (the matching transition
        probabilities), 'tau_state' (mean time spent per visit to each MSM
        state, [0-] divided by xi), with ``sum(nu * tau_state) =
        mfpt_frames``, and 'lengths' (every hop's duration e - s).
        """
        H = self.hops
        L = (H["e"] - H["s"]).astype(float)
        a = H.get("a_orig", H["a"])
        b = H.get("b_orig", H["b"])
        N, NS = self.N, len(self.nu)
        tau_state = np.zeros(NS)
        for st in range(NS):
            m = H["state"] == st
            tau_state[st] = np.sum(H["W"][m] * L[m])
        tau_state[0] /= self.xi
        tau_cell = np.full((N, N), np.nan)
        p_cell = np.zeros((N, N))
        ok = H["state"] > 0
        for i in range(N):
            for j in range(N):
                m = ok & (a == i) & (b == j)
                if m.any() and H["W"][m].sum() > 0:
                    tau_cell[i, j] = np.sum(H["W"][m] * L[m]) / H["W"][m].sum()
                    p_cell[i, j] = H["W"][m].sum()
        return {"tau_cell": tau_cell, "p_cell": p_cell, "tau_state": tau_state, "lengths": L}

    def _semi_markov(self):
        """Hops as (state, weight, duration, next state); unsampled states follow M with duration 0."""
        H = self.hops
        use = (H["state"] >= 0) & (H["W"] > 0)
        st = H["state"][use]
        W = H["W"][use].astype(float)
        L = (H["e"] - H["s"])[use].astype(float)
        nxt = np.where(st == 0, 1, H["end_state"][use])       # [0-] -> [0->]
        L = np.where(st == 0, L / self.xi, L)
        NS = len(self.M)
        have = np.bincount(st, weights=W, minlength=NS) > 0
        extra = [(i, j, self.M[i, j]) for i in range(NS - 1) if not have[i]
                 for j in np.flatnonzero(self.M[i] > 0)]
        if extra:
            ei, ej, ew = map(np.asarray, zip(*extra))
            st, W, L, nxt = (np.r_[st, ei.astype(int)], np.r_[W, ew], np.r_[L, np.zeros(len(ei))],
                             np.r_[nxt, ej.astype(int)])
        return st, W, L, nxt

    def fpt(self, n_samples: int = 0, start: Optional[int] = None, seed: Optional[int] = None) -> Dict:
        """
        First-passage time to the far state in the semi-Markov MSM (frames).

        Each step draws a whole hop of the current state with its WHAM weight
        W_s, so its duration and its destination come together; only the
        memory loss at turns is assumed. Side A starts in [0-] (just entered
        A), so the mean is ``mfpt_frames``; side B starts on leaving B (and
        reaching lambda_{N-2}) and excludes the time in B.

        Returns 'mean', 'var', 'std', 'cv' (std / mean, 1 for a Poisson
        process) from the exact first and second moments, and with
        n_samples > 0 'samples' drawn by walking the chain.
        """
        st, W, L, nxt = self._semi_markov()
        NS = len(self.M)
        start = (0 if self.side == "A" else 1) if start is None else int(start)
        T = NS - 1                                  # transient states 0 .. NS-2, far state NS-1
        P = np.zeros((NS, NS))
        np.add.at(P, (st, nxt), W)
        C = np.zeros((NS, NS))
        np.add.at(C, (st, nxt), W * L)
        a1 = np.bincount(st, weights=W * L, minlength=NS)
        a2 = np.bincount(st, weights=W * L * L, minlength=NS)
        Ts = np.arange(T)
        m1 = absorbing_solve(P, Ts, a1[:T])
        m2 = absorbing_solve(P, Ts, a2[:T] + 2 * C[:T, :T] @ m1)
        mean, second = m1[start], m2[start]
        var = max(second - mean ** 2, 0.0)
        out = {"mean": float(mean), "var": float(var), "std": float(np.sqrt(var)),
               "cv": float(np.sqrt(var) / mean) if mean > 0 else np.nan}
        if n_samples > 0:
            rng = np.random.default_rng(seed)
            order = np.lexsort((np.arange(len(st)), st))
            st, W, L, nxt = st[order], W[order], L[order], nxt[order]
            tot = np.bincount(st, weights=W, minlength=NS)
            cum = np.zeros(len(st))
            for s_ in np.unique(st):
                m = st == s_
                cum[m] = np.cumsum(W[m]) / tot[s_]
            key = st + np.minimum(cum, 1.0)          # sorted: state + cumulative weight in (0, 1]
            state = np.full(n_samples, start)
            t = np.zeros(n_samples)
            active = np.flatnonzero(state != T)
            while active.size:
                k = np.searchsorted(key, state[active] + rng.random(active.size) * (1 - 1e-12) + 1e-15)
                t[active] += L[k]
                state[active] = nxt[k]
                active = active[state[active] != T]
            out["samples"] = t
        return out

    def class_pcross(self, a: int, direction: int, lambdas) -> np.ndarray:
        """P_s(lambda) of hop class (a, direction): reach beyond lambda (right) or below it (left)."""
        H = self.hops
        m = (H["a"] == a) & (H["dir"] == direction) & (H["state"] >= 0)
        r, W = H["reach"][m], H["W"][m]
        lam = self._sign * np.atleast_1d(np.asarray(lambdas, dtype=float))
        if direction > 0:
            return np.array([W[r >= x].sum() for x in lam])
        return np.array([W[r <= x].sum() for x in lam])

    # ---------------------------------------------------------------- phase points
    def iter_frames(self, source: OrderSource, cols=(0,), cv=None, lam_max: Optional[float] = None):
        """
        Yield ``(values, F, h)`` per hop with a nonzero weight (h: probability
        to reach the far state of this side, B for side A, A for side B).

        values are the per-frame CVs of the hop's frames [s, e): the
        order.txt columns ``cols`` (0 = order parameter, time column
        already dropped) or ``cv(order_array)`` if given. With ``lam_max``
        only the frames with order parameter <= lam_max are kept.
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
            keep = None if lam_max is None else np.asarray(order)[:, 0] <= lam_max
            for i in rows:
                v = vals[H["s"][i]:H["e"][i]]
                if keep is not None:
                    v = v[keep[H["s"][i]:H["e"][i]]]
                yield v, H["F"][i], H["h"][i]

    def histogram(self, source: OrderSource, bins, cols=(0,), cv=None, range=None,
                  lam_max: Optional[float] = None) -> Dict:
        """
        Reweighted phase-point histograms in one or two CVs.

        Returns a dict with 'edges', 'centers', 'rho' (time density of
        trajectories last in A (side B: last in B), frames per transition
        event per unit CV), 'F' = -ln(rho / max rho) (conditional free
        energy, kT), 'committor' (to B, NaN in empty bins) and
        'rho_reactive' (density on the transition paths of this side,
        A -> B or B -> A; side A also as 'rho_AB').
        """
        samples, weights, hw = [], [], []
        for v, F, h in self.iter_frames(source, cols=cols, cv=cv, lam_max=lam_max):
            samples.append(v)
            weights.append(np.full(len(v), F))
            hw.append(np.full(len(v), F * h))
        if not samples:
            raise ValueError("no weighted frames to histogram (no order parameters found?)")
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
        if self.side == "B":
            comm = 1.0 - comm
        centers = [0.5 * (e[1:] + e[:-1]) for e in edges]
        out = {"edges": edges if dim > 1 else edges[0], "centers": centers if dim > 1 else centers[0],
               "rho": rho, "F": F, "committor": comm, "rho_reactive": Hh / vol,
               "total_weight": float(w.sum())}
        if self.side == "A":
            out["rho_AB"] = out["rho_reactive"]
        return out

    def profile(self) -> Dict:
        """
        Order-parameter profiles from the per-hop bin counts of :func:`extract_hops`
        (``edges``), without rereading the trajectories.

        Returns a dict with 'edges', 'centers', 'rho' (frames per
        transition event per unit lambda), 'prob' (rho normalised over the
        binned range, so ``-ln prob`` is the conditional free energy up to
        a constant), 'F' (= -ln(rho / max rho), kT), 'committor' (to B) and
        'rho_reactive' (transition-path density of this side per event).
        """
        if self.counts is None:
            raise ValueError("no per-hop bin counts: pass edges to extract_hops")
        H = self.hops
        n = len(H["F"])
        cnt = self.counts[:n]
        dx = np.diff(self.edges)
        w = H["F"] @ cnt
        wh = (H["F"] * H["h"]) @ cnt
        wq = (H["F"] * H["q"]) @ cnt
        rho = w / dx
        with np.errstate(divide="ignore", invalid="ignore"):
            prob = rho / np.sum(w)
            F = -np.log(rho / rho.max())
            comm = np.where(w > 0, wq / w, np.nan)
        return {"edges": self.edges, "centers": 0.5 * (self.edges[1:] + self.edges[:-1]),
                "rho": rho, "prob": prob, "F": F, "committor": comm, "rho_reactive": wh / dx,
                "w": w, "wq": wq}

    # ---------------------------------------------------------------- output
    def save_weights(self, fname: str):
        """Write one line per hop: pnr a b first_frame last_frame+1 W F committor."""
        H = self.hops
        a, b = H.get("a_orig", H["a"]), H.get("b_orig", H["b"])
        what = "A -> B" if self.side == "A" else "B -> A"
        q = np.where(H["state"] >= 0, H["q"], np.nan)      # hops that cannot occur on this side
        np.savetxt(fname, np.c_[H["pnr"], a, b, H["s"], H["e"], H["W"], H["F"], q],
                   fmt=["%10d", "%4d", "%4d", "%8d", "%8d", "%16.8e", "%16.8e", "%12.6f"],
                   header=(f"staple RPE weights, side {self.side}: F = weight per {what} event; frames [s, e) "
                           f"of the path; a, b = start / end turn (0 = A, N-1 = B, -1 = [0-] path); "
                           f"W_class = WHAM weight within the hop class; committor to B (nan: hop not possible on this side)\n"
                           "pnr a b s e W_class F committor"))

    def summary(self) -> str:
        if self.side == "A":
            head = [f"  P(lambda_B | lambda_A) = {self.pcross:.6e}",
                    f"  A -> B cycle (MFPT_AB) = {self.mfpt_frames:.6g} frames, xi = {self.xi:.4g}"]
        else:
            head = [f"  P(lambda_A | lambda_N-2, from B) = {self.pcross:.6e}  (B side: conditional on reaching lambda_N-2)"]
        lines = [f"staple RPE, side {self.side}: {len(self.hops['a'])} hops, N = {self.N} interfaces", *head,
                 f"  mean transition path time = {self.tp_frames:.6g} frames"]
        for k, v in self.info.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


# hop status per path (cached ones: OK, NOLABEL)
_OK, _NOLABEL, _MISSING, _LABEL10, _ZERO = 0, 1, 2, 3, 4
_HOP_KEYS = ("a", "b", "s", "e", "reach", "companion")


def _hops_of_path(o: np.ndarray, intf: np.ndarray, a_lab: int, b_lab: int, edges, both: bool = False):
    """(status, [(a, b, s, e, reach, companion, counts), ...]) of one path."""
    o = np.asarray(o, dtype=float)
    o = o[:, 0] if o.ndim > 1 else o
    if both and (a_lab, b_lab) == (1, 0):
        a_lab, b_lab = 0, 1                      # same excursion, stored time-reversed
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


def mirror_weight_results(weight_results: Dict) -> Dict:
    """
    The B side of a simulation as an A side: lambda -> -lambda, interface
    i -> N-1-i; ensemble pe (middle interface lambda_{pe-1}) is put in
    column N - pe, the index of its mirrored middle interface
    (:func:`extract_hops` with side='B' uses these middle interfaces). The
    [0-] ensemble (inside A) has no mirror image (no ensemble samples the
    inside of B), so its paths get no weight; lm1 is dropped. Nor has
    [0+]: no ensemble holds the exits from B that return before
    lambda_{N-2}, so the B side is conditional on reaching lambda_{N-2}.
    """
    D = weight_results["path_data"]
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    N = len(intf)
    a = np.asarray(D["start_intf"]).astype(int)
    b = np.asarray(D["end_intf"]).astype(int)
    cols = np.r_[0, N - np.arange(1, N)]         # ensemble pe' = N - pe

    def flip(x, zero_first):
        x = np.asarray(x, dtype=float)[:, cols].copy()
        if zero_first:
            x[:, 0] = 0.0
        return x

    Dm = {"pnr": D["pnr"],
          "start_intf": np.where(a >= 0, N - 1 - a, a),
          "end_intf": np.where(b >= 0, N - 1 - b, b),
          "path_f": flip(D["path_f"], True),
          "path_w": flip(D["path_w"], False)}
    if "ptype" in D:
        Dm["ptype"] = D["ptype"]
    return {"path_data": Dm, "interfaces": list(-intf[::-1]), "lm1": None}


def extract_hops(weight_results: Dict, load_dir=None, h5_file=None, orders: Optional[Dict] = None,
                 edges=None, cache_file=None, recompute: bool = False,
                 progress_factory=None, side: str = "A", excursions: Optional[str] = None) -> Dict:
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
    side : 'A' or 'B'
        'B' gives the hops of the B-conditional ensemble (trajectories
        that last left B), computed on the mirrored simulation
        (:func:`mirror_weight_results`); frames, edges and profiles stay in
        the original lambda.
    excursions : 'forward' or 'both'
        How the excursion from the state to the first interface past it and
        back is used. 'forward' (default on the A side): only paths
        labelled state -> interface, the time-reversed label is skipped
        (infretis' [0+] holds extra 1 -> 0 copies that bias P(lambda_1)).
        'both' (default on the B side, where infretis stores the excursion
        either way round with equal frequency): both labels.

    Returns
    -------
    dict of per-hop arrays ('row', 'pnr', 'a', 'b', 's', 'e', 'reach',
    'companion', 'dir', 'state', 'end_state', 'member' (hop in window e),
    'counts' (n_hops, n_bins) or None), sorted by row, plus 'edges' and
    'stats' (number of paths per status and how many were read).
    """
    if side not in ("A", "B"):
        raise ValueError(f"side must be 'A' or 'B', not {side!r}")
    excursions = excursions or ("forward" if side == "A" else "both")
    if excursions not in ("forward", "both"):
        raise ValueError(f"excursions must be 'forward' or 'both', not {excursions!r}")
    both = excursions == "both"
    edges_out = None if edges is None else np.asarray(edges, dtype=float)
    if side == "B":
        weight_results = mirror_weight_results(weight_results)
        edges = None if edges is None else -edges_out[::-1]
    D = weight_results["path_data"]
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    N = len(intf)
    pnrs = np.asarray(D["pnr"]).ravel().astype(np.int64)
    a_lab = np.asarray(D["start_intf"]).astype(int)
    b_lab = np.asarray(D["end_intf"]).astype(int)
    wk, _ = path_ensemble_weights(D)
    edges = None if edges is None else np.asarray(edges, dtype=float)
    nb = 0 if edges is None else len(edges) - 1
    mode = f"{side}/{excursions}"

    cache = {}
    if cache_file is not None and not recompute and Path(cache_file).exists():
        try:
            c = np.load(cache_file)
            c_edges = c["edges"]
            c_mode = str(c["mode"]) if "mode" in c.files else "A/forward"
            same = (c_mode == mode and np.allclose(c["interfaces"], intf)
                    and len(c_edges) == (0 if edges is None else len(edges))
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
        if (a_lab[n], b_lab[n]) == (1, 0) and not both:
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
    if side == "B" and get is not None:
        raw_get = get

        def get(pn):
            o = raw_get(pn)
            return None if o is None else -np.asarray(o, dtype=float)
    progress = progress_factory(pnrs[todo]) if (progress_factory and todo) else None
    try:
        for step, n in enumerate(todo):
            order = get(int(pnrs[n]))
            if order is None:
                status[n], per_row[n] = _MISSING, None
            else:
                status[n], per_row[n] = _hops_of_path(order, intf, a_lab[n], b_lab[n], edges, both)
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
                 interfaces=intf, edges=np.zeros(0) if edges is None else edges, mode=mode, **arrays)

    rows = [(n, h) for n in range(len(pnrs)) if per_row[n] for h in per_row[n]]
    H = {"row": np.array([n for n, _ in rows], dtype=int)}
    H["pnr"] = pnrs[H["row"]]
    for j, k in enumerate(_HOP_KEYS):
        dtype = {"reach": float, "companion": bool}.get(k, int)
        H[k] = np.array([h[j] for _, h in rows], dtype=dtype)
    H["counts"] = (np.array([h[6] for _, h in rows], dtype=float).reshape(len(rows), nb)
                   if edges is not None else None)
    if side == "B" and H["counts"] is not None:
        H["counts"] = H["counts"][:, ::-1].copy()   # mirrored bins back to the original lambda order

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
    # window e = ensemble e + 1 (middle interface lambda_e) holds a hop iff min(a, b) <= e <= max(a, b).
    # Mirrored, the window of ensemble pe has middle interface N - pe: the windows have middle
    # interfaces 1 .. N-1, and the [0+]-like window at the (mirrored) state itself does not exist.
    mid = np.arange(N - 1) if side == "A" else np.arange(1, N)
    H["member"] = ((mid[None, :] >= np.minimum(a, b)[:, None])
                   & (mid[None, :] <= np.maximum(a, b)[:, None]))
    # start / end turn and direction in the original interface numbering (side B: unmirrored)
    if side == "A":
        H["a_orig"], H["b_orig"], H["dir_orig"] = a.copy(), b.copy(), direction.copy()
    else:
        H["a_orig"] = np.where(a >= 0, N - 1 - a, a)
        H["b_orig"] = np.where(b >= 0, N - 1 - b, b)
        H["dir_orig"] = -direction
    H["edges"] = edges_out
    H["side"] = side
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
    side = hops.get("side", "A")
    if side == "B":
        weight_results = mirror_weight_results(weight_results)
        xi = 1.0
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
                                  "dir", "state", "end_state", "a_orig", "b_orig", "dir_orig")
         if k in hops}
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
    return StapleRPE(intf, H, class_P, p, xi, lm1, info, counts=counts, edges=hops.get("edges"), side=side)


def equilibrium_profile(rpe_A: StapleRPE, rpe_B: StapleRPE) -> Dict:
    """
    Equilibrium profiles from the A- and B-conditional RPEs (same edges).

    In a long equilibrium trajectory A -> B and B -> A events alternate, and
    both RPEs are normalised per event, so the equilibrium time density is
    their sum, ``rho_eq = rho_A + rho_B`` (frames per A -> B -> A cycle per
    unit lambda), with no flux or dwell time needed. The B side only holds
    exits from B that reach lambda_{N-2} (no ensemble samples the others,
    nor the inside of B), so rho_eq, F and the committor are NaN in bins
    reaching above lambda_{N-2}. The transition-path densities are complete
    everywhere: every B -> A transition path passes lambda_{N-2}.

    Returns 'centers', 'valid' (bins below lambda_{N-2}), 'rho_eq', 'F'
    (= -ln(rho_eq / max), kT), 'committor' (equilibrium committor to B),
    'rho_AB' and 'rho_BA' (transition-path densities per event; equal for
    time-reversible dynamics), and the mean transition path times 'tp_AB',
    'tp_BA' (frames).
    """
    pa, pb = rpe_A.profile(), rpe_B.profile()
    if not np.allclose(pa["edges"], pb["edges"]):
        raise ValueError("the two RPEs have different edges")
    dx = np.diff(pa["edges"])
    valid = pa["edges"][1:] <= rpe_A.interfaces[-2] + 1e-12 * np.abs(rpe_A.interfaces[-2])
    w = np.where(valid, pa["w"] + pb["w"], np.nan)
    rho = w / dx
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -np.log(rho / np.nanmax(rho))
        q = np.where(w > 0, (pa["wq"] + pb["wq"]) / w, np.nan)
    return {"edges": pa["edges"], "centers": pa["centers"], "valid": valid, "rho_eq": rho, "F": F, "committor": q,
            "rho_A": pa["rho"], "rho_B": pb["rho"],
            "rho_AB": pa["rho_reactive"], "rho_BA": pb["rho_reactive"],
            "tp_AB": rpe_A.tp_frames, "tp_BA": rpe_B.tp_frames}


def equilibrium_histogram(rpe_A: StapleRPE, rpe_B: StapleRPE, source: OrderSource, bins, cols=(0,),
                          cv=None, range=None) -> Dict:
    """
    Equilibrium histograms in any CV(s) from the A- and B-conditional RPEs.

    As :func:`equilibrium_profile`, but reading the trajectories, so the
    CVs can be any order.txt columns or ``cv(order)``. Only frames with
    order parameter <= lambda_{N-2} are used: the B side lacks the exits
    from B that return before lambda_{N-2}, which can lie anywhere in
    other CVs, so the result is the equilibrium distribution of the
    region lambda <= lambda_{N-2}.

    Returns 'edges', 'centers', 'rho_eq' (frames per A -> B -> A cycle per
    unit CV), 'F' (kT), 'committor' (to B), 'rho_A', 'rho_B', 'rho_AB',
    'rho_BA' (transition-path densities, equal for time-reversible
    dynamics) and 'lam_max'.
    """
    lam_max = float(rpe_A.interfaces[-2])
    ha = rpe_A.histogram(source, bins, cols=cols, cv=cv, range=range, lam_max=lam_max)
    edges = ha["edges"]
    hb = rpe_B.histogram(source, edges if np.ndim(edges[0]) == 0 else list(edges), cols=cols, cv=cv,
                         lam_max=lam_max)
    rho = ha["rho"] + hb["rho"]
    qa = np.nan_to_num(ha["committor"]) * ha["rho"]
    qb = np.nan_to_num(hb["committor"]) * hb["rho"]
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -np.log(rho / rho.max())
        q = np.where(rho > 0, (qa + qb) / rho, np.nan)
    return {"edges": edges, "centers": ha["centers"], "rho_eq": rho, "F": F, "committor": q,
            "rho_A": ha["rho"], "rho_B": hb["rho"], "rho_AB": ha["rho_reactive"], "rho_BA": hb["rho_reactive"],
            "lam_max": lam_max}


def staple_rpe(weight_results: Dict, load_dir=None, h5_file=None, orders: Optional[Dict] = None,
               verbose: bool = False, edges=None, side: str = "A") -> StapleRPE:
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
    side : 'A' or 'B'
        A-conditional (trajectories that last left A) or B-conditional RPE.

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
    hops = extract_hops(weight_results, load_dir=load_dir, h5_file=h5_file, orders=orders, edges=edges,
                        side=side)
    lm1 = weight_results.get("lm1")
    xi = compute_xi(weight_results["path_data"]) if (lm1 is not None and side == "A") else 1.0
    rpe = solve_rpe(weight_results, hops, xi=xi)
    if verbose:
        print(rpe.summary())
    return rpe


# --------------------------------------------------------------------------- running estimates
RPE_RATE_LABELS = ("Pcross", "MFPT_AB", "Rate", "Flux")
RPE_B_LABELS = ("P_BA_cond", "TPT_AB", "TPT_BA")    # P_BA_cond = P(lambda_A | lambda_{N-2}, from B)


def _solve_quiet(weight_results, hops, n_rows, xi, init):
    try:
        with np.errstate(all="ignore"):
            return solve_rpe(weight_results, hops, n_rows=int(n_rows), xi=xi, init=init)
    except (np.linalg.LinAlgError, ValueError):
        return None


def running_rpe(weight_results: Dict, hops: Dict, rows, lambdas=None,
                xi_running: Optional[np.ndarray] = None, time_fac: float = 1.0,
                progress=None, hops_B: Optional[Dict] = None) -> Dict[str, np.ndarray]:
    """
    RPE (WHAM) estimates for every prefix size in ``rows``, for block errors.

    Parameters
    ----------
    hops : dict
        From :func:`extract_hops` (with ``edges`` for the profiles).
    rows : array of int
        Prefix sizes (e.g. :func:`inftools.istar.running.snapshot_rows`).
    lambdas : array, optional
        Where to evaluate the continuous P_A(lambda) (and P_B(lambda)).
    xi_running : array, optional
        lm1 correction per prefix (``compute_xi_running``); default 1.
    time_fac : float
        Time per frame for MFPT, rate, flux and transition path times.
    progress : callable, optional
        Called with the snapshot index after every snapshot.
    hops_B : dict, optional
        B-side hops (``extract_hops(..., side='B')``, same edges): adds the
        B -> A quantities, the equilibrium profiles and the time-reversal
        check.

    Returns
    -------
    dict with 'cycles' (n,), 'pcross' (n, N) = P_A(lambda_i),
    'rates' (n, 4) = RPE_RATE_LABELS, 'pcurve' (n, len(lambdas)) and, with
    edges, 'prob' (n, n_bins) normalised density and 'committor' (n, n_bins).
    With hops_B also 'pcross_B' (n, N) = P_B(lambda_i | lambda_{N-2}),
    'pcurve_B', 'rates_B' (n, 3) = RPE_B_LABELS, and with edges 'prob_eq',
    'committor_eq' (NaN above lambda_{N-2}) and 'tr_ratio' (rho_AB /
    rho_BA, 1 for time-reversible dynamics).
    """
    rows = np.asarray(rows, dtype=np.intp)
    intf = np.asarray(weight_results["interfaces"], dtype=float)
    lambdas = np.zeros(0) if lambdas is None else np.asarray(lambdas, dtype=float)
    nb = 0 if hops.get("edges") is None else len(hops["edges"]) - 1
    n = len(rows)
    full = lambda m: np.full((n, m), np.nan)  # noqa: E731
    out = {"cycles": rows.copy(), "pcross": full(len(intf)), "rates": full(len(RPE_RATE_LABELS)),
           "pcurve": full(len(lambdas)), "prob": full(nb), "committor": full(nb)}
    if hops_B is not None:
        out.update({"pcross_B": full(len(intf)), "pcurve_B": full(len(lambdas)),
                    "rates_B": full(len(RPE_B_LABELS)), "prob_eq": full(nb),
                    "committor_eq": full(nb), "tr_ratio": full(nb)})
    lam_all = np.concatenate([intf, lambdas])
    prev = prev_B = None
    for i, n_rows in enumerate(rows):
        xi = 1.0 if xi_running is None else float(xi_running[n_rows - 1])
        r = _solve_quiet(weight_results, hops, n_rows, xi, prev) if (np.isfinite(xi) and xi > 0) else None
        if r is not None:
            prev = r
            pc = r.pcross_curve(lam_all)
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
        if hops_B is not None:
            rB = _solve_quiet(weight_results, hops_B, n_rows, 1.0, prev_B)
            if rB is not None:
                prev_B = rB
                pc = rB.pcross_curve(lam_all)
                out["pcross_B"][i] = pc[:len(intf)]
                out["pcurve_B"][i] = pc[len(intf):]
                ok = rB.pcross > 0 and r is not None and r.pcross > 0
                out["rates_B"][i] = [rB.pcross, r.tp_frames * time_fac if ok else np.nan,
                                     rB.tp_frames * time_fac if ok else np.nan]
                if nb and r is not None:
                    with np.errstate(all="ignore"):
                        eq = equilibrium_profile(r, rB)
                        out["prob_eq"][i] = eq["rho_eq"] / np.nansum(eq["rho_eq"] * np.diff(eq["edges"]))
                        out["committor_eq"][i] = eq["committor"]
                        out["tr_ratio"][i] = eq["rho_AB"] / eq["rho_BA"]
        if progress is not None:
            progress(i)
    return out
