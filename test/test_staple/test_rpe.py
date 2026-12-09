"""Tests of the staple reweighted path ensemble (inftools.istar.rpe)."""
import numpy as np
import pytest

from inftools.istar.rpe import (
    committor_states,
    hop_sequence,
    msm_matrix,
    path_hops,
    turn_scan,
    visits_per_cycle,
    wham_class,
)

INTF = np.array([0.0, 1.0, 2.0, 3.0, 4.0])


def test_hop_sequence_tiles_turns():
    # A -> max 2.5 (turn at 2) -> min 0.5 (turn at 1) -> B
    o = np.array([-0.5, -0.2, 0.5, 1.5, 2.5, 2.2, 1.5, 0.8, 0.5, 0.9, 2.1, 3.3, 4.2])
    assert hop_sequence(o, INTF) == [(0, 2, 1, 4), (2, 1, 4, 8), (1, 4, 8, 12)]


def test_hop_sequence_matches_infretis_start_turn():
    # staple 2 -> 1 starting inside the turn region, as infretis stores it
    o = np.array([0.9, 1.5, 2.5, 2.2, 1.5, 0.8, 0.5, 0.9, 1.6, 2.1])
    ok, a, ext = turn_scan(o, INTF)
    assert (ok, a, ext) == (True, 2, 2)
    assert hop_sequence(o, INTF) == [(2, 1, 2, 6)]


def test_excursion_to_first_interface_is_two_hops():
    o = np.array([-0.3, -0.1, 0.4, 1.3, 1.6, 1.1, 0.4, -0.2])
    hops = hop_sequence(o, INTF)
    assert hops == [(0, 1, 1, 4), (1, 0, 4, 7)]
    found = path_hops(o, INTF, 0, 1)
    assert [h[:2] for h in found] == [(0, 1), (1, 0)]
    assert [h[4] for h in found] == [False, True]


def test_wham_class_recovers_nested_crossing_probability():
    rng = np.random.default_rng(1)
    thresholds = np.array([0.0, 1.0, 2.0, 3.0])
    n = 20000
    reach, c = [], []
    for k, th in enumerate(thresholds):
        r = th + rng.exponential(1.0, n)       # P(r >= x) = exp(-x)
        reach.append(r)
        ck = np.zeros((n, len(thresholds)))
        ck[:, k] = 1.0
        c.append(ck)
    reach = np.concatenate(reach)
    c = np.concatenate(c)
    member = reach[:, None] >= thresholds[None, :]
    W, P = wham_class(c, member)
    assert W.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.log(P), -thresholds, atol=0.03)
    # binless P between thresholds
    for x in (0.5, 1.7, 3.5):
        assert np.log(W[reach >= x].sum()) == pytest.approx(-x, abs=0.05)


def test_msm_cycle_quantities():
    # 3 interfaces: from [0->] back to A with 0.8, to B with 0.2; P_cross = 0.2, 5 exits per A -> B
    p = np.array([[0.8, 0.0, 0.2], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    M = msm_matrix(p)
    h = committor_states(M)
    assert h[1] == pytest.approx(0.2)
    nu = visits_per_cycle(M)
    assert nu[0] == pytest.approx(5.0)
    assert nu[1] == pytest.approx(5.0)
    assert nu[-1] == 1.0


# --------------------------------------------------------------------------- extraction / running
def _toy_weight_results():
    """A handful of staple paths on INTF with known turns, repeated with random MC weights."""
    paths = [  # (a, b, order)
        (-1, -1, [0.2, -0.3, -0.5, -0.2, 0.3]),
        (0, 1, [-0.3, -0.1, 0.4, 1.3, 1.6, 1.1, 0.4, -0.2]),
        (0, 2, [-0.2, 0.5, 1.5, 2.5, 1.5, 0.5, -0.1]),
        (0, 4, [-0.2, 0.5, 1.5, 2.5, 3.5, 4.2]),
        (2, 1, [0.9, 1.5, 2.5, 2.2, 1.5, 0.8, 0.5, 0.9, 1.6, 2.1]),
        (1, 0, [-0.3, -0.1, 0.4, 1.3, 1.6, 1.1, 0.4, -0.2]),
        (4, 2, [4.2, 3.5, 2.6, 1.8, 1.5, 2.2, 3.1]),        # B -> min-turn at 2
        (4, 0, [4.2, 3.3, 2.2, 1.2, 0.3, -0.2]),            # B -> A
        (4, 3, [4.2, 3.5, 2.5, 3.2, 4.1]),                  # excursion B -> (2, 3] -> B
        (3, 4, [4.3, 3.4, 2.7, 3.3, 4.2]),                  # the same, stored the other way round
    ]
    rng = np.random.default_rng(3)
    n_ens = len(INTF)
    pnr, a_lab, b_lab, path_f, orders = [], [], [], [], {}
    for k in range(60):
        a, b, o = paths[k % len(paths)]
        f = np.zeros(n_ens)
        if a == -1:
            f[0] = rng.integers(1, 4)
        else:
            lo, hi = min(a, b), min(max(a, b), n_ens - 2)   # windows e = 0 .. N-2
            f[1 + lo:2 + hi] = rng.integers(1, 4, hi - lo + 1)
        pnr.append(k); a_lab.append(a); b_lab.append(b); path_f.append(f)
        orders[k] = np.asarray(o, dtype=float)[:, None]
    D = {"pnr": np.array(pnr), "start_intf": np.array(a_lab), "end_intf": np.array(b_lab),
         "path_f": np.array(path_f), "path_w": np.ones((len(pnr), n_ens)),
         "ptype": np.array(["LML"] * len(pnr))}
    return {"path_data": D, "interfaces": list(INTF)}, orders


def test_extract_hops_cache_roundtrip(tmp_path):
    from inftools.istar.rpe import extract_hops
    wr, orders = _toy_weight_results()
    edges = np.linspace(-1.0, 5.0, 13)
    cache = tmp_path / "hops.npz"
    H1 = extract_hops(wr, orders=orders, edges=edges, cache_file=cache)
    H2 = extract_hops(wr, orders={}, edges=edges, cache_file=cache)   # everything from the cache
    assert H2["stats"]["read"] == 0 and H2["stats"]["missing"] == 0
    for k in ("row", "a", "b", "s", "e", "companion", "state", "end_state", "member"):
        np.testing.assert_array_equal(H1[k], H2[k])
    np.testing.assert_array_equal(H1["reach"], H2["reach"])
    np.testing.assert_allclose(H1["counts"], H2["counts"])
    # other edges invalidate the cache
    H3 = extract_hops(wr, orders={}, edges=np.linspace(-1.0, 5.0, 7), cache_file=cache)
    assert H3["stats"]["missing"] > 0


def test_running_rpe_matches_prefix_solves():
    from inftools.istar.rpe import extract_hops, running_rpe, solve_rpe, staple_rpe
    wr, orders = _toy_weight_results()
    edges = np.linspace(-1.0, 5.0, 13)                  # covers every frame
    H = extract_hops(wr, orders=orders, edges=edges)
    full = staple_rpe(wr, orders=orders, edges=edges)
    assert solve_rpe(wr, H).pcross == pytest.approx(full.pcross)
    rows = np.array([24, 42, 60])
    res = running_rpe(wr, H, rows, lambdas=np.array([0.5, 2.5]))
    for i, n in enumerate(rows):
        r = solve_rpe(wr, H, n_rows=n)
        np.testing.assert_allclose(res["pcross"][i], r.pcross_curve(INTF))
        assert res["rates"][i, 0] == pytest.approx(r.pcross)
        assert res["rates"][i, 1] == pytest.approx(r.mfpt_frames)
    assert res["pcross"][-1, -1] == pytest.approx(full.pcross)
    prof = full.profile()
    assert np.sum(prof["prob"] * np.diff(edges)) == pytest.approx(1.0)
    # all frames binned: the profile carries the whole A -> B cycle time
    assert np.sum(prof["rho"] * np.diff(edges)) == pytest.approx(full.mfpt_frames)


def test_wham_class_warm_start_same_result():
    rng = np.random.default_rng(2)
    thresholds = np.array([0.0, 1.0, 2.0])
    reach = np.concatenate([th + rng.exponential(1.0, 500) for th in thresholds])
    c = np.repeat(np.eye(3), 500, axis=0)
    member = reach[:, None] >= thresholds[None, :]
    W, P = wham_class(c, member)
    W2, P2 = wham_class(c, member, P0=P * 1.1)
    np.testing.assert_allclose(W2, W, rtol=1e-8)
    np.testing.assert_allclose(P2, P, rtol=1e-8)


def test_b_side_windows_and_equilibrium():
    from inftools.istar.rpe import equilibrium_profile, extract_hops, solve_rpe
    wr, orders = _toy_weight_results()
    edges = np.linspace(0.0, 4.0, 9)
    r = {}
    for side in ("A", "B"):
        H = extract_hops(wr, orders=orders, edges=edges, side=side)
        r[side] = solve_rpe(wr, H)
        # every hop's MC weight lies in its windows (the mirrored windows have middle interfaces 1 .. N-1)
        assert r[side].info["MC weight outside the hop's windows (dropped)"] == 0.0
    B = r["B"]
    assert 0 < B.pcross < 1 and np.all(B.nu >= -1e-12)
    assert B.side == "B" and set(B.hops["a"]) >= {0, 1}     # mirrored: B -> turn and the excursion
    # conditional on lambda_{N-2}: P_B is 1 there and decreases towards A
    P = B.pcross_curve(INTF)
    assert P[-2] == pytest.approx(1.0)
    assert np.all(np.diff(P[:-1]) >= -1e-12)
    eq = equilibrium_profile(r["A"], B)
    assert np.array_equal(eq["valid"], edges[1:] <= INTF[-2])
    assert np.all(np.isnan(eq["rho_eq"][~eq["valid"]]))
    q = eq["committor"][eq["valid"]]
    assert np.all((q >= -1e-12) & (q <= 1 + 1e-12))


def test_equilibrium_histogram_matches_profile():
    from inftools.istar.rpe import equilibrium_histogram, equilibrium_profile, extract_hops, solve_rpe
    wr, orders = _toy_weight_results()
    edges = np.linspace(0.05, 2.95, 7)                  # below lambda_{N-2} = 3, off the toy values
    rA, rB = (solve_rpe(wr, extract_hops(wr, orders=orders, edges=edges, side=s)) for s in ("A", "B"))
    prof = equilibrium_profile(rA, rB)
    hist = equilibrium_histogram(rA, rB, orders, bins=edges)
    np.testing.assert_allclose(hist["rho_eq"], prof["rho_eq"])
    np.testing.assert_allclose(hist["committor"], prof["committor"])
    np.testing.assert_allclose(hist["rho_BA"], prof["rho_BA"], atol=1e-12)
    # side B weights are written in the original interface numbering
    assert set(rB.hops["a_orig"][rB.hops["F"] > 0]) <= {1, 2, 3, 4}


def test_hop_times_add_up_to_mfpt():
    from inftools.istar.rpe import extract_hops, solve_rpe
    wr, orders = _toy_weight_results()
    r = solve_rpe(wr, extract_hops(wr, orders=orders))
    t = r.hop_times()
    assert np.sum(r.nu * t["tau_state"]) == pytest.approx(r.mfpt_frames)
    assert np.all(t["tau_cell"][np.isfinite(t["tau_cell"])] > 0)


def test_fpt_moments_and_samples():
    from inftools.istar.rpe import extract_hops, solve_rpe
    wr, orders = _toy_weight_results()
    r = solve_rpe(wr, extract_hops(wr, orders=orders))
    f = r.fpt(n_samples=40000, seed=1)
    assert f["mean"] == pytest.approx(r.mfpt_frames)
    x = f["samples"]
    assert x.mean() == pytest.approx(f["mean"], rel=0.03)
    assert x.var() == pytest.approx(f["var"], rel=0.06)


def test_absorbing_solve_keeps_relative_accuracy():
    mpmath = pytest.importorskip("mpmath")
    from inftools.istar.rpe import absorbing_solve, committor_states, msm_matrix
    rng = np.random.default_rng(4)
    NS = 25
    # birth-death-like chain with transient 1..NS-2, absorbing 0 and NS-1; forward step 1e-4
    M = np.zeros((NS, NS))
    M[0, 1] = 1.0
    M[-1, 0] = 1.0
    for i in range(1, NS - 1):
        fwd = 1e-4 * rng.uniform(0.5, 2)
        M[i, i + 1] = fwd
        M[i, i - 1] = (1 - fwd) * rng.uniform(0.3, 0.9)
        M[i, i] = 1 - fwd - M[i, i - 1]           # self-loop
    h = committor_states(M)
    mpmath.mp.dps = 50
    T = list(range(1, NS - 1))
    A = mpmath.matrix([[(1 if i == j else 0) - mpmath.mpf(M[i, j]) for j in T] for i in T])
    b = mpmath.matrix([mpmath.mpf(M[i, -1]) for i in T])
    ref = mpmath.lu_solve(A, b)
    assert h[1] < 1e-80
    np.testing.assert_allclose(h[1:-1], [float(x) for x in ref], rtol=1e-10)
    # agrees with a plain solve on a well-conditioned chain
    p = np.zeros((5, 5))
    for i in range(4):                            # each direction of a turn row sums to 1
        p[i, i + 1:] = rng.dirichlet(np.ones(4 - i))
        if i > 0:
            p[i, :i] = rng.dirichlet(np.ones(i))
    p[0, 0] = 0.6
    p[0, 1:] *= 0.4
    M2 = msm_matrix(p)
    T2 = np.arange(1, 8)
    np.testing.assert_allclose(absorbing_solve(M2, T2, M2[T2, -1]),
                               np.linalg.solve(np.eye(7) - M2[np.ix_(T2, T2)], M2[T2, -1]), rtol=1e-12)


def test_absorbing_solve_ignores_roundoff_deficits():
    """Rows that miss 1 by round-off must not leak: with P ~ 1e-19 such a leak dominated the visit numbers."""
    from inftools.istar.rpe import absorbing_solve, committor_states, visits_per_cycle
    rng = np.random.default_rng(0)
    NS = 23
    M = np.zeros((NS, NS))
    M[0, 1] = 1.0
    M[-1, 0] = 1.0
    for i in range(1, NS - 1):
        u = (0.01 if i < 10 else 0.4) * rng.uniform(0.5, 1.5)
        s = rng.uniform(0, 0.3)
        w = np.array([1 - u - s, s, u]) * rng.uniform(1, 3)
        M[i, i - 1:i + 2] = w / w.sum()             # normalised like counts: sums are 1 +- 1e-16
    assert np.any(M.sum(axis=1) < 1.0)
    P = committor_states(M)[1]
    assert P < 1e-17
    nu = visits_per_cycle(M)
    # one visit to [0-] per cycle, 1 / P cycles per A -> B event
    assert abs(nu[0] * P - 1.0) < 1e-12
    # visits to [B] per event from the fundamental matrix with only B absorbing
    G = absorbing_solve(M, np.arange(NS - 1), np.eye(NS - 1))
    assert abs(G[0] @ M[:-1, -1] - 1.0) < 1e-12
