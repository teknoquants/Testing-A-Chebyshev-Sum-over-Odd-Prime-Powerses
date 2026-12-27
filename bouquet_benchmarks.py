#!/usr/bin/env python3
"""
bouquet_benchmarks.py: exact reference values and scoring for the
protocol "Testing 'A Chebyshev Sum over Odd Prime Powers'" (XISOSIS, 2026).

GitHub: https://github.com/teknoquants/Testing-A-Chebyshev-Sum-over-Odd-Prime-Powerses
DOI:    https://doi.org/10.5281/zenodo.25692430
alphaXiv: https://www.alphaxiv.org/abs/2612.chebyshev-prime-powers-simulation-benchmarks
License: MIT

Tiers
  A   arithmetic reference values (psi, G_s, vortex defect, constants)
  B   independent centre-sign sampling: exact mean, variance, distribution
  C1  2D Z2 lattice gauge theory realising the calibrated model exactly
  C2  2D SU(2) lattice gauge theory: exact winding expectations
  D   ring-bouquet tight-binding Hamiltonian: exact flip-averaged spectra

Commands
  reference  --tier {A,B,C1,C2,D} [options]  > ref.json
  score      ref.json measurements.csv        (CSV columns: name,value,error)
  score-dist ref.json samples.txt [--thin k]  (KS test of G_U samples, tiers B/C1)
  demo-z2    [options]                        (reference Metropolis run for tier C1)

Requires numpy and scipy.
"""
import argparse
import itertools
import json
import math
import sys

import numpy as np


# ---------------------------------------------------------------- arithmetic
def primes_upto(n):
    n = int(n)
    if n < 2:
        return []
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return [int(p) for p in np.nonzero(s)[0]]


def exponent_counts(p, x):
    """(N_odd, N_even): numbers of odd / even m >= 1 with p^m <= x."""
    M, pm = 0, p
    while pm <= x:
        M += 1
        pm *= p
    return (M + 1) // 2, M // 2


def prime_zeta(s, pmax=2_000_000):
    """P(s), A_s = -P'(s), P''(2s) from primes <= pmax plus a tiny tail estimate."""
    p = np.array(primes_upto(pmax), dtype=float)
    lp = np.log(p)
    X = float(pmax)
    P = float(np.sum(p ** -s)) + X ** (1 - s) / ((s - 1) * math.log(X))
    A = float(np.sum(lp * p ** -s)) + X ** (1 - s) / (s - 1)
    P2 = float(np.sum(lp ** 2 * p ** (-2 * s)))
    return P, A, P2


def tier_A(s, xs):
    P, A, P2 = prime_zeta(s)
    obs = {"P(s)": P, "A_s=-P'(s)": A, "P''(2s)/3": P2 / 3}
    for x in xs:
        psi = delta = 0.0
        for p in primes_upto(x):
            no, ne = exponent_counts(p, x)
            lp = math.log(p)
            psi += lp * (no + ne)
            delta += 2 * lp * p ** -s * no
        obs[f"psi({x})"] = psi
        obs[f"Gbar_s({x})"] = psi - delta
        obs[f"Delta_s({x})"] = delta
        obs[f"R_s({x})"] = delta - P * math.log(x)
    return {"tier": "A", "s": s, "observables": {k: {"value": v} for k, v in obs.items()}}


# ------------------------------------------------------- tier B / C1 (Z2 signs)
def sign_model(s, x, prime_cap=None):
    ps = [p for p in primes_upto(x) if prime_cap is None or p <= prime_cap]
    rows = []
    for p in ps:
        no, ne = exponent_counts(p, x)
        rows.append((p, math.log(p), no, ne, p ** -s))
    return rows


def tier_B(s, x, prime_cap=None, prune=1e-14):
    rows = sign_model(s, x, prime_cap)
    psi_set = sum(lp * (no + ne) for _, lp, no, ne, _ in rows)
    mean = sum(lp * (ne + (1 - 2 * d) * no) for _, lp, no, ne, d in rows)
    var = sum(4 * d * (1 - d) * (no * lp) ** 2 for _, lp, no, ne, d in rows)
    p_noflip = math.prod(1 - d for *_, d in rows)
    # exact distribution of the deficit D = 2 * sum_{flipped p} N_odd log p (pruned)
    dist = {0.0: 1.0}
    for _, lp, no, ne, d in rows:
        jump = round(2 * no * lp, 12)
        new = {}
        for v, pr in dist.items():
            for vv, pp in ((v, pr * (1 - d)), (round(v + jump, 12), pr * d)):
                if pp > prune:
                    new[vv] = new.get(vv, 0.0) + pp
        dist = new
    support = sorted(dist.items())
    obs = {
        f"E[G_U({x})]": {"value": mean},
        f"Var[G_U({x})]": {"value": var},
        f"P[no flip]({x})": {"value": p_noflip},
        f"psi_primeset({x})": {"value": psi_set},
    }
    for p, lp, no, ne, d in rows[:6]:
        obs[f"E[sigma_{p}]"] = {"value": 1 - 2 * d}
    return {"tier": "B", "s": s, "x": x, "prime_cap": prime_cap,
            "primes": [r[0] for r in rows], "observables": obs,
            "G_distribution": [[psi_set - v, pr] for v, pr in reversed(support)],
            "distribution_mass_kept": sum(pr for _, pr in support)}


def z2_betas(s, primes, L):
    """beta_p with (tanh beta_p)^(L^2) = 1 - 2 p^-s."""
    return {p: math.atanh((1 - 2 * p ** -s) ** (1.0 / (L * L))) for p in primes}


def tier_C1(s, x, L, prime_cap=None):
    ref = tier_B(s, x, prime_cap)
    ref["tier"] = "C1"
    ref["L"] = L
    ref["betas"] = {str(p): b for p, b in z2_betas(s, ref["primes"], L).items()}
    return ref


# ------------------------------------------------------------- tier C2 (SU(2))
def su2_a(j2, beta):
    """<chi_j>/d_j for one plaquette with weight exp(beta * 1/2 Tr U); j2 = 2j."""
    from scipy.special import ive
    return float(ive(j2 + 1, beta) / ive(1, beta))


def su2_wind(m, beta, A):
    """E[1/2 Tr W^m] for a planar Wilson loop of area A (m >= 0)."""
    if m == 0:
        return 1.0
    hi = (m + 1) * su2_a(m, beta) ** A
    lo = (m - 1) * su2_a(m - 2, beta) ** A if m >= 2 else 0.0
    return 0.5 * (hi - lo)


def tier_C2(beta, x, A, prime_cap=None):
    ps = [p for p in primes_upto(x) if prime_cap is None or p <= prime_cap]
    mean = var = 0.0
    obs = {}
    for p in ps:
        lp = math.log(p)
        no, ne = exponent_counts(p, x)
        M = no + ne
        e = [su2_wind(k, beta, A) for k in range(2 * M + 1)]
        mean += lp * sum(e[m] for m in range(1, M + 1))
        cov = 0.0
        for m in range(1, M + 1):
            for n in range(1, M + 1):
                cov += 0.5 * (e[m + n] + e[abs(m - n)]) - e[m] * e[n]
        var += lp * lp * cov
    for m in range(1, 5):
        obs[f"E[1/2 Tr W^{m}] (A={A})"] = {"value": su2_wind(m, beta, A)}
    obs[f"E[G_U({x})]"] = {"value": mean}
    obs[f"Var[G_U({x})]"] = {"value": var}
    return {"tier": "C2", "beta": beta, "A": A, "x": x, "primes": ps, "observables": obs}


# ---------------------------------------------------------- tier D (quantum)
def ring_sizes(primes, K):
    return {p: max(3, int(round(K * math.log(p)))) for p in primes}


def ring_hamiltonian(sizes, flips, eps, t=1.0):
    """Hub site 0; ring p closed on itself, its first site coupled to the hub by eps*t;
    a flipped ring has its closing bond multiplied by -1 (pi flux)."""
    D = 1 + sum(sizes.values())
    H = np.zeros((D, D))
    i0 = 1
    for p, n in sizes.items():
        idx = list(range(i0, i0 + n))
        for a in range(n - 1):
            H[idx[a], idx[a + 1]] = H[idx[a + 1], idx[a]] = -t
        sign = -1.0 if flips[p] else 1.0
        H[idx[-1], idx[0]] = H[idx[0], idx[-1]] = -t * sign
        H[0, idx[0]] = H[idx[0], 0] = -eps * t
        i0 += n
    return H


def tier_D(s, primes, K, eps, kmax, times):
    sizes = ring_sizes(primes, K)
    delta = {p: p ** -s for p in primes}
    mom = np.zeros(kmax + 1)
    ret = np.zeros(len(times), dtype=complex)
    levels0 = {}
    for bits in itertools.product([0, 1], repeat=len(primes)):
        flips = dict(zip(primes, bits))
        w = math.prod(delta[p] if flips[p] else 1 - delta[p] for p in primes)
        H = ring_hamiltonian(sizes, flips, eps)
        ev, V = np.linalg.eigh(H)
        mom += w * np.array([np.sum(ev ** k) for k in range(kmax + 1)])
        amp0 = np.abs(V[0, :]) ** 2
        ret += w * np.array([np.sum(amp0 * np.exp(-1j * ev * tt)) for tt in times])
    obs = {f"E[Tr H^{k}]": {"value": float(mom[k])} for k in range(kmax + 1)}
    for tt, r in zip(times, ret):
        obs[f"E[<hub|exp(-iHt)|hub>] t={tt} (Re)"] = {"value": float(r.real)}
        obs[f"E[<hub|exp(-iHt)|hub>] t={tt} (Im)"] = {"value": float(r.imag)}
    for p, n in sizes.items():  # eps = 0 closed form, single ring
        levels0[str(p)] = {"n": n,
                           "no_flux": sorted(-2 * math.cos(2 * math.pi * k / n) for k in range(n)),
                           "pi_flux": sorted(-2 * math.cos((2 * math.pi * k + math.pi) / n) for k in range(n))}
    return {"tier": "D", "s": s, "K": K, "eps": eps, "primes": primes,
            "ring_sizes": {str(p): n for p, n in sizes.items()},
            "dimension": 1 + sum(sizes.values()),
            "observables": obs, "eps0_ring_levels": levels0}


# ------------------------------------------------------------------ scoring
def score(ref_path, csv_path):
    ref = json.load(open(ref_path))["observables"]
    worst, n = 0.0, 0
    print(f"{'observable':<42} {'measured':>14} {'exact':>14} {'z':>8}")
    for line in open(csv_path):
        if not line.strip() or line.startswith("name"):
            continue
        name, val, err = [c.strip() for c in line.rsplit(",", 2)]
        if name not in ref:
            print(f"{name:<42} (no reference)")
            continue
        val, err, ex = float(val), float(err), ref[name]["value"]
        z = (val - ex) / err if err > 0 else float("inf")
        worst, n = max(worst, abs(z)), n + 1
        print(f"{name:<42} {val:>14.8g} {ex:>14.8g} {z:>8.2f}")
    verdict = "PASS" if worst <= 3 else "FAIL"
    print(f"\n{n} observables, max |z| = {worst:.2f}  ->  {verdict} (threshold 3)")


def score_dist(ref_path, samples_path, thin=1):
    """KS test of G_U samples against the exact discrete law. Markov-chain samples
    must be (nearly) independent: pass --thin >= 2*tau_int."""
    ref = json.load(open(ref_path))
    raw = np.loadtxt(samples_path, ndmin=1)[::thin]
    support = np.array([v for v, _ in ref["G_distribution"]])
    probs = np.array([p for _, p in ref["G_distribution"]])
    order = np.argsort(support)
    support, cdf = support[order], np.cumsum(probs[order])
    # snap each sample to the nearest support point (removes floating-point jitter)
    idx = np.clip(np.searchsorted(support, raw), 1, len(support) - 1)
    left, right = support[idx - 1], support[idx]
    vals = np.sort(np.where(np.abs(raw - left) <= np.abs(raw - right), left, right))
    emp = np.searchsorted(vals, support, side="right") / vals.size
    ks = float(np.max(np.abs(emp - cdf)))
    crit = 1.36 / math.sqrt(vals.size)
    print(f"KS distance = {ks:.5f}   5% critical value ~ {crit:.5f}  ->  "
          f"{'PASS' if ks <= crit else 'FAIL'}   (n = {vals.size})")


# --------------------------------------------------- tier C1 demo (Metropolis)
def demo_z2(s, x, L, sweeps, therm, seed, out_csv, out_samples, prime_cap):
    rng = np.random.default_rng(seed)
    rows = sign_model(s, x, prime_cap)
    betas = z2_betas(s, [r[0] for r in rows], L)
    # links: horizontal h[p][i,j] (i rows 0..L, j cols 0..L-1), vertical v[p][i,j] (i 0..L-1, j 0..L)
    h = {r[0]: np.ones((L + 1, L), dtype=np.int8) for r in rows}
    v = {r[0]: np.ones((L, L + 1), dtype=np.int8) for r in rows}

    def plaq(p, i, j):
        return h[p][i, j] * v[p][i, j + 1] * h[p][i + 1, j] * v[p][i, j]

    def sweep(p):
        b = betas[p]
        for i in range(L + 1):
            for j in range(L):
                s_ = (plaq(p, i - 1, j) if i > 0 else 0) + (plaq(p, i, j) if i < L else 0)
                if rng.random() < math.exp(-2 * b * s_):
                    h[p][i, j] *= -1
        for i in range(L):
            for j in range(L + 1):
                s_ = (plaq(p, i, j - 1) if j > 0 else 0) + (plaq(p, i, j) if j < L else 0)
                if rng.random() < math.exp(-2 * b * s_):
                    v[p][i, j] *= -1

    def wilson(p):  # product of boundary links = product of all plaquettes
        return int(np.prod(h[p][0, :]) * np.prod(h[p][L, :]) * np.prod(v[p][:, 0]) * np.prod(v[p][:, L]))

    G, sig2 = [], []
    for it in range(therm + sweeps):
        for r in rows:
            sweep(r[0])
        if it >= therm:
            sg = {r[0]: wilson(r[0]) for r in rows}
            G.append(sum(lp * (ne + sg[p] * no) for p, lp, no, ne, _ in rows))
            sig2.append(sg[rows[0][0]])
    G = np.array(G)
    sig2 = np.array(sig2, dtype=float)

    def binned_err(a, nb=20):
        m = len(a) // nb
        bm = a[: m * nb].reshape(nb, m).mean(axis=1)
        return bm.std(ddof=1) / math.sqrt(nb)

    p0 = rows[0][0]
    with open(out_csv, "w") as f:
        f.write("name,value,error\n")
        f.write(f"E[G_U({x})],{G.mean()},{binned_err(G)}\n")
        f.write(f"E[sigma_{p0}],{sig2.mean()},{binned_err(sig2)}\n")
    np.savetxt(out_samples, G)
    print(f"wrote {out_csv} and {out_samples}  ({sweeps} sweeps, L={L}, {len(rows)} primes)")


# ---------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--tier", required=True, choices=["A", "B", "C1", "C2", "D"])
    r.add_argument("--s", type=float, default=4.0)
    r.add_argument("--x", type=int, default=100)
    r.add_argument("--xs", type=str, default="10,100,1000,10000")
    r.add_argument("--L", type=int, default=4)
    r.add_argument("--A", type=int, default=4)
    r.add_argument("--beta", type=float, default=2.0)
    r.add_argument("--prime-cap", type=int, default=None)
    r.add_argument("--primes", type=str, default="2,3,5,7")
    r.add_argument("--K", type=float, default=4.0)
    r.add_argument("--eps", type=float, default=0.1)
    r.add_argument("--kmax", type=int, default=12)
    r.add_argument("--times", type=str, default="1,5,20")
    sc = sub.add_parser("score"); sc.add_argument("ref"); sc.add_argument("csv")
    sd = sub.add_parser("score-dist"); sd.add_argument("ref"); sd.add_argument("samples")
    sd.add_argument("--thin", type=int, default=1)
    dz = sub.add_parser("demo-z2")
    dz.add_argument("--s", type=float, default=2.0)
    dz.add_argument("--x", type=int, default=30)
    dz.add_argument("--L", type=int, default=2)
    dz.add_argument("--sweeps", type=int, default=20000)
    dz.add_argument("--therm", type=int, default=500)
    dz.add_argument("--seed", type=int, default=2026)
    dz.add_argument("--prime-cap", type=int, default=None)
    dz.add_argument("--out", default="measurements.csv")
    dz.add_argument("--samples", default="samples.txt")
    a = ap.parse_args()

    if a.cmd == "reference":
        if a.tier == "A":
            ref = tier_A(a.s, [int(v) for v in a.xs.split(",")])
        elif a.tier == "B":
            ref = tier_B(a.s, a.x, a.prime_cap)
        elif a.tier == "C1":
            ref = tier_C1(a.s, a.x, a.L, a.prime_cap)
        elif a.tier == "C2":
            ref = tier_C2(a.beta, a.x, a.A, a.prime_cap)
        else:
            ref = tier_D(a.s, [int(v) for v in a.primes.split(",")], a.K, a.eps, a.kmax,
                         [float(v) for v in a.times.split(",")])
        json.dump(ref, sys.stdout, indent=1)
        print()
    elif a.cmd == "score":
        score(a.ref, a.csv)
    elif a.cmd == "score-dist":
        score_dist(a.ref, a.samples, a.thin)
    else:
        demo_z2(a.s, a.x, a.L, a.sweeps, a.therm, a.seed, a.out, a.samples, a.prime_cap)


if __name__ == "__main__":
    main()
