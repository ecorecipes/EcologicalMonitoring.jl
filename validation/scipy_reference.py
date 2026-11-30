"""Independent Python/SciPy reference implementations for EcologicalMonitoring.jl models
not directly covered by CRAN unmarked/Distance/marked/secr:

- Multiscale 3-level eDNA occupancy (Nichols et al. 2008; Dorazio & Erickson 2018)
- Pradel (1996) temporal-symmetry CMR
- Jolly-Seber POPAN super-population CMR (Schwarz & Arnason 1996)
- Closed-population CMR M0 and Mb (Otis et al. 1978) with profile-likelihood 95% CI
- Zippin (1956) multinomial removal estimator
- Integrated Population Model (IPM, Besbeas et al. 2002; Schaub & Kery 2021)
- Analytical BACI power and Wald SPRT boundaries/trajectories

Reads test/fixtures/validation/shared_inputs.json and writes
test/fixtures/validation/py_monitoring_reference.json.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "test" / "fixtures" / "validation" / "shared_inputs.json"
OUT_PATH = ROOT / "test" / "fixtures" / "validation" / "py_monitoring_reference.json"


def logistic(x):
    return special.expit(x)


def logit(p):
    return special.logit(p)


def xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def numerical_hessian(f, x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    d = len(x)
    H = np.zeros((d, d), dtype=float)
    f0 = f(x)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps
        H[i, i] = (f(x + ei) - 2.0 * f0 + f(x - ei)) / (eps * eps)
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = eps
            val = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (
                4.0 * eps * eps
            )
            H[i, j] = val
            H[j, i] = val
    return 0.5 * (H + H.T)


def delta_se(transform, x, cov, eps=1e-6):
    y0 = np.asarray(transform(x), dtype=float)
    m = y0.size
    d = len(x)
    J = np.zeros((m, d), dtype=float)
    for j in range(d):
        e = np.zeros(d)
        e[j] = eps
        J[:, j] = (np.asarray(transform(x + e)) - np.asarray(transform(x - e))) / (2.0 * eps)
    V = J @ cov @ J.T
    return np.sqrt(np.maximum(np.diag(V), 0.0))


# 1. Multiscale 3-level eDNA occupancy ------------------------------------------------


def fit_multiscale_edna(Y):
    Y = np.asarray(Y, dtype=int)  # S x J x K
    S, J, K = Y.shape

    def nll(theta):
        psi = logistic(theta[0])
        th = logistic(theta[1])
        p = logistic(theta[2])
        ll = 0.0
        for i in range(S):
            site_det = np.any(Y[i] == 1)
            log_L1 = 0.0
            for j in range(J):
                n1 = int(np.sum(Y[i, j] == 1))
                n0 = K - n1
                lp = xlogy(n1, p) + xlogy(n0, 1.0 - p)
                if n1 > 0:
                    log_L1 += math.log(th) + lp
                else:
                    log_L1 += np.logaddexp(math.log(th) + lp, math.log1p(-th))
            if site_det:
                ll += math.log(psi) + log_L1
            else:
                ll += np.logaddexp(math.log(psi) + log_L1, math.log1p(-psi))
        return -ll

    res = optimize.minimize(nll, [0.0, 0.2, 0.5], method="BFGS", options={"gtol": 1e-10})
    H = numerical_hessian(nll, res.x)
    cov = np.linalg.inv(H)
    tf = lambda x: np.array([logistic(x[0]), logistic(x[1]), logistic(x[2])])
    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    return {
        "psi": float(vals[0]),
        "psi_se": float(ses[0]),
        "theta": float(vals[1]),
        "theta_se": float(ses[1]),
        "p": float(vals[2]),
        "p_se": float(ses[2]),
        "loglik": float(-res.fun),
        "aic": float(2.0 * res.fun + 6.0),
    }


# 2. Pradel (1996) temporal-symmetry CMR ----------------------------------------------


def fit_pradel(H):
    H = np.asarray(H, dtype=int)
    n, T = H.shape
    fst = np.zeros(T, dtype=int)
    lst = np.zeros(T, dtype=int)
    caught = np.zeros(T, dtype=int)
    missed = np.zeros(T, dtype=int)
    alive = np.zeros(T - 1, dtype=int)
    for i in range(n):
        ones = np.where(H[i] == 1)[0]
        if len(ones) == 0:
            continue
        e, l = int(ones[0]), int(ones[-1])
        fst[e] += 1
        lst[l] += 1
        for t in range(e, l + 1):
            if H[i, t] == 1:
                caught[t] += 1
            else:
                missed[t] += 1
            if t < l:
                alive[t] += 1
    n_seen = int(np.sum(fst))

    def nll(theta):
        phi = logistic(theta[0])
        f = math.exp(theta[1])
        p = logistic(theta[2])
        lam = phi + f
        gam = phi / lam
        chi = np.ones(T)
        for t in range(T - 2, -1, -1):
            chi[t] = (1.0 - phi) + phi * (1.0 - p) * chi[t + 1]
        xi = np.ones(T)
        logN = np.zeros(T)
        for t in range(1, T):
            xi[t] = (1.0 - gam) + gam * (1.0 - p) * xi[t - 1]
            logN[t] = logN[t - 1] + math.log(lam)
        m = np.max(logN)
        D = np.sum(np.exp(logN - m) * xi * p)
        ll = -n_seen * (m + math.log(D))
        for t in range(T):
            ll += xlogy(fst[t], xi[t]) + fst[t] * logN[t]
            ll += xlogy(lst[t], chi[t])
            ll += xlogy(caught[t], p) + xlogy(missed[t], 1.0 - p)
            if t < T - 1:
                ll += xlogy(alive[t], phi)
        return -ll

    res = optimize.minimize(
        nll, [logit(0.6), math.log(0.4), logit(0.6)], method="BFGS", options={"gtol": 1e-10}
    )
    cov = np.linalg.inv(numerical_hessian(nll, res.x))

    def tf(x):
        phi = logistic(x[0])
        f = math.exp(x[1])
        p = logistic(x[2])
        lam = phi + f
        return np.array([phi, f, p, lam, phi / lam])

    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    return {
        "phi": float(vals[0]),
        "phi_se": float(ses[0]),
        "f": float(vals[1]),
        "f_se": float(ses[1]),
        "p": float(vals[2]),
        "p_se": float(ses[2]),
        "lambda": float(vals[3]),
        "lambda_se": float(ses[3]),
        "gamma": float(vals[4]),
        "gamma_se": float(ses[4]),
        "loglik": float(-res.fun),
        "aic": float(2.0 * res.fun + 6.0),
    }


# 3. POPAN (Schwarz & Arnason 1996) ---------------------------------------------------


def fit_popan(H):
    H = np.asarray(H, dtype=int)
    n, T = H.shape
    counts = Counter(tuple(int(v) for v in row) for row in H if np.any(row == 1))
    u = sum(counts.values())
    hist_const = -sum(special.gammaln(c + 1.0) for c in counts.values())
    patterns = [(np.array(h, dtype=int), c) for h, c in counts.items()]

    def unpack(theta):
        phi = logistic(theta[0])
        p = logistic(theta[1])
        logits_b = np.concatenate(([0.0], theta[2 : 2 + (T - 1)]))
        b = np.exp(logits_b - special.logsumexp(logits_b))
        N = u + math.exp(theta[2 + (T - 1)])
        return phi, p, b, N

    def nll(theta):
        phi, p, b, N = unpack(theta)
        psi = np.zeros(T)
        psi[0] = b[0]
        for t in range(T - 1):
            psi[t + 1] = psi[t] * (1.0 - p) * phi + b[t + 1]
        chi = np.ones(T)
        for t in range(T - 2, -1, -1):
            chi[t] = (1.0 - phi) + phi * (1.0 - p) * chi[t + 1]
        p0 = 1.0 - np.sum(psi * p)
        if p0 <= 0.0:
            return 1e30
        ll = special.gammaln(N + 1.0) - special.gammaln(N - u + 1.0) + hist_const
        ll += (N - u) * math.log(p0)
        for h, c in patterns:
            ones = np.where(h == 1)[0]
            f, l = int(ones[0]), int(ones[-1])
            lp = math.log(psi[f]) + math.log(p) + math.log(chi[l])
            for t in range(f, l):
                lp += math.log(phi) + (math.log(p) if h[t + 1] == 1 else math.log1p(-p))
            ll += c * lp
        return -ll

    x0 = np.zeros(2 + (T - 1) + 1)
    x0[0] = logit(0.65)
    x0[1] = logit(0.55)
    x0[-1] = math.log(max(0.35 * u, 2.0))
    res = optimize.minimize(nll, x0, method="BFGS", options={"gtol": 1e-10})
    cov = np.linalg.inv(numerical_hessian(nll, res.x))

    def tf(x):
        phi, p, b, N = unpack(x)
        return np.array([N, phi, p])

    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    phi, p, b, N = unpack(res.x)
    return {
        "N": float(vals[0]),
        "N_se": float(ses[0]),
        "phi": float(vals[1]),
        "phi_se": float(ses[1]),
        "p": float(vals[2]),
        "p_se": float(ses[2]),
        "b": [float(v) for v in b],
        "loglik": float(-res.fun),
        "aic": float(2.0 * res.fun + 2.0 * len(x0)),
    }


# 4. Closed CMR M0 & Mb + Removal Zippin ----------------------------------------------


def fit_closed_m0(H):
    H = np.asarray(H, dtype=int)
    M, K = H.shape
    counts = Counter(tuple(int(v) for v in row) for row in H)
    hist_const = -sum(special.gammaln(c + 1.0) for c in counts.values())
    n_tot = int(np.sum(H))

    def nll(theta):
        N = M + math.exp(theta[0])
        p = logistic(theta[1])
        ll = (
            special.gammaln(N + 1.0)
            - special.gammaln(N - M + 1.0)
            + hist_const
            + n_tot * math.log(p)
            + (K * N - n_tot) * math.log1p(-p)
        )
        return -ll

    res = optimize.minimize(
        nll, [math.log(0.3 * M), logit(0.35)], method="BFGS", options={"gtol": 1e-10}
    )
    cov = np.linalg.inv(numerical_hessian(nll, res.x))
    tf = lambda x: np.array([M + math.exp(x[0]), logistic(x[1])])
    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)

    # Exact profile likelihood CI for N
    max_ll = -res.fun
    thresh = max_ll - 0.5 * stats.chi2.ppf(0.95, 1)

    def pll(N):
        p = n_tot / (K * N)
        return (
            special.gammaln(N + 1.0)
            - special.gammaln(N - M + 1.0)
            + hist_const
            + xlogy(n_tot, p)
            + xlogy(K * N - n_tot, 1.0 - p)
        )

    lo = float(M) if pll(float(M)) >= thresh else optimize.brentq(lambda N: pll(N) - thresh, M + 1e-9, vals[0])
    hi_end = vals[0] * 2.0
    while pll(hi_end) >= thresh:
        hi_end *= 2.0
    hi = optimize.brentq(lambda N: pll(N) - thresh, vals[0], hi_end)
    return {
        "N": float(vals[0]),
        "N_se": float(ses[0]),
        "N_ci": [float(lo), float(hi)],
        "p": float(vals[1]),
        "p_se": float(ses[1]),
        "loglik": float(max_ll),
    }


def fit_closed_mb(H):
    H = np.asarray(H, dtype=int)
    M, K = H.shape
    counts = Counter(tuple(int(v) for v in row) for row in H)
    hist_const = -sum(special.gammaln(c + 1.0) for c in counts.values())
    uj = np.zeros(K, dtype=int)
    mj = np.zeros(K, dtype=int)
    for i in range(M):
        first = int(np.where(H[i] == 1)[0][0])
        uj[first] += 1
        for j in range(first + 1, K):
            if H[i, j] == 1:
                mj[j] += 1
    Mj = np.zeros(K, dtype=int)
    for j in range(1, K):
        Mj[j] = Mj[j - 1] + uj[j - 1]
    sum_Mj = int(np.sum(Mj))
    sum_mj = int(np.sum(mj))

    def nll(theta):
        N = M + math.exp(theta[0])
        p = logistic(theta[1])
        c = logistic(theta[2])
        unmarked = K * N - sum_Mj
        ll = (
            special.gammaln(N + 1.0)
            - special.gammaln(N - M + 1.0)
            + hist_const
            + M * math.log(p)
            + (unmarked - M) * math.log1p(-p)
            + sum_mj * math.log(c)
            + (sum_Mj - sum_mj) * math.log1p(-c)
        )
        return -ll

    res = optimize.minimize(
        nll, [math.log(0.3 * M), logit(0.25), logit(0.6)], method="BFGS", options={"gtol": 1e-10}
    )
    cov = np.linalg.inv(numerical_hessian(nll, res.x))
    tf = lambda x: np.array([M + math.exp(x[0]), logistic(x[1]), logistic(x[2])])
    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    return {
        "N": float(vals[0]),
        "N_se": float(ses[0]),
        "p": float(vals[1]),
        "p_se": float(ses[1]),
        "c": float(vals[2]),
        "c_se": float(ses[2]),
        "loglik": float(-res.fun),
    }


def fit_removal(counts):
    y = np.asarray(counts, dtype=int)
    K = len(y)
    T_rem = int(np.sum(y))

    def nll(theta):
        N = T_rem + math.exp(theta[0])
        p = logistic(theta[1])
        ll = special.gammaln(N + 1.0) - special.gammaln(N - T_rem + 1.0)
        for j in range(K):
            ll -= special.gammaln(y[j] + 1.0)
            ll += y[j] * (j * math.log1p(-p) + math.log(p))
        ll += (N - T_rem) * K * math.log1p(-p)
        return -ll

    res = optimize.minimize(
        nll, [math.log(0.25 * T_rem), logit(0.4)], method="BFGS", options={"gtol": 1e-10}
    )
    cov = np.linalg.inv(numerical_hessian(nll, res.x))
    tf = lambda x: np.array([T_rem + math.exp(x[0]), logistic(x[1])])
    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    return {
        "N": float(vals[0]),
        "N_se": float(ses[0]),
        "p": float(vals[1]),
        "p_se": float(ses[1]),
        "loglik": float(-res.fun),
    }


# 5. Integrated Population Model (Besbeas et al. 2002; Schaub & Kery 2021) ------------


def fit_ipm(d):
    counts = np.asarray(d["counts"], dtype=float)
    ad_R = np.asarray(d["adult_released"], dtype=int)
    ad_M = np.asarray(d["adult_recaptures"], dtype=int)
    juv_R = np.asarray(d["juvenile_released"], dtype=int)
    juv_M = np.asarray(d["juvenile_recaptures"], dtype=int)
    broods = np.asarray(d["broods"], dtype=int)
    offspring = np.asarray(d["offspring"], dtype=int)
    r = float(d["fecundity_scale"])
    T = len(counts)
    K = T - 1

    def cjs_ll(R, M, phi_first, phi_rest, p):
        chi_ad = np.ones(K + 1)
        for i in range(K - 1, -1, -1):
            chi_ad[i] = (1.0 - phi_rest) + phi_rest * (1.0 - p) * chi_ad[i + 1]
        ll = 0.0
        for i in range(K):
            Ri = int(R[i])
            if Ri == 0:
                continue
            nr = Ri - int(np.sum(M[i, i:]))
            ll += special.gammaln(Ri + 1.0) - special.gammaln(nr + 1.0)
            acc = phi_first
            for j in range(i, K):
                if j > i:
                    acc *= (1.0 - p) * phi_rest
                qij = acc * p
                mij = int(M[i, j])
                if mij > 0:
                    ll += mij * math.log(qij) - special.gammaln(mij + 1.0)
            chi_i = (1.0 - phi_first) + phi_first * (1.0 - p) * chi_ad[i + 1]
            if nr > 0:
                ll += nr * math.log(chi_i)
        return ll

    def parts(theta):
        phi_j = logistic(theta[0])
        phi_a = logistic(theta[1])
        f = math.exp(theta[2])
        p = logistic(theta[3])
        N1 = math.exp(theta[4])
        lam = phi_a + r * f * phi_j
        N_hat = N1 * (lam ** np.arange(T))
        ll_c = float(np.sum(counts * np.log(N_hat) - N_hat - special.gammaln(counts + 1.0)))
        ll_m = cjs_ll(ad_R, ad_M, phi_a, phi_a, p) + cjs_ll(juv_R, juv_M, phi_j, phi_a, p)
        mu_p = broods * f
        ll_p = float(np.sum(offspring * np.log(mu_p) - mu_p - special.gammaln(offspring + 1.0)))
        return ll_c, ll_m, ll_p

    def nll(theta):
        lc, lm, lp = parts(theta)
        return -(lc + lm + lp)

    x0 = [logit(0.4), logit(0.65), math.log(2.0), logit(0.6), math.log(counts[0])]
    res = optimize.minimize(nll, x0, method="BFGS", options={"gtol": 1e-10})
    cov = np.linalg.inv(numerical_hessian(nll, res.x))

    def tf(x):
        phi_j = logistic(x[0])
        phi_a = logistic(x[1])
        f = math.exp(x[2])
        p = logistic(x[3])
        N1 = math.exp(x[4])
        lam = phi_a + r * f * phi_j
        return np.array([phi_j, phi_a, f, p, N1, lam])

    vals = tf(res.x)
    ses = delta_se(tf, res.x, cov)
    lc, lm, lp = parts(res.x)
    return {
        "phi_j": float(vals[0]),
        "phi_j_se": float(ses[0]),
        "phi_a": float(vals[1]),
        "phi_a_se": float(ses[1]),
        "f": float(vals[2]),
        "f_se": float(ses[2]),
        "p_cmr": float(vals[3]),
        "p_cmr_se": float(ses[3]),
        "N_init": float(vals[4]),
        "N_init_se": float(ses[4]),
        "lambda": float(vals[5]),
        "lambda_se": float(ses[5]),
        "loglik_counts": lc,
        "loglik_cmr": lm,
        "loglik_productivity": lp,
        "loglik": float(lc + lm + lp),
    }


# 6. Analytical BACI power & Wald SPRT ------------------------------------------------


def baci_and_sprt(cfg):
    b = cfg["baci"]
    df = b["n_control"] + b["n_impact"] - 2
    inv_t = 1.0 / b["n_before"] + 1.0 / b["n_after"]
    inv_s = 1.0 / b["n_control"] + 1.0 / b["n_impact"]
    tcrit = stats.t.ppf(1.0 - b["alpha"] / 2.0, df)

    se_paired = math.sqrt(inv_t * b["sigma_obs"] ** 2 * inv_s)
    ncp_p = abs(b["effect_size"]) / se_paired
    pwr_paired = float(stats.nct.sf(tcrit, df, ncp_p) + stats.nct.cdf(-tcrit, df, ncp_p))

    se_unpaired = math.sqrt((inv_t * b["sigma_obs"] ** 2 + 2.0 * b["sigma_site"] ** 2) * inv_s)
    ncp_u = abs(b["effect_size"]) / se_unpaired
    pwr_unpaired = float(stats.nct.sf(tcrit, df, ncp_u) + stats.nct.cdf(-tcrit, df, ncp_u))

    sb = cfg["sprt_bern"]
    a, bt = sb["alpha"], sb["beta"]
    lo, hi = math.log(bt / (1.0 - a)), math.log((1.0 - bt) / a)
    llr_b = []
    acc = 0.0
    dec_b, stop_b = "continue", None
    for i, y in enumerate(sb["observations"], 1):
        acc += math.log(sb["h1"] / sb["h0"]) if y == 1 else math.log((1.0 - sb["h1"]) / (1.0 - sb["h0"]))
        llr_b.append(acc)
        if stop_b is None:
            if acc >= hi:
                dec_b, stop_b = "reject_h0", i
            elif acc <= lo:
                dec_b, stop_b = "accept_h0", i

    sp = cfg["sprt_pois"]
    llr_p = []
    acc = 0.0
    dec_p, stop_p = "continue", None
    for i, y in enumerate(sp["observations"], 1):
        acc += y * math.log(sp["h1"] / sp["h0"]) - (sp["h1"] - sp["h0"])
        llr_p.append(acc)
        if stop_p is None:
            if acc >= hi:
                dec_p, stop_p = "reject_h0", i
            elif acc <= lo:
                dec_p, stop_p = "accept_h0", i

    return {
        "baci_paired_power": pwr_paired,
        "baci_paired_se": se_paired,
        "baci_unpaired_power": pwr_unpaired,
        "baci_unpaired_se": se_unpaired,
        "sprt_lower": lo,
        "sprt_upper": hi,
        "sprt_bern": {"decision": dec_b, "stopping_n": stop_b, "llr": llr_b},
        "sprt_pois": {"decision": dec_p, "stopping_n": stop_p, "llr": llr_p},
    }


def main():
    inp = json.loads(IN_PATH.read_text())
    out = {
        "provenance": {
            "script": "validation/scipy_reference.py",
            "inputs": "test/fixtures/validation/shared_inputs.json",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "multiscale_edna": fit_multiscale_edna(inp["multiscale_edna"]["detections"]),
        "pradel": fit_pradel(inp["open_cmr"]["histories"]),
        "popan": fit_popan(inp["open_cmr"]["histories"]),
        "closed_cmr_m0": fit_closed_m0(inp["closed_cmr_m0"]["histories"]),
        "closed_cmr_mb": fit_closed_mb(inp["closed_cmr_mb"]["histories"]),
        "removal": fit_removal(inp["removal"]["counts"]),
        "ipm": fit_ipm(inp["ipm"]),
        "baci_sprt": baci_and_sprt(inp["baci_sprt"]),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
