"""Distributional (exceedance-curve) learners for left/interval-censored PFAS concentrations.

Every model exposes fit(X, lo, hi[, Z]) and exceed(X, c) -> P(C > c | x) for an array of
thresholds c (ng/L or quotient units). lo/hi are censoring bounds: detects lo == hi > 0,
non-detects lo == 0 < hi (= MDL), partially detected sums/quotients lo < hi.

Z holds privileged training-only tracers (tritium); it is never needed at prediction time.
"""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier, XGBRegressor
from common import dense_prep

EPS = 1e-3


def _xgb_clf(seed, **kw):
    p = dict(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=3, reg_lambda=1.0, random_state=seed, n_jobs=4, verbosity=0)
    p.update(kw)
    return XGBClassifier(**p)


def _aft_fit(X, lo, hi, w=None, sigma=1.0, dist="normal", seed=0, rounds=300, params=None):
    d = xgb.DMatrix(X, missing=np.nan)
    lo = np.where(lo <= 0, 0.0, lo)  # 0 lower bound == left-censored
    d.set_float_info("label_lower_bound", lo)
    d.set_float_info("label_upper_bound", hi)
    if w is not None:
        d.set_weight(w)
    p = dict(objective="survival:aft", eval_metric="aft-nloglik", aft_loss_distribution=dist,
             aft_loss_distribution_scale=sigma, tree_method="hist", learning_rate=0.03, max_depth=3,
             subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0, seed=seed,
             nthread=4, verbosity=0)
    if params:
        p.update(params)
    return xgb.train(p, d, num_boost_round=rounds)


def _aft_mu(bst, X):
    # predict returns exp(mu); mu is the location of ln C
    return np.log(np.maximum(bst.predict(xgb.DMatrix(X, missing=np.nan)), 1e-12))


def _cdf(z, dist):
    if dist == "normal":
        return norm.cdf(z)
    if dist == "logistic":
        return 1.0 / (1.0 + np.exp(-z))
    return 1.0 - np.exp(-np.exp(z))  # extreme (Gumbel min)


# ---------------------------------------------------------------- baselines
class ThresholdClassifiers:
    """One binary classifier per threshold (status-quo approach); monotonicity not enforced."""

    def __init__(self, base, thresholds):
        self.base, self.thr = base, np.asarray(thresholds)

    def fit(self, X, lo, hi, Z=None):
        self.models = {}
        for c in self.thr:
            known = (lo >= c) | (hi < c)
            y = (lo[known] >= c).astype(int)
            if y.sum() < 3 or y.sum() > len(y) - 3:
                self.models[c] = float(y.mean())
            else:
                self.models[c] = clone(self.base).fit(X[known], y)
        return self

    def exceed(self, X, c):
        out = []
        for ci in np.atleast_1d(c):
            m = self.models[min(self.thr, key=lambda t: abs(t - ci))]
            out.append(np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1])
        return np.column_stack(out)


class SubstitutionRegressor:
    """Common practice: substitute ND = MDL/sqrt(2), regress ln C, Gaussian residuals."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, lo, hi, Z=None):
        v = np.where(lo > 0, np.sqrt(np.maximum(lo, EPS) * hi), hi / np.sqrt(2))
        y = np.log(np.maximum(v, EPS))
        self.m = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=3, random_state=self.seed,
                              n_jobs=4, verbosity=0).fit(X, y)
        self.s = np.std(y - self.m.predict(X)) * 1.15  # mild inflation for in-sample residuals
        return self

    def exceed(self, X, c):
        mu = self.m.predict(X)[:, None]
        return 1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu) / self.s)


class HurdleModel:
    """Two-part model: P(detect) x truncated lognormal for detects (ND treated as unaffected)."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, lo, hi, Z=None):
        det = lo > 0
        self.clf = _xgb_clf(self.seed).fit(X, det.astype(int))
        self.mdl = np.median(hi[~det]) if (~det).any() else EPS
        self.reg = _aft_fit(X[det], lo[det], np.maximum(hi[det], lo[det]), sigma=1.0, seed=self.seed)
        mu = _aft_mu(self.reg, X[det])
        self.s = max(np.std(np.log(np.maximum(lo[det], EPS)) - mu), 0.3)
        return self

    def exceed(self, X, c):
        p = self.clf.predict_proba(X)[:, 1][:, None]
        mu = _aft_mu(self.reg, X)[:, None]
        lc = np.log(np.maximum(np.atleast_1d(c), self.mdl))[None, :]
        lm = np.log(self.mdl)
        tail = (1 - norm.cdf((lc - mu) / self.s)) / np.maximum(1 - norm.cdf((lm - mu) / self.s), 1e-9)
        return p * np.clip(tail, 0, 1)


class TobitLinear:
    """Censored lognormal regression with linear location (classical Tobit / AFT)."""

    def fit(self, X, lo, hi, Z=None):
        self.prep = dense_prep().fit(X)
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        llo, lhi = np.log(np.maximum(lo, EPS)), np.log(np.maximum(hi, EPS))
        exact, left = (lo > 0) & np.isclose(lo, hi), lo <= 0
        inter = ~exact & ~left

        def nll(th):
            b, s = th[:-1], np.exp(th[-1])
            mu = A @ b
            ll = np.zeros(len(mu))
            ll[exact] = norm.logpdf((llo[exact] - mu[exact]) / s) - np.log(s)
            ll[left] = norm.logcdf((lhi[left] - mu[left]) / s)
            ll[inter] = np.log(np.maximum(norm.cdf((lhi[inter] - mu[inter]) / s)
                                          - norm.cdf((llo[inter] - mu[inter]) / s), 1e-12))
            return -ll.sum() + 0.5 * 0.1 * (b[1:] ** 2).sum()

        th0 = np.zeros(A.shape[1] + 1)
        self.th = minimize(nll, th0, method="L-BFGS-B").x
        return self

    def exceed(self, X, c):
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        mu = (A @ self.th[:-1])[:, None]
        return 1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu) / np.exp(self.th[-1]))


class XGBAFT:
    """Interval-censored gradient-boosted AFT (Barnwal et al. 2022); homoscedastic scale.

    monotone=True imposes the hydrogeological sign prior MONOTONE on the location function.
    """

    def __init__(self, sigma=1.2, dist="normal", seed=0, monotone=False):
        self.sigma, self.dist, self.seed, self.monotone = sigma, dist, seed, monotone

    def fit(self, X, lo, hi, Z=None):
        params = {"monotone_constraints": MONOTONE} if self.monotone else None
        self.bst = _aft_fit(X, lo, hi, sigma=self.sigma, dist=self.dist, seed=self.seed, params=params)
        return self

    def exceed(self, X, c):
        mu = _aft_mu(self.bst, X)[:, None]
        return 1 - _cdf((np.log(np.atleast_1d(c))[None, :] - mu) / self.sigma, self.dist)


# Hydrogeological prior on the sign of each covariate's effect on ln C (0 = unconstrained):
# depth, popdensity, septic N, distance to sites, urban, depth to water, recharge, clay
MONOTONE = "(-1,1,1,-1,1,-1,0,0)"


class SurvivalForest:
    """Random survival forest / Cox boosting on the reversed log-concentration scale."""

    def __init__(self, kind="rsf", seed=0):
        self.kind, self.seed, self.ref = kind, seed, np.log(1e5)

    def fit(self, X, lo, hi, Z=None):
        from sksurv.ensemble import (ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis,
                                     RandomSurvivalForest)
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv
        self.imp = SimpleImputer(strategy="median").fit(X)
        event = lo > 0
        c = np.where(event, np.sqrt(np.maximum(lo, EPS) * hi), hi)  # interval -> geometric midpoint
        t = self.ref - np.log(np.maximum(c, EPS))
        y = Surv.from_arrays(event, t)
        if self.kind == "rsf":
            self.m = RandomSurvivalForest(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                          random_state=self.seed, n_jobs=4)
        elif self.kind == "est":
            self.m = ExtraSurvivalTrees(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                        random_state=self.seed, n_jobs=4)
        elif self.kind == "coxnet":
            self.prep = dense_prep().fit(X)
            self.m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[0.01], fit_baseline_model=True)
        else:
            self.m = GradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                      subsample=0.8, random_state=self.seed)
        self.m.fit(self._tx(X), y)
        return self

    def _tx(self, X):
        return self.prep.transform(X) if self.kind == "coxnet" else self.imp.transform(X)

    def exceed(self, X, c, chunk=20000):
        """P(C > c) = P(T < t) with t = ref - ln c, from the step survival function of T."""
        t = self.ref - np.log(np.atleast_1d(c))
        if self.kind in ("gbsa", "coxnet"):
            # Cox-type: S(t|x) = S0(t) ** exp(eta(x)); evaluate S0 only at the requested t
            bm = self.m._get_baseline_model(None) if self.kind == "coxnet" else self.m._get_baseline_model()
            sx, sy = bm.baseline_survival_.x, bm.baseline_survival_.y
            j = np.searchsorted(sx, t, side="right") - 1
            s0 = np.where(j < 0, 1.0, sy[np.clip(j, 0, None)])
            eta = self.m.predict(self._tx(X))
            return 1 - s0[None, :] ** np.exp(eta)[:, None]
        times = self.m.unique_times_
        # right-continuous step function: S(t) = value at the last unique time <= t, 1 before the first
        idx = np.searchsorted(times, t, side="right") - 1
        out = []
        for s in range(0, len(X), chunk):
            S = self.m.predict_survival_function(self._tx(X[s:s + chunk]), return_array=True)
            Sv = np.where(idx[None, :] < 0, 1.0, S[:, np.clip(idx, 0, None)])
            out.append(1 - Sv)
        return np.vstack(out)


# ---------------------------------------------------------------- proposed
class BoostedCureModel:
    """Mixture-cure censored model fitted by EM with gradient-boosted learners.

    P(C > c | x) = pi(x) * [1 - F((ln c - mu(x)) / sigma)]
    pi(x): probability that the well is PFAS-impacted (incidence); unimpacted wells are the
    'cured' fraction whose concentration is effectively zero. Non-detects contribute
    (1 - pi) + pi * F((ln MDL - mu) / sigma), so they may be impacted-but-below-MDL.

    privileged=True: the E-step uses a teacher incidence model that additionally sees
    tritium (water-age tracer, training only); a student incidence model on x alone is then
    distilled from the teacher's posterior responsibilities.
    """

    def __init__(self, sigma=1.0, n_iter=8, privileged=False, seed=0, dist="normal"):
        self.sigma, self.n_iter, self.priv, self.seed, self.dist = sigma, n_iter, privileged, seed, dist

    @staticmethod
    def _soft_fit(model, X, w):
        """Fit a classifier to soft labels via duplicated rows with weights w and 1 - w."""
        Xa = np.vstack([X, X])
        ya = np.r_[np.ones(len(X)), np.zeros(len(X))]
        wa = np.r_[w, 1 - w]
        keep = wa > 1e-6
        return model.fit(Xa[keep], ya[keep], sample_weight=wa[keep])

    def fit(self, X, lo, hi, Z=None):
        det = lo > 0
        XT = np.column_stack([X, Z]) if (self.priv and Z is not None) else X
        w = np.where(det, 1.0, 0.3)
        for it in range(self.n_iter):
            inc = self._soft_fit(_xgb_clf(self.seed, n_estimators=200), XT, w)
            self.aft = _aft_fit(X, lo, hi, w=np.maximum(w, 1e-3), sigma=self.sigma, dist=self.dist,
                                seed=self.seed, rounds=250)
            pi = np.clip(inc.predict_proba(XT)[:, 1], 1e-4, 1 - 1e-4)
            mu = _aft_mu(self.aft, X)
            F = _cdf((np.log(np.maximum(hi, EPS)) - mu) / self.sigma, self.dist)
            w_new = np.where(det, 1.0, pi * F / ((1 - pi) + pi * F))
            if np.max(np.abs(w_new - w)) < 1e-3:
                w = w_new
                break
            w = w_new
        self.w_ = w
        # student incidence on national covariates only (identical to teacher when not privileged)
        self.inc = self._soft_fit(_xgb_clf(self.seed, n_estimators=200), X, w) if self.priv else inc
        return self

    def incidence(self, X):
        return self.inc.predict_proba(X)[:, 1]

    def exceed(self, X, c):
        pi = self.incidence(X)[:, None]
        mu = _aft_mu(self.aft, X)[:, None]
        return pi * (1 - _cdf((np.log(np.atleast_1d(c))[None, :] - mu) / self.sigma, self.dist))


class CensoredSuperLearner:
    """Stacked exceedance curves: convex weights over base censored learners.

    Weights minimise the threshold-integrated Brier score of out-of-fold exceedance
    probabilities over wells whose exceedance status is known at each threshold (a censored
    observation contributes only where its interval lies wholly on one side of c). A convex
    combination of monotone exceedance curves is itself monotone, so coherence across
    regulatory thresholds is preserved by construction.
    """

    def __init__(self, library, grid, inner_splitter, seed=0):
        self.library, self.grid, self.inner, self.seed = library, np.asarray(grid, float), inner_splitter, seed

    def fit(self, X, lo, hi, Z=None, groups=None):
        names = list(self.library)
        P = np.zeros((len(names), len(X), len(self.grid)))
        for tr, te in self.inner(X, lo, groups):
            for m, n in enumerate(names):
                mdl = clone_learner(self.library[n]).fit(X[tr], lo[tr], hi[tr], None if Z is None else Z[tr])
                P[m][te] = mdl.exceed(X[te], self.grid)
        known = (lo[:, None] >= self.grid[None, :]) | (hi[:, None] < self.grid[None, :])
        Y = (lo[:, None] >= self.grid[None, :]).astype(float)
        A = P[:, known].T  # (n_known_pairs, n_models)
        b = Y[known]
        # equal total weight per threshold
        wt = (1.0 / known.sum(0))[np.nonzero(known)[1]]
        f = lambda w: np.sum(wt * (A @ w - b) ** 2)
        g = lambda w: 2 * A.T @ (wt * (A @ w - b))
        k = len(names)
        res = minimize(f, np.full(k, 1 / k), jac=g, method="SLSQP", bounds=[(0, 1)] * k,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
        self.weights_ = dict(zip(names, np.round(res.x, 4)))
        self.fitted_ = {n: clone_learner(self.library[n]).fit(X, lo, hi, Z) for n in names}
        return self

    def exceed(self, X, c):
        use = [n for n in self.fitted_ if self.weights_[n] > 1e-3]
        out = sum(self.weights_[n] * self.fitted_[n].exceed(X, c) for n in use)
        return out / sum(self.weights_[n] for n in use)


def clone_learner(m):
    import copy
    return copy.deepcopy(m)


class TobitSpline(TobitLinear):
    """Censored additive model: cubic B-spline basis per covariate + ridge penalty (censored GAM)."""

    def __init__(self, n_knots=5, l2=3.0):
        self.n_knots, self.l2 = n_knots, l2

    def _basis(self, X, fit=False):
        from sklearn.preprocessing import SplineTransformer
        Xd = self.prep.transform(X)
        if fit:
            self.spl = SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="linear").fit(Xd)
        return self.spl.transform(Xd)

    def fit(self, X, lo, hi, Z=None):
        self.prep = dense_prep().fit(X)
        B = self._basis(X, fit=True)
        self.bm, self.bs = B.mean(0), B.std(0) + 1e-9
        A = np.column_stack([np.ones(len(X)), (B - self.bm) / self.bs])
        self.th = _censored_normal_fit(A, lo, hi, self.l2)
        return self

    def location(self, X):
        A = np.column_stack([np.ones(len(X)), (self._basis(X) - self.bm) / self.bs])
        return A @ self.th[:-1]

    def exceed(self, X, c):
        mu = self.location(X)[:, None]
        return 1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu) / np.exp(self.th[-1]))


def _censored_normal_fit(A, lo, hi, l2):
    llo, lhi = np.log(np.maximum(lo, EPS)), np.log(np.maximum(hi, EPS))
    exact, left = (lo > 0) & np.isclose(lo, hi), lo <= 0
    inter = ~exact & ~left

    def nll(th):
        b, s = th[:-1], np.exp(th[-1])
        mu = A @ b
        z_lo, z_hi = (llo - mu) / s, (lhi - mu) / s
        ll = np.zeros(len(mu))
        ll[exact] = norm.logpdf(z_lo[exact]) - np.log(s)
        ll[left] = norm.logcdf(z_hi[left])
        ll[inter] = np.log(np.maximum(norm.cdf(z_hi[inter]) - norm.cdf(z_lo[inter]), 1e-12))
        return -ll.sum() + 0.5 * l2 * (b[1:] ** 2).sum()

    return minimize(nll, np.zeros(A.shape[1] + 1), method="L-BFGS-B").x


class HybridTobitAFT:
    """Hybrid: censored-GAM (spline Tobit) backbone as offset + shallow monotone boosted AFT residual.

    ln C = g_spline(x) + f_trees(x) + sigma * eps, with f_trees grown on the censored AFT
    likelihood starting from the backbone margin and constrained by the hydrogeological sign prior.
    """

    def __init__(self, rounds=150, depth=2, seed=0, monotone=True, backbone="spline"):
        self.rounds, self.depth, self.seed, self.monotone, self.backbone = rounds, depth, seed, monotone, backbone

    def fit(self, X, lo, hi, Z=None):
        self.base = (TobitSpline() if self.backbone == "spline" else TobitLinear()).fit(X, lo, hi)
        self.sigma = float(np.exp(self.base.th[-1]))
        d = xgb.DMatrix(X, missing=np.nan)
        d.set_float_info("label_lower_bound", np.where(lo <= 0, 0.0, lo))
        d.set_float_info("label_upper_bound", hi)
        d.set_base_margin(self._mu0(X))
        p = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=self.sigma,
                 tree_method="hist", learning_rate=0.03, max_depth=self.depth, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=10, reg_lambda=5.0, seed=self.seed, nthread=4,
                 verbosity=0)
        if self.monotone:
            p["monotone_constraints"] = MONOTONE
        self.bst = xgb.train(p, d, num_boost_round=self.rounds)
        return self

    def _mu0(self, X):
        if isinstance(self.base, TobitSpline):
            return self.base.location(X)
        A = np.column_stack([np.ones(len(X)), self.base.prep.transform(X)])
        return A @ self.base.th[:-1]

    def location(self, X):
        d = xgb.DMatrix(X, missing=np.nan)
        d.set_base_margin(self._mu0(X))
        return self.bst.predict(d, output_margin=True)

    def exceed(self, X, c):
        mu = self.location(X)[:, None]
        return 1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu) / self.sigma)


class TobitHetero(TobitLinear):
    """Heteroscedastic Tobit: ln C ~ N(a^T z, exp(g^T z)^2) with interval censoring (ridge on a, g)."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, lo, hi, Z=None):
        self.prep = dense_prep().fit(X)
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        p = A.shape[1]
        llo, lhi = np.log(np.maximum(lo, EPS)), np.log(np.maximum(hi, EPS))
        exact, left = (lo > 0) & np.isclose(lo, hi), lo <= 0
        inter = ~exact & ~left

        def nll(th):
            a, g = th[:p], th[p:]
            mu, s = A @ a, np.exp(A @ g)
            zl, zh = (llo - mu) / s, (lhi - mu) / s
            ll = np.zeros(len(mu))
            ll[exact] = norm.logpdf(zl[exact]) - np.log(s[exact])
            ll[left] = norm.logcdf(zh[left])
            ll[inter] = np.log(np.maximum(norm.cdf(zh[inter]) - norm.cdf(zl[inter]), 1e-12))
            return -ll.sum() + 0.5 * self.l2 * ((a[1:] ** 2).sum() + (g[1:] ** 2).sum())

        th0 = np.zeros(2 * p)
        th0[p] = np.log(1.5)
        self.th = minimize(nll, th0, method="L-BFGS-B").x
        self.p = p
        return self

    def exceed(self, X, c):
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        mu, s = A @ self.th[:self.p], np.exp(A @ self.th[self.p:])
        return 1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu[:, None]) / s[:, None])


class CureTobit(TobitLinear):
    """Linear mixture-cure Tobit: P(C>c) = pi(x) [1 - Phi((ln c - mu(x))/sigma)], pi logistic, mu linear."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, lo, hi, Z=None):
        from scipy.special import expit, log_expit
        self.prep = dense_prep().fit(X)
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        p = A.shape[1]
        llo, lhi = np.log(np.maximum(lo, EPS)), np.log(np.maximum(hi, EPS))
        exact, left = (lo > 0) & np.isclose(lo, hi), lo <= 0
        inter = ~exact & ~left

        def nll(th):
            b, a, s = th[:p], th[p:2 * p], np.exp(th[-1])
            eta, mu = A @ b, A @ a
            lp, l1p = log_expit(eta), log_expit(-eta)
            zl, zh = (llo - mu) / s, (lhi - mu) / s
            ll = np.zeros(len(mu))
            ll[exact] = lp[exact] + norm.logpdf(zl[exact]) - np.log(s)
            ll[left] = np.logaddexp(l1p[left], lp[left] + norm.logcdf(zh[left]))
            ll[inter] = lp[inter] + np.log(np.maximum(norm.cdf(zh[inter]) - norm.cdf(zl[inter]), 1e-12))
            return -ll.sum() + 0.5 * self.l2 * ((b[1:] ** 2).sum() + (a[1:] ** 2).sum())

        th0 = np.zeros(2 * p + 1)
        th0[p] = np.log(np.median(lo[lo > 0])) if (lo > 0).any() else 0.0
        self.th = minimize(nll, th0, method="L-BFGS-B").x
        self.p = p
        self._expit = expit
        return self

    def exceed(self, X, c):
        A = np.column_stack([np.ones(len(X)), self.prep.transform(X)])
        pi = self._expit(A @ self.th[:self.p])[:, None]
        mu = (A @ self.th[self.p:2 * self.p])[:, None]
        return pi * (1 - norm.cdf((np.log(np.atleast_1d(c))[None, :] - mu) / np.exp(self.th[-1])))


class CoherentSuperLearner(CensoredSuperLearner):
    """Deployable coherent super learner (validated as "SL-mixed-R" in 12_coherent_super_learner).

    The library mixes censored learners (monotone curves) with per-threshold classifiers fitted on
    the grid. Convex weights minimise the same status-known, threshold-integrated Brier score on
    network-grouped inner folds; the combined curve is then rearranged to be non-increasing over
    the grid (plus any requested thresholds). Only members with weight > min_weight are refitted
    on the full data, and their weights are renormalised.
    """

    def __init__(self, library, grid, inner_splitter, seed=0, min_weight=1e-3):
        super().__init__(library, grid, inner_splitter, seed)
        self.min_weight = min_weight

    def fit(self, X, lo, hi, Z=None, groups=None):
        names = list(self.library)
        P = np.zeros((len(names), len(X), len(self.grid)))
        for tr, te in self.inner(X, lo, groups):
            for m, n in enumerate(names):
                mdl = clone_learner(self.library[n]).fit(X[tr], lo[tr], hi[tr], None if Z is None else Z[tr])
                P[m][te] = mdl.exceed(X[te], self.grid)
        known = (lo[:, None] >= self.grid[None, :]) | (hi[:, None] < self.grid[None, :])
        Y = (lo[:, None] >= self.grid[None, :]).astype(float)
        A, b = P[:, known].T, Y[known]
        wt = (1.0 / known.sum(0))[np.nonzero(known)[1]]
        k = len(names)
        res = minimize(lambda w: np.sum(wt * (A @ w - b) ** 2), np.full(k, 1 / k),
                       jac=lambda w: 2 * A.T @ (wt * (A @ w - b)), method="SLSQP", bounds=[(0, 1)] * k,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
        self.weights_ = dict(zip(names, np.round(res.x, 4)))
        use = [n for n in names if self.weights_[n] > self.min_weight]
        tot = sum(self.weights_[n] for n in use)
        self.used_ = {n: self.weights_[n] / tot for n in use}
        self.fitted_ = {n: clone_learner(self.library[n]).fit(X, lo, hi, Z) for n in use}
        return self

    def exceed(self, X, c):
        c = np.atleast_1d(np.asarray(c, float))
        full = np.union1d(self.grid, c)
        P = sum(w * self.fitted_[n].exceed(X, full) for n, w in self.used_.items())
        P = -np.sort(-P, axis=1)  # decreasing rearrangement over thresholds
        return P[:, np.searchsorted(full, c)]
