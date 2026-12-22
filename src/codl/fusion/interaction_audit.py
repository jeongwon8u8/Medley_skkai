"""Dual8 controls. Only training targets are arguments of the estimators."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq
from .kernel_residual import center, dual, gram, smoother


def standard(x, n):
    return center(x, n) / np.maximum(x[:n].std(0), 1e-10)


def cross(p, c):
    return (p[:, :, None] * c[:, None, :]).reshape(len(c), -1)


def permute(c, cohorts, blocks, rng):
    """Random derangement within each cohort and requested split, no anchor input."""
    changed = c.copy()
    for block in blocks:
        for label in np.unique(cohorts[block]):
            idx = block[cohorts[block] == label]
            if len(idx) < 2:
                raise ValueError("Cannot shuffle a singleton")
            order = rng.permutation(idx)
            while np.any(idx == order):
                order = rng.permutation(idx)
            changed[idx] = c[order]
    return changed


def channel_basis(eeg, n):
    scores = []
    for x in eeg.transpose(1, 0, 2):
        x = center(x, n)
        _, s, v = np.linalg.svd(x[:n], full_matrices=False)
        scores.append((s[1], x @ v[:2].T))
    extra = int(np.argmax([a for a, b in scores]))
    return standard(
        np.column_stack([v[:, 0] for _, v in scores] + [scores[extra][1][:, 1]]), n
    )


def clinical_basis(x, c, n):
    u, s, _ = np.linalg.svd(center(x, n)[:n].T @ center(c, n)[:n], full_matrices=False)
    return standard(x @ u[:, s > 1e-9], n)


@dataclass
class Estimate:
    main: np.ndarray
    delta: np.ndarray
    w: np.ndarray
    u: np.ndarray
    meta: dict

    @property
    def prediction(self):
        return self.main + self.delta


class Residual:
    """An offset in the original dual solver implements shrinkage toward Ridge."""

    def __init__(self, x, r, alpha):
        self.n = len(r)
        self.x = center(x, self.n)
        self.r = r
        self.k = gram(self.x, self.n)
        self.alpha = alpha
        self.eye = np.eye(self.n)
        self.h0 = self.hat(alpha)
        self.ref = self.main(alpha)

    def hat(self, a):
        k = self.k[: self.n, : self.n]
        return solve(k + self.eye * a, k, assume_a="pos")

    def main(self, a):
        p, df = smoother(self.k, self.r, a)
        w = self.x[: self.n].T @ (self.r - p[: self.n]) / a
        return Estimate(
            p, np.zeros(len(p)), w, np.empty(0), dict(alpha=float(a), df=df)
        )

    def matched(self, df):
        eig = np.maximum(0, np.linalg.eigvalsh(self.k[: self.n, : self.n]))
        a = brentq(lambda v: 1 + np.sum(eig / (v + eig)) - df, 1e-6, 1e10)
        return self.main(a)

    def fit(self, z, a, t, mode="joint", profile=None, ratio=0.0):
        n = self.n
        z = center(z, n)
        penalties = np.ones(z.shape[1]) * t
        if profile is not None:
            penalties *= np.tile(profile, z.shape[1] // len(profile))
        scaled = z * np.sqrt(t / penalties)
        g = a * ratio
        prior = g / (a + g)
        offset = prior * (self.ref.main - self.r.mean())
        if mode == "interaction":
            delta, df = smoother(gram(scaled, n), self.r, t)
            delta -= self.r.mean()
            main = np.full(len(z), self.r.mean())
            w = np.zeros_like(self.ref.w)
        else:
            if mode == "fixed" and (a != self.alpha or ratio):
                raise ValueError("frozen alpha")
            p, delta, m = dual(
                self.x, scaled, self.r - offset[:n], a + g, t, freeze=mode == "fixed"
            )
            main = p - delta + offset
            df = m["df"]
            if ratio:
                # tr(H + (I-H) prior H0), excluding the unpenalized mean.
                k = self.k[:n, :n] / (a + g) + scaled[:n] @ scaled[:n].T / t
                df += prior * np.trace(solve(self.eye + k, self.h0, assume_a="pos"))
            # At small penalties subtracting a near-interpolating fitted value
            # loses significant digits. Recover the dual residual directly.
            if mode == "fixed":
                err = self.r - (main + delta)[:n]
            else:
                k = self.k[:n, :n] / (a + g) + scaled[:n] @ scaled[:n].T / t
                err = solve(
                    self.eye + k, self.r - self.r.mean() - offset[:n], assume_a="pos"
                )
            w = (
                self.ref.w
                if mode == "fixed"
                else (self.x[:n].T @ err + g * self.ref.w) / (a + g)
            )
        if mode == "interaction":
            err = self.r - (main + delta)[:n]
        u = z[:n].T @ err / penalties
        if not np.allclose(z @ u, delta, atol=1e-6) or not np.allclose(
            self.x @ w + self.r.mean(), main, atol=1e-6
        ):
            raise ArithmeticError("component reconstruction")
        return Estimate(
            main,
            delta,
            w,
            u,
            dict(
                alpha=float(a),
                t=float(t),
                df=float(df),
                profile=profile,
                attraction=float(g),
                mode=mode,
            ),
        )

    def apply(self, estimate, z):
        """An inference perturbation must never refit coefficients."""
        return Estimate(
            estimate.main,
            center(z, self.n) @ estimate.u,
            estimate.w,
            estimate.u,
            estimate.meta,
        )
