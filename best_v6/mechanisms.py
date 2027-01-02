"""Evaluate representation and clinical context on held-out internal predictions."""

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from model.data import cache, work, X, y, groups, S, clinical
from model.anchor import clinical_fit
from inference import holm, tests

out = Path("results")


def study():
    names = ["log_theta_alpha", "log_relative_alpha"]
    targets = S[:, :, [8, 6]].mean(1)
    removals = {"age": [0], "sex": [1], "motor_missing": [2, 3]}
    change = {k: np.zeros(210) for k in removals}
    total = np.zeros((210, 8))
    reps = np.zeros(210, int)
    for i, j in product(range(1, 6), range(4)):
        w = cache("inner01", i, j)
        a, b = w["a"], w["idx"]
        reps[b] += 1
        r = w["v"]
        q = np.load(work / f"controls_{i}_{j}.npz")["best"].mean(0)
        ref = clinical_fit(a, b)[0].mean(0)
        np.testing.assert_allclose(ref, y[b] - r, atol=1e-5, rtol=0)
        for key, cols in removals.items():
            p = clinical_fit(a, b, cols)[0].mean(0)
            change[key][b] += (abs(y[b] - p) - abs(r)) / 4
        x = StandardScaler().fit(X[a]).transform(X)
        lead = Ridge(1e4).fit(x[a], targets[a]).predict(x[b])
        c = clinical(a, np.r_[a, b])
        n = len(a)
        clinical_pred = Ridge(10).fit(c[:n], targets[a]).predict(c[n:])
        gain = abs(r) - abs(r - q)
        total[b] += np.c_[r, q, gain, (gain > 0).astype(float), lead, clinical_pred]
    assert (reps == 4).all()
    tests(change, list(change)).to_csv(out / "anchor_importance.csv", index=False)
    avg = total / 4
    records = []
    links = []
    summary = []
    for cohort in ["all", *np.unique(groups)]:
        ix = groups == cohort if cohort != "all" else np.ones(210, bool)
        for j, name in enumerate(names):
            t = targets[ix, j]
            records.append(
                dict(
                    cohort=cohort,
                    marker=name,
                    n=ix.sum(),
                    lead_r2=r2_score(t, avg[ix, 4 + j]),
                    clinical_r2=r2_score(t, avg[ix, 6 + j]),
                )
            )
            for k, response in enumerate(["residual", "correction", "gain"]):
                rho, p = spearmanr(t, avg[ix, k])
                links.append(
                    dict(cohort=cohort, marker=name, response=response, rho=rho, p=p)
                )
        g = avg[ix, 2]
        hits = total[ix, 3]
        summary.append(
            dict(
                cohort=cohort,
                n=len(g),
                mean_gain=g.mean(),
                median_gain=np.median(g),
                net_better=(g > 0).sum(),
                net_worse=(g < 0).sum(),
                better_all_four=(hits == 4).sum(),
                better_none=(hits == 0).sum(),
                positive_gain=g[g > 0].mean(),
                negative_gain=g[g < 0].mean(),
            )
        )
    assoc = pd.DataFrame(links)
    assoc["p_holm"] = holm(assoc.p)
    for key, df in [
        ("probes", pd.DataFrame(records)),
        ("marker_links", assoc),
        ("benefit", pd.DataFrame(summary)),
    ]:
        df.to_csv(out / (key + ".csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    study()
