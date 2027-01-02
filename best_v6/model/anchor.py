import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from .data import C, groups, y

g = groups


def preprocess(a, b):
    def make(ix):
        c = C[ix].copy()
        c[:, 0] = (c[:, 0] - C[a, 0].mean()) / C[a, 0].std()
        for key in np.unique(g[a]):
            v = C[a[g[a] == key], 2]
            mask = g[ix] == key
            c[mask, 2] = np.nan_to_num((c[mask, 2] - np.nanmean(v)) / np.nanstd(v))
        return c

    return make(a), make(b)


def clinical_fit(a, b, remove=()):
    A, B = preprocess(a, b)
    A[:, list(remove)] = 0
    B[:, list(remove)] = 0
    torch.manual_seed(7)
    params = []
    for m, n in [(4, 16), (16, 8), (8, 1)]:
        for shape in [(10, m, n), (10, 1, n)]:
            params.append(
                torch.nn.Parameter(torch.empty(shape).uniform_(-(m**-0.5), m**-0.5))
            )

    def net(x):
        w, b, u, c, v, d = params
        return ((torch.nn.functional.gelu(x @ w + b) @ u + c) @ v + d).squeeze(-1)

    xx = torch.tensor(A, dtype=torch.float32)
    yy = torch.tensor(y[a] - y[a].mean(), dtype=torch.float32)
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.01)
    history = []
    for epoch in range(80):
        opt.zero_grad()
        loss = ((net(xx) - yy) ** 2).mean(1)
        history.append(loss.detach().numpy())
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        pred = net(torch.tensor(B, dtype=torch.float32)).numpy() + y[a].mean()
    return pred, np.array(history)


def split(a, folds=4):
    return StratifiedKFold(folds, shuffle=True, random_state=42).split(a, groups[a])


def predict(a, b):
    v, h = clinical_fit(a, b)
    oof = np.zeros((10, len(a)))
    for tr, va in split(a):
        oof[:, va] = clinical_fit(a[tr], a[va])[0]
    return np.column_stack([oof, v]), h
