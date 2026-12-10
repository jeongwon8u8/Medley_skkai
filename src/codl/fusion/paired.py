"""MoCA prediction-level fusion on frozen subject features."""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


def tuned(x, y, tr, va, alphas, offset=None):
    """Choose alpha in MoCA units. Only the training rows fit scaler and model."""
    sc = StandardScaler().fit(x[tr])
    z = np.nan_to_num(sc.transform(x), nan=0.0)
    best = np.inf
    for a in alphas:
        m = Ridge(alpha=float(a)).fit(z[tr], y[tr])
        val = m.predict(z[va])
        if offset is not None:
            val += offset[va]
        loss = np.abs(y[va] - val).mean()
        if loss < best:
            best = loss
            model = m
    return model, z


def contributions(model, z, nch):
    return (z * model.coef_).reshape(len(z), nch, -1).sum(2)


def crossfit(x, y, tr, nch, seed, alphas):
    """No outer validation/test data or inner held-out target enters its prediction."""
    oof = np.full(len(x), np.nan)
    parts = np.zeros((len(x), nch))
    for j, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(tr)):
        train, hold = tr[a], tr[b]
        sub, val = train_test_split(train, test_size=0.2, random_state=seed * 10 + j)
        model, _ = tuned(x, y, sub, val, alphas)
        sc = StandardScaler().fit(x[train])
        model.fit(np.nan_to_num(sc.transform(x[train])), y[train])
        z = np.nan_to_num(sc.transform(x[hold]))
        oof[hold] = model.predict(z)
        if nch:
            parts[hold] = contributions(model, z, nch)
    return oof, parts


class Select(nn.Module):
    def __init__(self, dim, channels, static=False):
        super().__init__()
        self.static = static
        self.gate = nn.Sequential(nn.Linear(dim, 8), nn.GELU(), nn.Linear(8, channels))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, c, parts):
        w = self.gate(torch.zeros_like(c) if self.static else c).softmax(
            1
        ) * parts.size(1)
        return ((w - 1) * parts).sum(1), w


def select(c, parts, base, y, tr, va, seed, cfg, static):
    torch.manual_seed(seed)
    net = Select(c.shape[1], parts.shape[1], static)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"]
    )
    gen = torch.Generator().manual_seed(seed)
    c, parts, base, y = [
        torch.tensor(v, dtype=torch.float32) for v in (c, parts, base, y)
    ]
    scale = y[tr].std(unbiased=False).clamp_min(1e-6)
    best = float("inf")
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            net.train()
            for idx in torch.tensor(tr)[torch.randperm(len(tr), generator=gen)].split(
                cfg["batch_size"]
            ):
                opt.zero_grad()
                delta, _ = net(c[idx], parts[idx])
                loss = (((base[idx] + delta - y[idx]) / scale) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    net.parameters(), cfg["clip"], error_if_nonfinite=True
                )
                opt.step()
        net.eval()
        with torch.no_grad():
            delta, w = net(c, parts)
            mae = (base[va] + delta[va] - y[va]).abs().mean().item()
            if mae < best:
                best = mae
                saved = epoch
                chosen = (delta.numpy().copy(), w.numpy().copy(), saved)
            if epoch - saved >= cfg["patience"]:
                break
    return chosen


def compare(e, c, y, tr, va, te, nch, seed, cfg, alphas):
    """A and B share training policy. C changes A's EEG channel weights only."""
    out = {}
    info = {}
    for key, x in [("EEG", e), ("Clinical", c), ("Concat", np.column_stack([e, c]))]:
        model, z = tuned(x, y, tr, va, alphas)
        info[key] = float(model.alpha)
        out[key] = model.predict(z)
        if key == "EEG":
            parts = contributions(model, z, nch)
    for key, ref, x, other in [("A", "EEG", e, c), ("B", "Clinical", c, e)]:
        held, inner = crossfit(x, y, tr, nch if key == "A" else 0, seed, alphas)
        target = y.copy()
        target[tr] -= held[tr]
        adjust, z = tuned(other, target, tr, va, alphas, out[ref])
        info[key] = float(adjust.alpha)
        out[key] = out[ref] + adjust.predict(z)
        if key == "A":
            parts[tr] = inner[tr]
            # OOF base on training rows; the clinical term stays fixed during selection.
            base = out[key].copy()
            base[tr] = held[tr] + adjust.predict(z[tr])
            for label in ["C", "Static"]:
                delta, w, epoch = select(
                    z, parts, base, y, tr, va, seed, cfg, label == "Static"
                )
                out[label] = out["A"] + delta
                info[label + "_epoch"] = epoch
                if label == "C":
                    weights = w[te]
    return {k: v[te] for k, v in out.items()}, info, weights
