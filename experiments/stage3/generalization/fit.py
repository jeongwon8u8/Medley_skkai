"""CPU evaluation driver. Training functions receive no test labels."""

import copy
import json
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from study import SEEDS, modules, require, standardize, study

# isort: split
from codl.fusion.residual_fusion import ResidualFusion


def cpu_eeg(factory, x, labels, tr, va, te, ch, seed):
    # CPU version of eeg_only.fit, using the original unmodified EEGOnlyMLP.
    torch.manual_seed(seed)
    net = factory(ch)
    center = labels[tr].mean()
    scale = labels[tr].std(unbiased=False).clamp_min(1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-3)
    best = float("inf")
    for epoch in range(1, 101):
        net.train()
        for idx in torch.as_tensor(
            np.random.default_rng(seed + epoch).permutation(tr)
        ).split(16):
            opt.zero_grad()
            loss = torch.nn.functional.smooth_l1_loss(
                net(x[idx]), (labels[idx] - center) / scale
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            mae = float((center + scale * net(x[va]) - labels[va]).abs().mean())
        if mae < best:
            state = copy.deepcopy(net.state_dict())
            chosen, best = epoch, mae
        if epoch - chosen >= 12:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        return (center + scale * net(x[te])).numpy(), chosen, best


def transform(c, fit):
    """One source cohort, shared raw motor units. No target calibration."""
    x = c.copy()
    for k in (0, 2):
        v = x[fit, k]
        mu, sd = np.nanmean(v), np.nanstd(v)
        require(np.isfinite(mu), "Missing predictor in source")
        x[:, k] = (x[:, k] - mu) / (sd or 1.0)
    return torch.Tensor(np.column_stack([np.nan_to_num(x), np.isnan(x[:, 2])]))


def clinical_fit(mod, c, labels, tr, va, te):
    encoder, prior = mod[:2]
    h = np.full((len(c), 10, 8), np.nan, np.float32)
    p = np.full((len(c), 10), np.nan, np.float32)
    epochs = []
    for j, (a, b) in enumerate(KFold(4, shuffle=True, random_state=7).split(tr)):
        fit, held = tr[a], tr[b]
        sub, stop = train_test_split(fit, test_size=0.2, random_state=7 + j)
        require(not np.intersect1d(fit, np.r_[held, va, te]).size, "inner leakage")
        sx = transform(c, sub)
        epochs.append(
            [prior.fit_mlp(encoder, sx, labels, sub, s, val=stop)[2] for s in SEEDS]
        )
        encode(encoder, prior, c, labels, fit, held, epochs[-1], h, p)
    # Epoch chosen within source training. Validation remains available for fusion.
    outer = np.median(epochs, axis=0).astype(int)
    encode(encoder, prior, c, labels, tr, np.r_[va, te], outer, h, p)
    require(np.isfinite(h).all() and np.isfinite(p).all(), "missing OOF")
    return torch.Tensor(standardize(h, tr)), torch.Tensor(p.mean(1)), outer.tolist()


def encode(encoder, prior, c, y, fit, held, epochs, h, p):
    x = transform(c, fit)
    for i, s in enumerate(SEEDS):
        model, center, *_ = prior.fit_mlp(
            encoder, x, y, fit, s, epochs=int(epochs[i]), tune=False
        )
        with torch.no_grad():
            h[held, i] = model.encode(x[held]).numpy()
            p[held, i] = (model(x[held]) + center).numpy()


def one(job):
    root, out, src, f = job
    _res, uid, arrays, c, y, folds, g = study(root)
    mod = modules(root)
    eeg = mod[2]
    torch.set_num_threads(1)
    t, v, test = folds[f]
    if src == "internal":
        tr, va, te = t, v, test
    else:
        tr, va, te = t[g[t] == src], v[g[v] == src], np.flatnonzero(g != src)
    order = np.r_[tr, va, te]
    require(len(np.unique(order)) == len(order), "split overlap")
    if src != "internal":
        require(set(g[tr]) == set(g[va]) == {src} and src not in g[te], "source")
    labels = torch.full((len(order),), torch.nan)
    labels[: len(tr) + len(va)] = torch.Tensor(y[np.r_[tr, va]])
    tr, va, te = np.split(np.arange(len(order)), [len(tr), len(tr) + len(va)])
    target = order[te]
    pred = {"subject_uid": uid[target]}
    log = []
    if src != "internal":
        h, base, epochs = clinical_fit(mod, c[order], labels, tr, va, te)
        np.savez(
            Path(out) / f"{src}_{f}_base.npz",
            uid=uid[order],
            anchor=base.numpy(),
            n=[len(tr), len(va)],
        )
        pred["clinical"] = base[te].numpy()
        scale = float((labels[tr] - base[tr]).std(unbiased=False).clamp_min(1e-6))
        log.append({"model": "clinical", "epochs": epochs})
    for ch in (7, 20):
        x = torch.Tensor(standardize(arrays[ch][order], tr))
        if src != "internal":
            values = (x, h, labels, base)
            ridge, alpha, *_ = mod[3].ridge(values, (tr, va, te))
            pred[f"ridge{ch}"] = ridge
            log.append({"model": f"ridge{ch}", "alpha": float(alpha)})
        ps, cs = [], []
        for i, s in enumerate(SEEDS):
            p, epoch, score = cpu_eeg(eeg.EEGOnlyMLP, x, labels, tr, va, te, ch, s)
            ps.append(p)
            log.append({"model": f"eeg{ch}", "seed": s, "epoch": epoch, "val": score})
            if src != "internal":
                with tempfile.TemporaryDirectory() as tmp:
                    info = eeg.previous.variants.original.fit(
                        values, (tr, va, te), ch, "concat_residual", s, scale, Path(tmp)
                    )
                    ck = torch.load(
                        Path(tmp) / "checkpoint.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                net = ResidualFusion(ch, False).eval()
                net.load_state_dict(ck["state"])
                with torch.no_grad():
                    cs.append(
                        (
                            base[te]
                            if ck["fallback"]
                            else base[te] + scale * net(x[te], h[te])
                        ).numpy()
                    )
                log.append(
                    {
                        "model": f"concat{ch}",
                        "seed": s,
                        "epoch": info["best_epoch"],
                        "val": info["validation_mae"],
                        "fallback": ck["fallback"],
                    }
                )
            if i == 2:
                require(
                    np.isfinite(ps).all() and np.isfinite(cs).all(), "screen failed"
                )
                pred[f"eeg{ch}_screen"] = np.mean(ps, 0)
                if cs:
                    pred[f"concat{ch}_screen"] = np.mean(cs, 0)
        pred[f"eeg{ch}"] = np.mean(ps, 0)
        if cs:
            pred[f"concat{ch}"] = np.mean(cs, 0)
    path = Path(out) / f"{src}_{f}"
    path.with_suffix(".json").write_text(json.dumps(log))
    pd.DataFrame(pred).to_csv(path.with_suffix(".csv"), index=False)
    print(src, f, "locked", flush=True)


if __name__ == "__main__":
    root, out, n = sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=False)
    jobs = [
        (root, out, src, f)
        for f in range(1, 6)
        for src in ("pd_eeg", "iowa", "internal")
    ]
    with get_context("spawn").Pool(int(n)) as pool:
        for _ in pool.imap_unordered(one, jobs, chunksize=1):
            pass
