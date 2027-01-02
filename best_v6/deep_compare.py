"""Nested early stopping and full-train refit for EEGNet/CEEDNet."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from model.data import C, cache, groups, ids, work, y
from model.pipeline import save
from reference_data import modules, root


def partition(a):
    return train_test_split(a, test_size=26, stratify=groups[a], random_state=42)


def run():
    torch.set_num_threads(4)
    _, _, _, e, c = modules()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = e.load_all(root)
    assert set(data) == set(ids)
    inputs = ["age", "sex", "motor"]
    rows = {u: dict(zip(inputs, row[:3])) for u, row in zip(ids, C)}
    target = dict(zip(ids, y))

    def uid(a):
        return [ids[t] for t in a]

    for i in range(1, 6):
        for j in range(4):
            w = cache("inner01", i, j)
            a, b = w["a"], w["idx"]
            tr, va = partition(a)
            for count in range(-1, 4):
                m = e if count < 0 else c
                name = "B3" if count < 0 else "B4_" + str(count)
                for seed in range(3):
                    file = work / f"cnn_{name}_{i}_{j}_{seed}.npz"
                    if file.exists():
                        continue
                    start = monotonic()
                    cfg = SimpleNamespace(
                        inputs=inputs[: max(count, 0)],
                        epochs=100,
                        lr=0.001,
                        patience=10,
                        per_subject=8,
                        batch=64,
                        width=64,
                    )
                    fold = dict(train=uid(tr), val=uid(va), test=uid(va))
                    extra = [rows] if count >= 0 else []
                    _, _, epochs = m.train_fold(
                        data, target, fold, seed, dev, cfg, *extra
                    )
                    torch.manual_seed(seed)
                    rng = np.random.default_rng(seed)
                    allw = np.concatenate([data[u] for u in uid(a)])
                    mu = allw.mean(axis=(0, 2), keepdims=True)[0]
                    sd = allw.std(axis=(0, 2), keepdims=True)[0] + 1e-6
                    del allw
                    ym, ys = y[a].mean(), y[a].std()
                    cv = (
                        c.clin_vector(rows, uid(np.r_[a, b]), cfg.inputs, uid(a))
                        if count > 0
                        else None
                    )
                    net = (
                        e.EEGNet(20, data[ids[0]].shape[-1])
                        if count < 0
                        else c.ResNet18_1D(20 + count, width=64)
                    ).to(dev)
                    opt = (torch.optim.Adam if count < 0 else torch.optim.AdamW)(
                        net.parameters(), lr=0.001
                    )
                    for ep in range(epochs):
                        net.train()
                        xs = []
                        for u in uid(a):
                            v = data[u]
                            x = v[rng.choice(len(v), 8, replace=len(v) < 8)]
                            xs.append(c.with_clin((x - mu) / sd, cv[u] if cv else None))
                        X = np.concatenate(xs).astype("float32")
                        T = np.repeat((y[a] - ym) / ys, 8).astype("float32")
                        order = rng.permutation(len(X))
                        for k in range(0, len(X), 64):
                            ix = order[k : k + 64]
                            xb = torch.from_numpy(X[ix]).to(dev)
                            pred = net(xb.unsqueeze(1) if count < 0 else xb)
                            loss = torch.nn.functional.mse_loss(
                                pred, torch.from_numpy(T[ix]).to(dev)
                            )
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                            if count < 0:
                                net.renorm()
                    p = (
                        m.predict(
                            net,
                            data,
                            uid(b),
                            *([cv] if count >= 0 else []),
                            mu,
                            sd,
                            dev,
                        )
                        * ys
                        + ym
                    )
                    save(file, p=p, epochs=epochs, seconds=monotonic() - start)
                    print(
                        name,
                        i,
                        j,
                        seed,
                        epochs,
                        round(monotonic() - start, 1),
                        flush=True,
                    )


if __name__ == "__main__":
    run()
