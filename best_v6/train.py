"""One-factor refits with frozen profiles. Run after replay.py."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from model.pipeline import (
    actions,
    assemble,
    combine,
    connectivity,
    gate,
    neural,
    prepare,
    private,
    profiles,
    read,
    save,
    splits,
    work,
)


def settings(i):
    p = profiles[str(i)]
    for key in ["expert", "joint"]:
        if key == "joint" and i == 5:
            continue
        c = p[key]
        overrides = dict(
            width=c["width"] // 2,
            depth=3 - c["depth"],
            rank=c["rank"] // 2,
            drop=0,
            lr=c["lr"] / 2,
            wd=0,
            init=c["init"] / 2,
        )
        if key == "expert":
            overrides.update(
                single=1 - c["single"],
                sign=0,
                mag=0,
                interaction=0,
                spec=0,
                cos=0,
                direct=0,
                over=0,
                balance=0,
                separate=1 - c["separate"],
                epochs=30,
                ratio=0.5,
                opt="Adam",
                scale=0.8,
            )
        else:
            overrides.update(
                specdim=c["specdim"] // 2,
                specweight=0,
                act="relu" if c["act"] == "gelu" else "gelu",
                ln=1 - c["ln"],
                cosine=1 - c["cosine"],
                delta=c["delta"] / 2,
                epoch=p["epoch"] - 10,
                opt="adam",
                eta=0.8,
            )
        defaults = dict(condition=(1, 0))
        if key == "expert":
            defaults.update(
                direction_init=(0.05, 0.025),
                magnitude_init=(0.05, 0.025),
                beta=(1, 0.5),
                act=("gelu", "relu"),
                constant=(0, 1),
                neutral=(0, 0.5),
            )
        else:
            defaults.update(interaction=(1, 0), grad_clip=(5, 2.5))
        for k, (old, v) in defaults.items():
            yield key, k, old, v
        for k, v in overrides.items():
            yield key, k, c.get(k, 50 if k == "epochs" else p["epoch"]), v


def task(pair):
    i, j = pair
    conn = connectivity()
    z = dict(np.load(work / f"replay_{i}_{j}.npz"))
    _, lock = read(private / "P5_verified" / f"P5F20_{i}_{j}")
    assert np.max(abs(z["pred"] - lock["MAE10"])) < 1e-6
    parts = list(splits(i, j))
    frames = [prepare(i, j, t, conn) for t in parts]
    a = frames[-1].a
    file = work / f"train_{i}_{j}.npz"
    out = dict(np.load(file)) if file.exists() else {}
    for mask in (
        "clinical",
        "eeg",
        "lead",
        "spectral",
        "connect",
        "noLead",
        "noSpectral",
        "noConnectivity",
    ):
        if mask in out:
            continue
        items = []
        for t in parts:
            f = prepare(i, j, t, conn, mask)
            e = z["raw"][f.ix].T if mask == "noConnectivity" else combine(i, *neural(f))
            items.append((f, actions(f, e)))
        d = assemble(items)
        out[mask] = gate(d, a) + (d["base"][126:] - z["base"][126:])
        if mask == "clinical":
            out["clinical_network"] = gate(d, a, fixed=0)
        save(file, **out)
    print("modality", pair, flush=True)
    for key, k, old, v in settings(i):
        name = key + "_" + k
        if name in out:
            continue
        if old == v:
            out[name] = z["pred"]
            continue
        raw = z[key].copy()
        for f in frames:
            q, h = neural(f, **{key[0] + "c": {k: v}})
            raw[f.ix] = (q if key == "expert" else h).T
        d = {**z, key: raw}
        d["raw"] = combine(i, d["expert"], d["joint"])
        out[name] = gate(d, a)
        save(file, **out)
    save(file, **out)
    print("done", pair, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(task, [(i, j) for i in range(1, 6) for j in range(4)]))
