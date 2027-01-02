from model.pipeline import (
    actions,
    assemble,
    combine,
    connectivity,
    gate,
    neural,
    prepare,
    private,
    read,
    save,
    splits,
    work,
)


def check(i, j, conn):
    path = work / f"replay_{i}_{j}.npz"
    if path.exists():
        return
    _, ref = read(private / f"P5stack_{i}_{j}")
    _, lock = read(private / "P5_verified" / f"P5F20_{i}_{j}")
    items = []
    for split in splits(i, j):
        f = prepare(i, j, split, conn)
        q, v = neural(f)
        e = combine(i, q, v)
        err = abs(e.T - ref["raw"][f.ix]).max()
        if err > 1e-4:
            print("mismatch", i, j, f.sub, err, flush=True)
        d = actions(f, e)
        d.update(expert=q.T, joint=v.T)
        items.append((f, d))
    data = assemble(items)
    pred = gate(data, f.a)
    print(
        "score",
        i,
        j,
        abs(pred - lock["MAE10"]).max(),
        abs(data["group"] - ref["group"].ravel()).max(),
        flush=True,
    )
    save(path, **data, pred=pred)


if __name__ == "__main__":
    conn = connectivity()
    for i in range(1, 6):
        for j in range(4):
            check(i, j, conn)
