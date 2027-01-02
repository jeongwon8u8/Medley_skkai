import numpy as np
import torch


def tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32)


def design(f):
    return f.pc, f.spec, f.anc, None


def fit(f, configs, seeds, epochs=60):
    pc, spec, anc, ch = design(f)
    n = f.n
    cfg = [c for c in configs for _ in seeds]
    L = len(cfg)
    W = max(c["width"] for c in cfg)
    two = any(c["depth"] == 2 for c in cfg)

    def col(k):
        return tensor([c.get(k, 5) if k == "grad_clip" else c[k] for c in cfg]).view(
            -1, 1, 1
        )

    def flag(k, val):
        return tensor([c[k] == val for c in cfg]).view(-1, 1, 1)

    R = tensor(f.r).view(1, -1, 1)
    inputs = []
    for c in configs:
        arch = c["arch"]
        mat = ch if arch == "channel" else pc[:, : c["rank"]]
        if arch in ["spectral", "joint", "spectral_skip"]:
            mat = np.c_[mat, spec[:, : c["specdim"]] * c["specweight"]]
        if arch in ["conditional", "joint"]:
            mat = np.c_[
                mat,
                anc * c.get("condition", 1),
                anc * pc[:, :4] * c.get("interaction", 1) * c.get("condition", 1),
            ]
        inputs.append(mat)
    D = max(x.shape[1] for x in inputs)
    Z = tensor(
        [np.pad(x, ((0, 0), (0, D - x.shape[1]))) for x in inputs]
    ).repeat_interleave(len(seeds), dim=0)
    dim = (
        tensor([x.shape[1] for x in inputs])
        .repeat_interleave(len(seeds))
        .view(-1, 1, 1)
    )
    width = col("width")
    mask = torch.arange(W) < width
    lr = col("lr")
    wd = col("wd")
    drop = col("drop")
    skip = col("skip")
    main = torch.zeros((1, len(f.u), 1))
    temp = f.scale
    torch.manual_seed(709 + f.j + 10 * f.i)
    gens = [torch.Generator().manual_seed(k) for k in seeds]

    def normal(d, h):
        return torch.stack([torch.randn(d, h, generator=g) for g in gens]).repeat(
            len(configs), 1, 1
        )

    theta = [
        normal(D, W) * torch.sqrt(2 / dim),
        torch.zeros(L, 1, W),
        normal(W, 2) * col("init"),
        torch.zeros(L, 1, 2),
    ]
    if two:
        theta.extend([normal(W, W) * torch.sqrt(2 / width), torch.zeros(L, 1, W)])
    theta = [p.requires_grad_() for p in theta]
    mom = [torch.zeros_like(p) for p in theta]
    sq = [torch.zeros_like(p) for p in theta]
    relu = flag("act", "relu")
    tanh = flag("act", "tanh")
    ln = col("ln")

    def hidden(x, train):
        x = x * mask
        if ln.any():
            centered = (x - x.sum(-1, True) / width) * mask
            norm = centered / (centered.square().sum(-1, True) / width + 1e-5).sqrt()
            x = torch.where(ln.bool(), norm, x)
        raw = x
        x = torch.where(relu.bool(), torch.relu(x), torch.nn.functional.gelu(x))
        if tanh.any():
            x = torch.where(tanh.bool(), torch.tanh(raw), x)
        if train and drop.any():
            x = x * (torch.rand_like(x) >= drop) / (1 - drop)
        return x

    def model(ids, train):
        a, b, w, d = theta[:4]
        h = hidden(Z[:, ids] @ a + b, train)
        if two:
            p, q = theta[4:]
            h = torch.where((col("depth") == 2), hidden(h @ p + q, train), h)
        pred = h @ w + d
        return skip * main[:, ids] + col("eta") * pred[:, :, :1], pred[:, :, 1:]

    delta = col("delta") * temp
    aux = col("aux")
    harm = col("harm")
    adam = flag("opt", "adam")
    sgd = flag("opt", "sgd")
    cosine = col("cosine")
    mini = col("mini").bool()
    assert mini.all() or not mini.any()
    bs = 42 if mini.all() else n
    start = 0
    step = 0
    history = []
    checkpoints = []
    for ep in range(start, epochs):
        total = 0
        for ids in torch.randperm(n).split(bs):
            step += 1
            p, sign = model(ids, True)
            r = R[:, ids]
            e = (p - r).abs()
            cost = torch.where(e <= delta, 0.5 * e.square(), delta * (e - 0.5 * delta))
            cost = cost + harm * temp * torch.relu(e - abs(r) - 0.1 * temp)
            cost = cost + aux * temp**2 * torch.nn.functional.softplus(
                -r.sign() * sign
            ) * (abs(r) > 0.25 * temp)
            loss = cost.mean(1)
            total = total + loss.detach()
            loss.sum().backward()
            with torch.no_grad():
                rate = lr * (1 - cosine * 0.5 * (1 - np.cos(np.pi * ep / epochs)))
                clip = (
                    col("grad_clip")
                    / (
                        sum(t.grad.square().sum((1, 2), True) for t in theta) + 1e-12
                    ).sqrt()
                ).clamp(max=1)
                for t, m, v in zip(theta, mom, sq):
                    g = t.grad * clip + (adam + sgd) * wd * t
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    update = torch.where(
                        sgd.bool(),
                        10 * m,
                        m / (1 - 0.9**step) / ((v / (1 - 0.999**step)).sqrt() + 1e-8),
                    )
                    t.mul_(1 - rate * (1 - adam - sgd) * wd).sub_(rate * update)
                    t.grad = None
        with torch.no_grad():
            v = model(slice(n, None), False)[0].squeeze(-1)
            assert torch.isfinite(v).all()

            if (ep + 1) % 10 == 0:
                checkpoints.append(v.clone())
    return np.stack([q.numpy() for q in checkpoints]).reshape(
        -1, len(configs), len(seeds), len(f.b)
    )
