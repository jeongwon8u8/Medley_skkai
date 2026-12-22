"""Fold-local transforms and MoCA corrections. No filesystem or private imports."""
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from torch import nn
from torch.nn import functional as F

from .residual_fusion import ResidualFusion


def pca_cap(n_train, width):
    return min(n_train - 1, width)


def compress(z, train, sizes):
    """One unwhitened train-only basis. Return explicit reasons for infeasible ranks."""
    cap = pca_cap(len(train), z.shape[1])
    pca = PCA(n_components=min(cap, max(sizes)), svd_solver="full").fit(z[train])
    tol = np.finfo(z.dtype).eps * max(z[train].shape) * pca.singular_values_[0]
    rank = int((pca.singular_values_ > tol).sum())
    coordinates = pca.transform(z)
    for width in sizes:
        if width > rank:
            yield width, None, {"max_fitted_rank": rank, "train_cap": cap}
        else:
            yield width, coordinates[:, :width], {
                "variance_fraction": float(pca.explained_variance_ratio_[:width].sum()),
                "basis_coefficients": width * z.shape[1],
            }


def remove_clinical(c, z, train, method, seed, cfg):
    if method == "linear":
        model = LinearRegression()
    elif method == "ridge":
        model = Ridge(alpha=cfg["ridge_alpha"])
    elif method == "mlp":
        model = MLPRegressor(hidden_layer_sizes=(cfg["hidden"],), activation="tanh",
                             max_iter=cfg["iterations"], alpha=cfg["l2"],
                             random_state=seed, early_stopping=False)
    else:
        raise ValueError(method)
    model.fit(c[train], z[train])
    if method == "mlp":
        count = sum(a.size for a in model.coefs_ + model.intercepts_)
    else:
        count = model.coef_.size + model.intercept_.size
    u = z - model.predict(c)
    if not np.isfinite(u).all():
        raise ValueError("Nonfinite residualized EEG")
    return u, int(count)


def fit_ridge(x, target, tr, va, alphas):
    best = None
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(x[tr], target[tr])
        error = float(np.mean(np.abs(model.predict(x[va]) - target[va])))
        if not np.isfinite(error):
            raise ValueError("Nonfinite validation error")
        if best is None or error < best[0]:
            best = error, model
    error, model = best
    return model.predict(x), dict(alpha=float(model.alpha), validation_mae=error,
                                  parameters=x.shape[1] + 1)


class FlatHead(nn.Module):
    """Same scalar head for all four losses and both representations."""
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Dropout(.2),
                                    nn.Linear(64, 32), nn.GELU(), nn.Dropout(.2),
                                    nn.Linear(32, 1))
        nn.init.normal_(self.layers[-1].weight, std=1e-4)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, clinical_hidden):
        return self.layers(x).squeeze(-1)


def gain_targets(residual, grid):
    cost = (residual[:, None] - grid).abs()
    return (cost[:, :-1] - cost[:, 1:]) / grid.diff()


def gain_logits(score, grid, temperature):
    mid = (grid[1:] + grid[:-1]) / 2
    return (score[:, None] - mid) / temperature


def decide(score, grid, temperature, penalty):
    # Adjacent predicted gains telescope into utility, up to an irrelevant constant.
    increments = (2 * gain_logits(score, grid, temperature).sigmoid() - 1) * grid.diff()
    utility = F.pad(increments.cumsum(1), (1, 0)) - penalty * grid.abs()
    zero = grid.numel() // 2
    best = utility.argmax(1)
    return torch.where(utility.amax(1) > utility[:, zero], grid[best], 0.0)


def objective(out, residual, scale, loss, grid, temp):
    if loss == "gain":
        labels = ((gain_targets(residual, grid) + 1) / 2).clamp(0, 1)
        return F.binary_cross_entropy_with_logits(gain_logits(scale * out, grid, temp), labels)
    criterion = {"mse": F.mse_loss, "mae": F.l1_loss, "huber": F.smooth_l1_loss}[loss]
    return criterion(out, residual / scale)


def neural(x, hidden, y, base, tr, va, scale, seed, loss, cfg, device, concat=False):
    torch.manual_seed(seed)
    net = (ResidualFusion(x.shape[1], attention=False) if concat
           else FlatHead(x.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    x, hidden, y, base = [torch.as_tensor(a, dtype=torch.float32, device=device)
                          for a in (x, hidden, y, base)]
    grid = torch.tensor(cfg["grid"], device=device, dtype=x.dtype)
    temp = cfg["temperature"]
    best, selected = float("inf"), 0
    history = []

    @torch.no_grad()
    def predict(rows):
        score = scale * net(x[rows], hidden[rows])
        return decide(score, grid, temp, cfg["penalty"]) if loss == "gain" else score

    baseline = float((base[va] - y[va]).abs().mean())
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        order = np.random.default_rng(seed + epoch).permutation(tr)
        for offset in range(0, len(order), cfg["batch"]):
            rows = order[offset:offset + cfg["batch"]]
            opt.zero_grad()
            obj = objective(net(x[rows], hidden[rows]), y[rows] - base[rows],
                            scale, loss, grid, temp)
            if not torch.isfinite(obj):
                raise FloatingPointError("Nonfinite training loss")
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        net.eval()
        mae = float((base[va] + predict(va) - y[va]).abs().mean())
        if not np.isfinite(mae):
            raise FloatingPointError("Nonfinite validation MAE")
        history.append(mae)
        if mae < best:
            best, selected = mae, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - selected >= cfg["patience"]:
            break
    net.load_state_dict(state)
    fallback = best >= baseline
    correction = predict(slice(None)).cpu().numpy()
    return (np.zeros_like(correction) if fallback else correction), dict(
        parameters=sum(p.numel() for p in net.parameters()), epoch=selected,
        validation_mae=min(best, baseline), validation_history=history, fallback=fallback)
