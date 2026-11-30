"""Run patient-level regressions using PR #4's original assignments."""
import argparse
import copy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from encoders import ClinicalEncoder, TeamFT

UID = "subject_uid"
C0 = ["age", "sex"]
MOTOR = C0 + ["motor"]
C1 = MOTOR + ["duration", "ledd"]


def load_package(path):
    def read(rel):
        if path.is_dir():
            root = path if (path / rel).exists() else path / "Clinical_Dataset"
            return pd.read_csv(root / rel)
        with ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n == rel or n.endswith("/" + rel)]
            if len(names) != 1:
                raise ValueError(f"Expected one {rel} in {path}")
            with archive.open(names[0]) as stream:
                return pd.read_csv(stream)
    features = read("clinical/clinical_features.csv").set_index(UID, verify_integrity=True)
    targets = read("labels/targets.csv").set_index(UID, verify_integrity=True)
    splits = read("splits/fold_assignments.csv")
    if set(features.index) != set(targets.index) or len(features) != 210:
        raise ValueError("Expected identical 210 patient UIDs in features and labels")
    for fold in range(1, 6):
        rows = splits[splits.fold_id == fold]
        expected = {("pd_eeg","train"):71, ("pd_eeg","val"):17, ("pd_eeg","test"):22,
                    ("iowa","train"):63, ("iowa","val"):17, ("iowa","test"):20}
        if (set(rows[UID]) != set(features.index) or rows[UID].duplicated().any()
                or rows.groupby(["cohort","split"]).size().to_dict() != expected):
            raise ValueError(f"Invalid assignments in fold {fold}")
    if (len(splits) != 1050 or splits[splits.split == "test"][UID].nunique() != 210
            or splits.groupby(UID).cohort.nunique().max() != 1):
        raise ValueError("Invalid outer test coverage or cohort linkage")
    cohort = splits.drop_duplicates(UID).set_index(UID).cohort
    data = features[C0].join(targets[["moca_total"]]).join(cohort)
    data["sex"] = data.sex.map({"F":0., "M":1.})
    if not np.isfinite(data[C0 + ["moca_total"]].to_numpy(float)).all():
        raise ValueError("Invalid C0 fields or MoCA")
    return data, splits


def add_raw(data, path, cohort):
    source = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    if cohort == "pd_eeg":
        source = source[source.group == "PD"]
        fields = {"updrs_part_iii":"motor", "disease_duration":"duration", "ledd":"ledd"}
        age, sex, target = "age", "sex", "moca"
    else:
        source = source[source.GROUP == "PD"]
        fields = {"UPDRS":"motor"}
        age, sex, target = "AGE", "GENDER", "MOCA"
    source = source.set_index("participant_id", verify_integrity=True)
    source.index = cohort + "__" + source.index.astype(str)
    ids = data.index[data.cohort == cohort]
    raw = source.loc[ids]
    if (not np.allclose(raw[age], data.loc[ids, "age"])
            or not np.allclose(raw[target], data.loc[ids, "moca_total"])
            or not np.array_equal(raw[sex].map({"F":0., "M":1.}), data.loc[ids, "sex"])):
        raise ValueError(f"{cohort}: demographics/target mismatch after UID join")
    for original, name in fields.items():
        values = pd.to_numeric(raw[original], errors="raise")
        if np.isinf(values).any() or (values.dropna() < 0).any():
            raise ValueError(f"Invalid {original}")
        data.loc[ids, name] = values


def predict(kind, x, y, seed, args):
    tx, vx, ex = x
    ty, vy = y
    if kind == "mean":
        return np.full(len(ex), ty.mean().item())
    if kind == "ridge":
        candidates = [Ridge(alpha=a).fit(tx, ty) for a in (0.1, 1., 10., 100.)]
        best = min(candidates, key=lambda m: np.mean(abs(m.predict(vx) - vy.numpy())))
        return best.predict(ex)
    torch.manual_seed(seed)
    net = TeamFT(tx, args.team_repo, getattr(args, "categorical_indices", (1,))) if kind == "team_ft" else ClinicalEncoder(kind, tx)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    center = ty.mean()
    best, wait, state = float("inf"), 0, None
    for epoch in range(args.epochs):
        net.train()
        for idx in torch.randperm(len(tx)).split(16):
            optimizer.zero_grad()
            loss = nn.functional.huber_loss(net(tx[idx]) + center, ty[idx], delta=1.)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            error = (net(vx) + center - vy).abs().mean().item()
        if not np.isfinite(error):
            raise ValueError("Non-finite validation MAE")
        if error < best:
            best, wait, state = error, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= 20:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return (net(ex) + center).numpy()


def run(args):
    data, splits = load_package(args.package)
    experiments = [("C0_all", data.index, C0)]
    for cohort, path in [("pd_eeg", args.pd_eeg), ("iowa", args.iowa)]:
        if path is None:
            continue
        add_raw(data, path, cohort)
        rows = data[data.cohort == cohort]
        eligible = rows.dropna(subset=MOTOR).index
        experiments += [(cohort+"_motor_matched_C0", eligible, C0),
                        (cohort+"_motor", eligible, MOTOR)]
        if cohort == "pd_eeg":
            eligible = rows.dropna(subset=C1).index
            experiments += [("pd_C1_matched_C0", eligible, C0), ("pd_C1", eligible, C1)]
    records = []
    for experiment, ids, features in experiments:
        models = ["mean", "ridge", "team_ft", "mlp", "spline", "linear_additive"]
        if features == C1:
            models += ["interaction", "domain", "gate"]
        for fold, rows in splits[splits[UID].isin(ids)].groupby("fold_id"):
            groups = [data.loc[rows.loc[rows.split == s, UID]] for s in ("train","val","test")]
            if any(g.empty for g in groups):
                raise ValueError(f"Empty split: {experiment}, {fold}")
            tr, va, te = groups
            mean = tr[features].mean()
            std = tr[features].std(ddof=0).replace(0, 1.)
            mean["sex"], std["sex"] = 0., 1.
            x = [torch.tensor(((g[features]-mean)/std).to_numpy(),dtype=torch.float32) for g in groups]
            y = [torch.tensor(g.moca_total.to_numpy(),dtype=torch.float32) for g in (tr, va)]
            for seed in args.seeds:
                for model in models:
                    pred = predict(model, x, y, seed, args)
                    records.append(pd.DataFrame(dict(experiment=experiment, fold=fold, seed=seed,
                        model=model, subject_uid=te.index, cohort=te.cohort.to_numpy(),
                        moca=te.moca_total.to_numpy(), prediction=pred)))
    oof = pd.concat(records, ignore_index=True)
    oof["absolute_error"] = (oof.moca-oof.prediction).abs()
    args.out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.out/"oof.csv",index=False)
    scores = oof.groupby(["experiment","model","seed"]).absolute_error.mean().rename("MAE")
    scores.to_csv(args.out/"mae_by_seed.csv")
    summary = scores.groupby(level=[0,1]).agg(["mean","min","max"])
    summary.to_csv(args.out/"mae_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--team-repo", type=Path, required=True)
    parser.add_argument("--pd-eeg", type=Path, help="ds007526 participants.tsv")
    parser.add_argument("--iowa", type=Path, help="ds004584 participants.tsv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7,17,27])
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct seeds")
    torch.set_num_threads(1)
    run(args)
