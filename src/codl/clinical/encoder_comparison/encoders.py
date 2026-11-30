"""Clinical-only encoders. Feature order: age, sex, motor, duration, ledd."""
import sys
from pathlib import Path

import torch
from torch import nn


class ClinicalEncoder(nn.Module):
    def __init__(self, kind, train):
        super().__init__()
        self.kind = kind
        p = train.shape[1]
        self.head = nn.Linear(8, 1)
        if kind == "mlp":
            self.network = nn.Sequential(nn.Linear(p, 16), nn.GELU(), nn.Linear(16, 8))
        elif kind == "domain":
            if p != 5:
                raise ValueError("Domain encoder requires C1")
            self.demographics = nn.Sequential(nn.Linear(2, 4), nn.GELU())
            self.disease = nn.Sequential(nn.Linear(3, 4), nn.GELU())
            self.combine = nn.Linear(8, 8)
        else:
            self.indices = [i for i in range(p) if i != 1]
            self.sex = nn.Embedding(2, 8)
            self.transforms = nn.ModuleList()
            for i in self.indices:
                knots = torch.quantile(train[:, i], torch.tensor([1/3, 2/3])).unique()
                if kind == "linear_additive":
                    knots = knots[:0]
                self.register_buffer(f"knots_{i}", knots)
                self.transforms.append(nn.Linear(1 + len(knots), 8, bias=False))
            if kind == "interaction":
                if p != 5:
                    raise ValueError("Interaction requires motor and duration")
                self.product = nn.Linear(1, 8, bias=False)
            if kind == "gate":
                self.gate = nn.Sequential(nn.Linear(p, 8), nn.GELU(), nn.Linear(8, p))

    def encode(self, x):
        if self.kind == "mlp":
            return self.network(x)
        if self.kind == "domain":
            parts = [self.demographics(x[:, :2]), self.disease(x[:, 2:])]
            return self.combine(torch.cat(parts, dim=1))
        terms = []
        for i, layer in zip(self.indices, self.transforms):
            value = x[:, i:i+1]
            hinges = torch.relu(value - getattr(self, f"knots_{i}"))
            terms.append(layer(torch.cat([value, hinges], dim=1)))
        terms.insert(1, self.sex(x[:, 1].long()))
        stacked = torch.stack(terms, dim=1)
        if self.kind == "gate":
            stacked = stacked * self.gate(x).softmax(dim=1).unsqueeze(-1)
        h = stacked.sum(dim=1)
        if self.kind == "interaction":
            h = h + self.product(x[:, 2:3] * x[:, 3:4])
        return h

    def forward(self, x):
        return self.head(self.encode(x)).flatten()


class TeamFT(nn.Module):
    """Use the original tokenizer, aggregation and head without copying team code."""
    def __init__(self, train, repo, categorical_indices=(1,)):
        super().__init__()
        sys.path.insert(0, str(Path(repo).resolve() / "src/codl/clinical"))
        from ft_clinical import ClinicalFT, DEFAULTS
        self.model = ClinicalFT([i in categorical_indices for i in range(train.shape[1])], DEFAULTS)

    def forward(self, x):
        return self.model(x, torch.zeros_like(x, dtype=torch.bool))
