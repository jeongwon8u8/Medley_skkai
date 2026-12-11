"""Fusion regressors sharing frozen EEG channels and a clinical token encoder."""

import torch
from torch import nn

from .cross_attention import CrossAttentionMoCA

METHODS = (
    "eeg_to_clinical", "clinical_to_eeg", "parallel_bidirectional",
    "concat_mlp", "gmu", "film", "lmf", "prediction_mean", "prediction_weighted",
)


class FusionMoCA(nn.Module):
    """Predict [B] from EEG [B,C,128] and inputs to a [B,K,D] clinical encoder."""

    def __init__(self, method, channels, clinical_encoder, clinical_width,
                 *, width=32, heads=4, dropout=0.1, rank=4):
        super().__init__()
        if method not in METHODS[2:] or channels not in (7, 20) or not 1 <= rank <= 8:
            raise ValueError("Invalid fusion method, channel count or LMF rank")
        self.method = method
        self.channels = channels
        self.clinical_encoder = clinical_encoder
        self.eeg_projection = nn.Linear(128, width)
        self.clinical_projection = nn.Linear(clinical_width, width)
        if method == "parallel_bidirectional":
            self.channel_embedding = nn.Parameter(torch.empty(channels, width))
            nn.init.normal_(self.channel_embedding, std=0.02)
            self.eeg_attention = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
            self.clinical_attention = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
            self.eeg_norm = nn.LayerNorm(width)
            self.clinical_norm = nn.LayerNorm(width)
            self.head = nn.Linear(2 * width, 1)
        elif method == "concat_mlp":
            self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        elif method == "gmu":
            self.gate = nn.Linear(2 * width, width)
            self.head = nn.Linear(width, 1)
        elif method == "film":
            self.modulate = nn.Linear(width, 2 * width)
            nn.init.zeros_(self.modulate.weight)
            nn.init.zeros_(self.modulate.bias)
            self.channel_gain = nn.Parameter(torch.ones(channels, 2 * width))
            self.head = nn.Linear(width, 1)
        elif method == "lmf":
            self.eeg_factors = nn.Linear(width, rank * width)
            self.clinical_factors = nn.Linear(width, rank * width)
            self.rank = rank
            self.head = nn.Linear(width, 1)
        else:
            self.eeg_head = nn.Linear(width, 1)
            self.clinical_head = nn.Linear(width, 1)
            self.register_buffer("eeg_weight", torch.tensor(0.5))

    def forward(self, eeg, clinical, *, return_details=False):
        if eeg.ndim != 3 or eeg.shape[1:] != (self.channels, 128):
            raise ValueError(f"Expected EEG [B,{self.channels},128]")
        tokens = self.clinical_encoder(clinical)
        if tokens.ndim != 3 or tokens.shape[0] != eeg.shape[0] or tokens.shape[1] < 1:
            raise ValueError("Clinical encoder must return [B,K,D] with K >= 1")
        e, c = self.eeg_projection(eeg), self.clinical_projection(tokens)
        details = {}
        if self.method == "parallel_bidirectional":
            if c.shape[1] < 2:
                raise ValueError("Parallel cross-attention requires multiple clinical tokens")
            e = e + self.channel_embedding
            ec, ew = self.eeg_attention(e, c, c, need_weights=return_details,
                                        average_attn_weights=False)
            ce, cw = self.clinical_attention(c, e, e, need_weights=return_details,
                                             average_attn_weights=False)
            fused = torch.cat((self.eeg_norm(e + ec).mean(1),
                               self.clinical_norm(c + ce).mean(1)), dim=-1)
            details = {"eeg_to_clinical": ew, "clinical_to_eeg": cw}
        else:
            cp = c.mean(1)
            if self.method == "film":
                modulation = self.modulate(cp)[:, None] * self.channel_gain
                scale, shift = modulation.chunk(2, dim=-1)
                fused = (e + scale * e + shift).mean(1)
            else:
                ep = e.mean(1)
                if self.method == "concat_mlp":
                    fused = torch.cat((ep, cp), dim=-1)
                elif self.method == "gmu":
                    gate = self.gate(torch.cat((ep, cp), dim=-1)).sigmoid()
                    fused = gate * ep.tanh() + (1 - gate) * cp.tanh()
                    details = {"gate": gate}
                elif self.method == "lmf":
                    left = self.eeg_factors(ep).unflatten(-1, (self.rank, -1))
                    right = self.clinical_factors(cp).unflatten(-1, (self.rank, -1))
                    fused = (left * right).sum(1) / self.rank ** 0.5
                else:
                    ep = self.eeg_head(ep).squeeze(-1)
                    cp = self.clinical_head(cp).squeeze(-1)
                    pred = self.eeg_weight * ep + (1 - self.eeg_weight) * cp
                    details = {"eeg_prediction": ep, "clinical_prediction": cp}
                    return (pred, details) if return_details else pred
        pred = self.head(fused).squeeze(-1)
        return (pred, details) if return_details else pred


def build_fusion(method, channels, clinical_encoder, clinical_width, **options):
    if method in METHODS[:2]:
        options.pop("rank", None)
        return CrossAttentionMoCA(channels, clinical_encoder, clinical_width,
                                  direction=method, **options)
    return FusionMoCA(method, channels, clinical_encoder, clinical_width, **options)


def predict_with_details(model, eeg, clinical):
    if isinstance(model, CrossAttentionMoCA):
        prediction, weights = model(eeg, clinical, return_attention=True)
        return prediction, {model.direction: weights}
    return model(eeg, clinical, return_details=True)
