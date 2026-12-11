"""Subject-level MoCA fusion over frozen channel features."""

import torch
from torch import nn


class AgeSexTokenizer(nn.Module):
    """Tokenize train-standardized age and binary sex independently."""

    def __init__(self, width):
        super().__init__()
        self.age = nn.Linear(1, width)
        self.sex = nn.Embedding(2, width)

    def forward(self, clinical):
        age, sex = clinical[:, :1], clinical[:, 1]
        return torch.stack((self.age(age), self.sex(sex.long())), dim=1)


class CrossAttentionMoCA(nn.Module):
    """Directions denote the query modality followed by the key/value modality."""

    def __init__(self, channels, clinical_encoder, clinical_width, *,
                 direction="eeg_to_clinical", width=32, heads=4, dropout=0.1):
        super().__init__()
        if channels not in (7, 20):
            raise ValueError("Expected 7 or 20 EEG channels")
        if direction not in ("eeg_to_clinical", "clinical_to_eeg"):
            raise ValueError("Unknown cross-attention direction")
        self.channels = channels
        self.direction = direction
        self.clinical_encoder = clinical_encoder
        self.clinical_projection = nn.Linear(clinical_width, width)
        self.eeg_projection = nn.Linear(128, width)
        self.channel_embedding = nn.Parameter(torch.zeros(channels, width))
        nn.init.normal_(self.channel_embedding, std=0.02)
        self.attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, eeg, clinical, *, return_attention=False):
        if eeg.ndim != 3 or eeg.shape[1:] != (self.channels, 128):
            raise ValueError(f"Expected EEG [B,{self.channels},128]")
        clinical = self.clinical_encoder(clinical)
        if (clinical.ndim != 3 or clinical.shape[0] != eeg.shape[0]
                or clinical.shape[1] < 1):
            raise ValueError("Clinical encoder must return [B,tokens,width]")
        eeg = self.eeg_projection(eeg) + self.channel_embedding
        clinical = self.clinical_projection(clinical)
        query, context = (eeg, clinical) if self.direction == "eeg_to_clinical" else (clinical, eeg)
        if context.shape[1] < 2:
            raise ValueError("Cross-attention requires at least two key/value tokens")
        attended, weights = self.attention(
            query, context, context, need_weights=return_attention,
            average_attn_weights=False,
        )
        prediction = self.head(self.norm(query + attended).mean(dim=1)).squeeze(-1)
        return (prediction, weights) if return_attention else prediction
