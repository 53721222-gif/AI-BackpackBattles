"""Variable-length set policy for item selection and placement proposals."""
from __future__ import annotations

import torch
from torch import nn


class LayoutPolicy(nn.Module):
    def __init__(self, item_count: int, class_count: int = 7, dim: int = 96):
        super().__init__()
        self.item = nn.Embedding(item_count + 1, dim, padding_idx=0)
        self.character = nn.Embedding(class_count + 1, dim, padding_idx=0)
        self.round = nn.Sequential(nn.Linear(1, dim), nn.Tanh())
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True,
                                       norm_first=True, dropout=0.05),
            num_layers=2)
        self.context = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU())
        self.place = nn.Sequential(nn.Linear(dim + 2, dim), nn.GELU(),
                                   nn.Linear(dim, 4))
        self.play = nn.Linear(dim, 1)

    def forward(self, item_ids, character_ids, rounds, coords):
        mask = item_ids.eq(0)
        x = self.item(item_ids)
        c = self.character(character_ids).unsqueeze(1)
        r = self.round(rounds.float().view(-1, 1)).unsqueeze(1)
        x = self.encoder(x + c + r, src_key_padding_mask=mask)
        count = (~mask).sum(1, keepdim=True).clamp_min(1)
        pooled = x.masked_fill(mask.unsqueeze(-1), 0).sum(1) / count
        fused = self.context(torch.cat([x, pooled.unsqueeze(1).expand_as(x)], dim=-1))
        xy = coords.to(x.dtype).view(1, 1, -1, 2).expand(x.size(0), x.size(1), -1, -1)
        q = fused.unsqueeze(2).expand(-1, -1, xy.size(2), -1)
        logits = self.place(torch.cat([q, xy], dim=-1))
        return logits, self.play(fused).squeeze(-1), mask


def save_checkpoint(path, model, optimizer, epoch, item_to_idx, class_to_idx,
                    metadata=None):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "item_to_idx": item_to_idx,
                "class_to_idx": class_to_idx, "metadata": metadata or {}}, path)
