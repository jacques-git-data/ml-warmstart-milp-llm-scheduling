"""Autoregressive set-transformer policy model for GPU assignment guidance."""

from __future__ import annotations

import torch
import torch.nn as nn


class LLMSchedulerPolicy(nn.Module):
    def __init__(
        self,
        req_dim: int = 10,
        future_dim: int = 10,
        gpu_dim: int = 10,
        d_model: int = 128,
        num_heads: int = 4,
        num_gpu_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.req_dim = req_dim
        self.future_dim = future_dim
        self.gpu_dim = gpu_dim
        self.d_model = d_model

        # Request encoder
        self.req_enc = nn.Sequential(
            nn.Linear(req_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Future encoder
        self.future_enc = nn.Sequential(
            nn.Linear(future_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # GPU encoder
        self.gpu_enc = nn.Sequential(
            nn.Linear(gpu_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Lookahead attention
        self.future_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # GPU set encoder
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="relu",
            norm_first=True,
        )

        self.gpu_set_encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_gpu_layers,
            enable_nested_tensor=False,
        )

        # GPU scorer
        self.score = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        req_x,
        future_x,
        future_mask,
        gpu_x,
        gpu_mask,
        gpu_action_mask=None,
    ):
        _, gmax = gpu_x.shape[:2]

        # Action mask
        if gpu_action_mask is not None:
            action_mask = gpu_mask.bool() & gpu_action_mask.bool()
        else:
            action_mask = gpu_mask.bool()

        # Empty fallback
        empty = ~action_mask.any(dim=1)
        if empty.any():
            action_mask = action_mask.clone()
            action_mask[empty, 0] = True

        # Request state
        q = self.req_enc(req_x)

        # Future state
        f = self.future_enc(future_x)
        future_pad = ~future_mask.bool()

        # Attention fallback
        no_future = future_pad.all(dim=1)
        if no_future.any():
            future_pad = future_pad.clone()
            future_pad[no_future, 0] = False

        look, _ = self.future_attn(
            query=q.unsqueeze(1),
            key=f,
            value=f,
            key_padding_mask=future_pad,
            need_weights=False,
        )

        look = look.squeeze(1)

        # GPU state
        g = self.gpu_enc(gpu_x)
        gpu_pad = ~gpu_mask.bool()

        # Padding fallback
        no_gpu = gpu_pad.all(dim=1)
        if no_gpu.any():
            gpu_pad = gpu_pad.clone()
            gpu_pad[no_gpu, 0] = False

        g_ctx = self.gpu_set_encoder(
            g,
            src_key_padding_mask=gpu_pad,
        )

        # Global state
        mask_f = action_mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        global_g = (g_ctx * mask_f).sum(dim=1) / denom

        # Pointer input
        q_rep = q.unsqueeze(1).expand(-1, gmax, -1)
        look_rep = look.unsqueeze(1).expand(-1, gmax, -1)
        global_rep = global_g.unsqueeze(1).expand(-1, gmax, -1)

        h = torch.cat(
            [g_ctx, q_rep, look_rep, global_rep],
            dim=-1,
        )

        logits = self.score(h).squeeze(-1)

        return logits.masked_fill(
            ~action_mask,
            torch.finfo(logits.dtype).min,
        )
