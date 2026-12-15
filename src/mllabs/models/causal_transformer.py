# SPDX-License-Identifier: CC0-1.0
"""Compact, readable Causal Transformer (`RoPE` / `learned` / `none`, `Pre-Norm` / `Post-Norm`)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TinyTransformerConfig:
    v_nom: int
    seq_len: int
    d_model: int = 20
    n_layers: int = 2
    n_heads: int = 2
    d_mlp: int | None = None
    pe_scheme: str = "rope"   # "rope" | "learned" | "none"
    norm_mode: str = "pre"    # "pre" | "post"
    rope_base: float = 10000.0
    init_std: float = 0.02
    unembed_init_std: float | None = None
    seed: int = 42

    @property
    def mlp_width(self) -> int:
        return self.d_mlp if self.d_mlp is not None else 2 * self.d_model


class _RotaryPhase(nn.Module):
    """2x2 block-diagonal rotary positional phase rotation (`R(0) = I` at `t = 0`)."""

    def __init__(self, max_len: int, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_len, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.register_buffer("cos_buf", torch.cos(angles), persistent=False)
        self.register_buffer("sin_buf", torch.sin(angles), persistent=False)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_t = q.shape[2]
        c = self.cos_buf[:seq_t].unsqueeze(0).unsqueeze(0)
        s = self.sin_buf[:seq_t].unsqueeze(0).unsqueeze(0)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            xe, xo = x[..., 0::2], x[..., 1::2]
            return torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2)

        return _rot(q), _rot(k)


class _CausalBlock(nn.Module):
    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        self.d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.norm_mode = cfg.norm_mode
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.mlp_width),
            nn.GELU(),
            nn.Linear(cfg.mlp_width, cfg.d_model),
        )
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.rope = (
            _RotaryPhase(cfg.seq_len + 1, cfg.d_model // cfg.n_heads, cfg.rope_base)
            if cfg.pe_scheme == "rope"
            else None
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(cfg.seq_len, cfg.seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_t, _ = x.shape
        head_d = self.d // self.n_heads
        h = self.ln1(x) if self.norm_mode == "pre" else x
        q, k, v = self.qkv(h).split(self.d, dim=-1)
        qh = q.view(bsz, seq_t, self.n_heads, head_d).transpose(1, 2)
        kh = k.view(bsz, seq_t, self.n_heads, head_d).transpose(1, 2)
        vh = v.view(bsz, seq_t, self.n_heads, head_d).transpose(1, 2)
        if self.rope is not None:
            qh, kh = self.rope.apply(qh, kh)

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(head_d)
        weights = torch.softmax(scores.masked_fill(self.causal_mask[:seq_t, :seq_t], float("-inf")), dim=-1)
        attn_out = self.proj((weights @ vh).transpose(1, 2).reshape(bsz, seq_t, self.d))

        if self.norm_mode == "pre":
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
        else:
            x = self.ln1(x + attn_out)
            x = self.ln2(x + self.mlp(x))
        return x, weights


class TinyCausalTransformer(nn.Module):
    """Minimal causal transformer predicting `0`-based `seq[0 .. T-1]` from `[anchor, seq[0 .. T-2]]`."""

    def __init__(self, cfg: TinyTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        with torch.random.fork_rng():
            torch.manual_seed(cfg.seed)
            self.token_emb = nn.Embedding(cfg.v_nom, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model) if cfg.pe_scheme == "learned" else None
            self.anchor = nn.Parameter(torch.zeros(cfg.d_model))
            self.blocks = nn.ModuleList(_CausalBlock(cfg) for _ in range(cfg.n_layers))
            self.ln_f = nn.LayerNorm(cfg.d_model)
            self.unembed = nn.Linear(cfg.d_model, cfg.v_nom, bias=False)
            for name, p in self.named_parameters():
                if "ln" in name:
                    continue
                if p.dim() > 1:
                    nn.init.normal_(p, std=cfg.init_std)
            if cfg.unembed_init_std is not None:
                nn.init.normal_(self.unembed.weight, std=cfg.unembed_init_std)
            nn.init.normal_(self.anchor, std=cfg.init_std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_with_states(
        self, target_ids: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Run forward pass for target `[B, T]`; returns `(logits [B, T, V], h_states [0..L], attn [1..L])`."""
        bsz, seq_t = target_ids.shape
        anc = self.anchor.view(1, 1, self.cfg.d_model).expand(bsz, 1, self.cfg.d_model)
        x = torch.cat([anc, self.token_emb(target_ids[:, :-1])], dim=1) if seq_t > 1 else anc.clone()
        if self.pos_emb is not None:
            pos = torch.arange(seq_t, device=target_ids.device)
            x = x + self.pos_emb(pos).unsqueeze(0)

        h_states: list[torch.Tensor] = [x]
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            x, w = blk(x)
            h_states.append(x)
            attns.append(w)
        logits = self.unembed(self.ln_f(x))
        return logits, h_states, attns

    def forward(self, target_ids: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_states(target_ids)
        return logits

    @torch.no_grad()
    def sample_rollouts(self, n_games: int, *, seed: int, temperature: float = 1.0) -> torch.Tensor:
        """Generate `n_games` open-loop autoregressive sequences `[n_games, seq_len]` from `anchor`."""
        self.eval()
        dev = next(self.parameters()).device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        seq = torch.zeros((n_games, self.cfg.seq_len), dtype=torch.long, device=dev)
        for t in range(self.cfg.seq_len):
            logits = self.forward(seq[:, : t + 1])[:, t, :].float()
            probs = torch.softmax(logits / temperature, dim=-1).cpu()
            sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            seq[:, t] = sampled.to(dev)
        return seq.cpu()
