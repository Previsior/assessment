from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def top_k_filtering(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Keep only top_k logits (set the rest to -inf). logits: [B, V]
    """
    if top_k <= 0 or top_k >= logits.size(-1):
        return logits
    v, _ = torch.topk(logits, top_k, dim=-1)
    thresh = v[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < thresh, float("-inf"))


# Transformer (Causal) with KV cache + weight tying + learned pos emb
class MLP(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * mult)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * mult, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.drop(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

        # causal mask: True means "masked"
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        x: [B, T, D]
        past_kv: (k, v) where k,v are [B, h, Tpast, dh]
        Returns:
          y: [B, T, D]
          present_kv: (k, v) if use_cache else None
        """
        B, T, D = x.shape
        qkv = self.qkv(x)  # [B, T, 3D]
        q, k, v = qkv.chunk(3, dim=-1)

        # [B, T, h, dh] -> [B, h, T, dh]
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if use_cache and past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        # attention scores: [B, h, T, T_total]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # For incremental decoding (use_cache=True), queries are always the newest tokens,
        # so they never "see the future" (no mask needed). For full training pass, apply mask.
        if not use_cache:
            T_total = k.size(-2)
            att = att.masked_fill(self.causal_mask[:T, :T_total], float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.drop(att)

        y = att @ v  # [B, h, T, dh]
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.proj(y)
        y = self.drop(y)

        if use_cache:
            return y, (k, v)
        return y, None


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mult=4, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        a, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, present


@dataclass
class IGPTConfig:
    vocab_size: int
    max_seq_len: int = 65  # 1(BOS) + 64 (8x8) for CIFAR-10 with f4 VQGAN
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    dropout: float = 0.1


class IGPT(nn.Module):
    """
    iGPT-style causal transformer over discrete VQ tokens (raster order).
    - Learned positional embeddings
    - Weight tying (tok_emb.weight == lm_head.weight)
    - KV-cache for fast sampling
    """
    def __init__(self, cfg: IGPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: [B, T] token ids (includes BOS at position 0)
        return logits: [B, T, V]
        """
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}")

        pos = torch.arange(T, device=idx.device).unsqueeze(0)  # [1,T]
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        for blk in self.blocks:
            x, _ = blk(x, past_kv=None, use_cache=False)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def forward_step(
        self,
        idx_last: torch.Tensor,
        step: int,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Incremental forward for generation (KV cache).
        idx_last: [B, 1] newly appended token
        step: position index (0-based) for the *current* token in the full sequence
        past_kvs: list of (k,v) for each layer
        returns:
          logits_last: [B, V]
          new_past_kvs
        """
        B, T = idx_last.shape
        assert T == 1, "forward_step expects a single new token"

        pos = torch.full((B, 1), step, device=idx_last.device, dtype=torch.long)
        x = self.tok_emb(idx_last) + self.pos_emb(pos)
        x = self.drop(x)

        new_past = []
        if past_kvs is None:
            past_kvs = [None] * len(self.blocks)

        for blk, pkv in zip(self.blocks, past_kvs):
            x, present = blk(x, past_kv=pkv, use_cache=True)
            new_past.append(present)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B,1,V]
        return logits[:, -1, :], new_past

    @torch.no_grad()
    def generate(
        self,
        bos_id: int,
        steps: int,
        temperature: float = 1.0,
        top_k: int = 0,
        device: Optional[torch.device] = None,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """
        Generate sequence of length `steps` (excluding BOS).
        Returns token ids of shape [B, steps] (does NOT include BOS).
        """
        if device is None:
            device = next(self.parameters()).device
        self.eval()

        idx_last = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
        past_kvs = None

        out = []
        # step 0 is BOS position
        logits, past_kvs = self.forward_step(idx_last, step=0, past_kvs=past_kvs)

        for s in range(steps):
            logits_s = logits / max(1e-8, temperature)
            logits_s = top_k_filtering(logits_s, top_k=top_k)
            probs = F.softmax(logits_s, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # [B,1]
            out.append(idx_next)

            logits, past_kvs = self.forward_step(idx_next, step=s + 1, past_kvs=past_kvs)

        return torch.cat(out, dim=1)  # [B, steps]


# VQGAN tokenization helpers
@torch.no_grad()
def vqgan_encode_to_indices(vqgan, x: torch.Tensor) -> torch.Tensor:
    """
    vqgan: taming.models.vqgan.VQModel
    x: [B,3,32,32] in [-1,1]
    return indices: [B, H, W] long
    """
    vqgan.eval()
    quant, _, info = vqgan.encode(x)

    # info is usually a tuple, indices often at info[2]
    indices = None
    if isinstance(info, (tuple, list)) and len(info) >= 3:
        indices = info[2]
    elif isinstance(info, dict):
        for k in ("indices", "min_encoding_indices"):
            if k in info:
                indices = info[k]
                break
    if indices is None:
        raise RuntimeError("Cannot find codebook indices from VQGAN encode() output. Check quantizer return format.")

    # quant is [B, embed_dim, H, W]
    B, _, H, W = quant.shape
    if indices.ndim == 1:
        indices = indices.view(B, H, W)
    elif indices.ndim == 2 and indices.shape[0] == B and indices.shape[1] == H * W:
        indices = indices.view(B, H, W)
    elif indices.ndim == 3 and indices.shape[0] == B:
        pass
    else:
        # try best-effort reshape
        indices = indices.reshape(B, H, W)

    return indices.long()


@torch.no_grad()
def vqgan_decode_from_indices(vqgan, indices_bhw: torch.Tensor) -> torch.Tensor:
    """
    indices_bhw: [B,H,W] long
    return recon: [B,3,32,32] in [-1,1]
    """
    vqgan.eval()
    return vqgan.decode_code(indices_bhw.long())
