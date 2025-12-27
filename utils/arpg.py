from dataclasses import dataclass
from typing import Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def find_multiple(n: int, k: int) -> int:
    return n if n % k == 0 else n + (k - n % k)


def batch_seq_shuffle(x: torch.Tensor, orders: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x: (B, T, ...) or (B, T)
    orders: (B, T) permutation indices
    """
    assert x.ndim >= 2
    B, T = x.shape[:2]
    if orders is None:
        orders = torch.rand(B, T, device=x.device).argsort(dim=1)

    # expand orders to match x dims
    view_shape = list(orders.shape) + [1] * (x.ndim - orders.ndim)
    orders_expand = orders.view(*view_shape).expand_as(x)
    x_shuf = torch.gather(x, dim=1, index=orders_expand)
    return x_shuf, orders


def precompute_freqs_cis_2d(grid_size: int, head_dim: int, base: float = 10000.0, cls_token_num: int = 1) -> torch.Tensor:
    """
    Return freqs_cis: (cls_token_num + grid_size^2, head_dim//2, 2)

    For RoPE: head_dim real dims -> head_dim//2 complex pairs.
    For 2D RoPE: split pairs equally across x/y.
    Requirement: head_dim % 4 == 0  (so pairs can be split evenly)
    """
    assert head_dim % 4 == 0, f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}"
    device = torch.device("cpu")

    pairs_total = head_dim // 2          # total complex pairs, e.g. 40 -> 20
    pairs_axis = pairs_total // 2        # per axis pairs, e.g. 20 -> 10

    # IMPORTANT: here we are already in "pair space", so step should be 1 (not 2)
    inv_freq = torch.exp(
        -math.log(base) * torch.arange(0, pairs_axis, device=device).float() / pairs_axis
    )  # (pairs_axis,)

    t = torch.arange(grid_size, device=device).float()          # (G,)
    freqs_1d = torch.outer(t, inv_freq)                         # (G, pairs_axis)

    freqs_x = freqs_1d[:, None, :].expand(grid_size, grid_size, -1)  # (G, G, pairs_axis)
    freqs_y = freqs_1d[None, :, :].expand(grid_size, grid_size, -1)  # (G, G, pairs_axis)

    freqs_grid = torch.cat([freqs_x, freqs_y], dim=-1)          # (G, G, pairs_total)

    cache = torch.stack([torch.cos(freqs_grid), torch.sin(freqs_grid)], dim=-1)  # (G, G, pairs_total, 2)
    cache = cache.reshape(grid_size * grid_size, pairs_total, 2)                  # (T, pairs_total, 2)

    cond_cache = torch.cat([torch.zeros(cls_token_num, pairs_total, 2, device=device), cache], dim=0)
    return cond_cache


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    x: (B, T, H, D) where D=head_dim
    freqs_cis: (B, T, D//2, 2)
    """
    B, T, H, D = x.shape
    x_ = x.float().reshape(B, T, H, D // 2, 2)

    cos = freqs_cis[..., 0].unsqueeze(2)  # (B, T, 1, D//2)
    sin = freqs_cis[..., 1].unsqueeze(2)  # (B, T, 1, D//2)

    x0 = x_[..., 0]
    x1 = x_[..., 1]
    out0 = x0 * cos - x1 * sin
    out1 = x1 * cos + x0 * sin
    out = torch.stack([out0, out1], dim=-1).flatten(-2)
    return out.type_as(x)


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("inf"),
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """
    logits: (B, T, V) or (B, V)
    """
    if logits.ndim == 3:
        B, T, V = logits.shape
        x = logits.view(B * T, V)
    else:
        x = logits

    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), x.size(-1))
        kth = torch.topk(x, top_k, dim=-1).values[..., -1, None]
        x = x.masked_fill(x < kth, filter_value)

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(x, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)

        remove = cum > top_p
        if min_tokens_to_keep > 1:
            remove[..., :min_tokens_to_keep] = False
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(remove, filter_value)
        x = torch.zeros_like(x).scatter(-1, sorted_idx, sorted_logits)

    if logits.ndim == 3:
        return x.view(B, T, V)
    return x


@dataclass
class ARPGConfig:
    vocab_size: int
    block_size: int                 # seq_len = H*W
    dim: int = 320
    n_layer: int = 12               # total = n_self + n_cross (we split half/half)
    n_head: int = 8
    rope_base: float = 10000.0
    multiple_of: int = 128
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    token_dropout_p: float = 0.1
    resid_dropout_p: float = 0.1
    ffn_dropout_p: float = 0.1
    attn_dropout_p: float = 0.0
    initializer_std: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.type_as(x)) * self.weight


class FeedForward(nn.Module):
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        hidden = int(4 * cfg.dim)
        hidden = int(2 * hidden / 3)  # SwiGLU style
        if cfg.ffn_dim_multiplier is not None:
            hidden = int(cfg.ffn_dim_multiplier * hidden)
        hidden = find_multiple(hidden, cfg.multiple_of)

        self.w1 = nn.Linear(cfg.dim, hidden, bias=False)
        self.w3 = nn.Linear(cfg.dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.dim, bias=False)
        self.drop = nn.Dropout(cfg.ffn_dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class SelfAttention(nn.Module):
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        assert cfg.dim % cfg.n_head == 0
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.dim // cfg.n_head

        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.proj_drop = nn.Dropout(cfg.resid_dropout_p)

        self.kv_cache = False
        self.k_cache = None  # (B, H, Tk, D)
        self.v_cache = None

    def reset_cache(self):
        self.k_cache, self.v_cache = None, None

    def update_cache(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # k,v: (B, H, T, D)
        if self.k_cache is None:
            self.k_cache, self.v_cache = k, v
        else:
            self.k_cache = torch.cat([self.k_cache, k], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)
        return self.k_cache, self.v_cache

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.kv_cache:
            k, v = self.update_cache(k, v)

        # training: causal; inference: non-causal (block-wise)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            is_causal=True if self.training else False,
            dropout_p=self.cfg.attn_dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj_drop(self.proj(out))
        return out


class CrossAttention(nn.Module):
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        assert cfg.dim % cfg.n_head == 0
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.dim // cfg.n_head

        self.to_q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.proj_drop = nn.Dropout(cfg.resid_dropout_p)

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, freqs_cis_q: torch.Tensor) -> torch.Tensor:
        """
        x: (B, Tq, C)
        k,v: (B, H, Tk, D)  (already RoPE applied to k)
        freqs_cis_q: (B, Tq, D//2, 2)
        """
        B, Tq, C = x.shape
        q = self.to_q(x).view(B, Tq, self.n_head, self.head_dim)
        q = apply_rotary_emb(q, freqs_cis_q)
        q = q.transpose(1, 2)  # (B, H, Tq, D)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            is_causal=True if self.training else False,
            dropout_p=self.cfg.attn_dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, Tq, C)
        out = self.proj_drop(self.proj(out))
        return out


class SelfBlock(nn.Module):
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        self.attn = SelfAttention(cfg)
        self.ffn = FeedForward(cfg)
        self.n1 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.n2 = RMSNorm(cfg.dim, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), freqs_cis=freqs_cis)
        x = x + self.ffn(self.n2(x))
        return x


class CrossBlock(nn.Module):
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        self.attn = CrossAttention(cfg)
        self.ffn = FeedForward(cfg)
        self.n1 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.n2 = RMSNorm(cfg.dim, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, freqs_cis_q: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), k=k, v=v, freqs_cis_q=freqs_cis_q)
        x = x + self.ffn(self.n2(x))
        return x


class ARPGTransformer(nn.Module):
    """
    Unconditional ARPG:
      - tokens: [0..vocab-1]
      - mask token id: vocab
      - bos token id: vocab+1
    """
    def __init__(self, cfg: ARPGConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.block_size > 0

        self.mask_token_id = cfg.vocab_size
        self.bos_token_id = cfg.vocab_size + 1

        self.tok_emb = nn.Embedding(cfg.vocab_size + 2, cfg.dim)
        self.drop = nn.Dropout(cfg.token_dropout_p)

        n_self = cfg.n_layer // 2
        n_cross = cfg.n_layer - n_self
        self.self_blocks = nn.ModuleList([SelfBlock(cfg) for _ in range(n_self)])
        self.cross_blocks = nn.ModuleList([CrossBlock(cfg) for _ in range(n_cross)])

        self.k_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.kv_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)

        self.out_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # 2D RoPE cache: (1 + T, head_dim//2, 2)
        grid = int(cfg.block_size ** 0.5)
        assert grid * grid == cfg.block_size, "block_size must be a square for 2D RoPE."
        head_dim = cfg.dim // cfg.n_head
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis_2d(grid, head_dim, base=cfg.rope_base, cls_token_num=1),
            persistent=False
        )

        self._init_weights()

        # global KV cache for 2nd pass (k,v after projection + RoPE): (B,H,Tk,D)
        self.kv_cache = False
        self.k_cache = None
        self.v_cache = None

    def _init_weights(self):
        std = self.cfg.initializer_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_kv_cache(self):
        self.k_cache, self.v_cache = None, None
        for b in self.self_blocks:
            b.attn.reset_cache()

    def setup_kv_cache(self, enable: bool = True):
        self.kv_cache = enable
        for b in self.self_blocks:
            b.attn.kv_cache = enable
            b.attn.reset_cache()
        self.k_cache, self.v_cache = None, None

    def _update_global_kv_cache(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # k,v: (B,H,T,D)
        if self.k_cache is None:
            self.k_cache, self.v_cache = k, v
        else:
            self.k_cache = torch.cat([self.k_cache, k], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)
        return self.k_cache, self.v_cache

    def forward_shared(self, input_ids: torch.Tensor, freqs_cis: torch.Tensor, num_query: Optional[int] = None) -> torch.Tensor:
        """
        input_ids: (B, Tx)
        freqs_cis: (B, Tx + Tq, head_dim//2, 2) or (B, Tx+1, ...) in training case
                  We use first Tx positions for keys (Tx tokens),
                  and last Tq positions for queries.
        num_query: if None, set to Tx (paper’s training uses Tx == Tq == seq_len)
        Return logits: (B, Tq, vocab)
        """
        B, Tx = input_ids.shape
        if num_query is None:
            num_query = Tx
        Tq = num_query

        # x positions freqs (for self pass + k,v RoPE)
        freqs_x = freqs_cis[:, :Tx, ...]
        freqs_q = freqs_cis[:, -Tq:, ...]

        x = self.drop(self.tok_emb(input_ids))

        # 1st pass: self blocks
        for blk in self.self_blocks:
            x = blk(x, freqs_cis=freqs_x)

        # project global KV for 2nd pass
        x_kv = self.kv_norm(x)
        k = self.k_proj(x_kv).view(B, Tx, self.cfg.n_head, self.cfg.dim // self.cfg.n_head)
        v = self.v_proj(x_kv).view(B, Tx, self.cfg.n_head, self.cfg.dim // self.cfg.n_head)

        # RoPE on k (aligned with x positions)
        k = apply_rotary_emb(k, freqs_x).transpose(1, 2)  # (B,H,Tx,D)
        v = v.transpose(1, 2)                             # (B,H,Tx,D)

        if self.kv_cache:
            k, v = self._update_global_kv_cache(k, v)

        k_all = self.k_cache if self.kv_cache else k
        v_all = self.v_cache if self.kv_cache else v

        # 2nd pass: queries are all [MASK] tokens
        q_ids = torch.full((B, Tq), self.mask_token_id, device=input_ids.device, dtype=torch.long)
        q = self.tok_emb(q_ids)

        for blk in self.cross_blocks:
            q = blk(q, k=k_all, v=v_all, freqs_cis_q=freqs_q)

        logits = self.head(self.out_norm(q)).float()
        return logits

    def forward(self, token_ids: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        token_ids: (B, T) in raster order
        training does randomized order + shift with BOS inside.
        """
        B, T = token_ids.shape
        assert T == self.cfg.block_size

        # shuffle tokens
        shuffled, orders = batch_seq_shuffle(token_ids)  # (B,T), (B,T)

        # shuffle RoPE positions (exclude BOS position 0)
        freqs = self.freqs_cis.to(token_ids.device)  # (1+T, half,2)
        freqs = freqs.unsqueeze(0).repeat(B, 1, 1, 1)  # (B,1+T,...)
        fixed = freqs[:, :1, ...]                       # BOS
        shuf_freqs, _ = batch_seq_shuffle(freqs[:, 1:, ...], orders=orders)  # align with shuffled token order
        freqs = torch.cat([fixed, shuf_freqs], dim=1)   # (B,1+T,...)

        # teacher forcing input: [BOS] + shuffled[:,:-1]  => length T
        bos = torch.full((B, 1), self.bos_token_id, device=token_ids.device, dtype=torch.long)
        x_in = torch.cat([bos, shuffled[:, :-1]], dim=1)  # (B,T)

        logits = self.forward_shared(x_in, freqs_cis=freqs, num_query=T)      # (B,T,V)

        loss = None
        if targets is not None:
            # targets should be original token_ids, but we train on shuffled order
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shuffled.reshape(-1))

        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        num_samples: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        num_iter: int = 16,
        sample_schedule: str = "arccos",
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Parallel decoding in randomized order.
        Return token indices in raster order: (B, T)
        """
        if device is None:
            device = next(self.parameters()).device

        T = self.cfg.block_size
        freqs_base = self.freqs_cis.to(device).unsqueeze(0)  # (1,1+T,...)

        # random order over positions 1..T
        orders = torch.rand(T, device=device).argsort(dim=0) + 1

        self.eval()
        self.setup_kv_cache(True)

        last_pos = 0
        last_range = torch.arange(0, 1, device=device)  # BOS at pos 0
        pieces = []

        for step in range(num_iter):
            if sample_schedule == "arccos":
                mask_ratio = math.acos((step + 1) / num_iter) / (math.pi * 0.5)
            elif sample_schedule == "cosine":
                mask_ratio = math.cos(math.pi * 0.5 * (step + 1) / num_iter)
            else:
                raise ValueError(f"Unknown sample_schedule={sample_schedule}")

            mask_len = int(T * mask_ratio)
            mask_len = max(1, min(T - last_pos - 1, mask_len))

            num_pred = T - last_pos - mask_len
            if step == num_iter - 1:
                num_pred = T - last_pos
            num_pred = max(1, num_pred)

            next_range = orders[last_pos:last_pos + num_pred]
            last_pos += num_pred

            # build freqs for this step: [freqs of input block positions] + [freqs of query positions]
            freqs_step = torch.cat(
                [freqs_base[:, last_range, ...], freqs_base[:, next_range, ...]],
                dim=1
            ).repeat(num_samples, 1, 1, 1)  # (B, Tx+Tq, ...)

            if step == 0:
                inp = torch.full((num_samples, 1), self.bos_token_id, device=device, dtype=torch.long)
            else:
                inp = pieces[-1]  # tokens generated in last step (B, Tx)

            logits = self.forward_shared(inp, freqs_cis=freqs_step, num_query=num_pred)  # (B, num_pred, V)
            logits = logits / max(temperature, 1e-5)
            if top_k > 0 or top_p < 1.0:
                logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs.view(-1, probs.size(-1)), num_samples=1).view(num_samples, -1)
            pieces.append(sampled)

            last_range = next_range

        self.setup_kv_cache(False)

        seq = torch.cat(pieces, dim=1)  # (B,T) in "orders" order
        inv = torch.argsort(orders)     # (T,)
        seq = seq[:, inv]               # back to raster order (positions 1..T)
        return seq
