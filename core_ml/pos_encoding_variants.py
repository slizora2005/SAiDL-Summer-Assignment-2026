"""
pos_encoding_variants.py  –  Pluggable positional encodings for Core ML Part 3.

Import this module BEFORE calling build_transformer so the registry is
populated.  train.py already does `import pos_encoding_variants` for you
after the patch below.

Registered names (pass via --pos_encoding_type):
  rope      –  Rotary Positional Embedding (Su et al. 2021)
  alibi     –  Attention with Linear Biases (Press et al. 2021)
  relative  –  Relative PE with learned embeddings (Shaw et al. 2018)

How each one integrates
-----------------------
  sinusoidal / learned : added to token embeddings BEFORE the decoder stack.
                         Handled entirely in model.py (already working).

  rope / alibi / relative : must act INSIDE the attention dot-product, not on
                            the embeddings. The trick used here:
                              1. The PE class registered in POS_ENCODING_REGISTRY
                                 is a *pass-through* at the embedding stage
                                 (returns x unchanged).
                              2. It stores itself on cfg so each attention block
                                 can call it during its forward pass.
                              3. The three attention wrappers at the bottom of
                                 this file (RoPeAttention, ALiBiAttention,
                                 RelativeAttention) wrap any existing attention
                                 class and apply the PE inside the dot-product.

Usage example
-------------
    python train.py --pos_encoding_type rope   --attention_type standard
    python train.py --pos_encoding_type alibi  --attention_type gqa
    python train.py --pos_encoding_type relative --attention_type standard

    # Extrapolation test  (train on 512, eval at 512/1024/2048)
    python train.py --pos_encoding_type rope --seq_len 512 --run_name rope_extrap
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import register_pos_encoding, register_attention, ATTENTION_REGISTRY


# ─────────────────────────────────────────────────────────────────────────────
# Helper: thin pass-through base used by all three variants.
# ─────────────────────────────────────────────────────────────────────────────
class _PassThroughPE(nn.Module):
    """
    Does NOT modify the token embeddings.
    Stores itself on cfg so attention blocks can retrieve it.
    Subclasses implement the actual position logic (called inside attention).
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__()
        self.d_model  = d_model
        self.seq_len  = seq_len
        self.dropout  = nn.Dropout(dropout)
        self._cfg_ref = None          # set by build_transformer patch below

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Called at the embedding stage – just applies dropout, no position added."""
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  RoPE  –  Rotary Positional Embedding
# ─────────────────────────────────────────────────────────────────────────────
@register_pos_encoding("rope")
class RoPEEncoding(_PassThroughPE):
    """
    RoPE from "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    (Su et al. 2021).

    Rotates Q and K in 2D subspaces of the head dimension so that the
    dot-product naturally encodes *relative* distance without adding anything
    to the input embeddings.

    Positional interpolation: set rope_scale = train_len / eval_len
    (e.g. 0.25 for training on 512 and evaluating on 2048).
    Controlled by cfg.rope_scale (added to config.py via train.py patch).
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__(d_model, seq_len, dropout)
        # Cache will be built lazily in get_cos_sin() once we know head_dim
        self._cos: dict[int, torch.Tensor] = {}
        self._sin: dict[int, torch.Tensor] = {}

    # ------------------------------------------------------------------
    def _build_cache(self, head_dim: int, length: int,
                     device: torch.device, scale: float = 1.0) -> None:
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
        )
        t     = torch.arange(length, device=device).float() * scale   # positional interpolation: scale = train_len / eval_len
        freqs = torch.outer(t, inv_freq)                    # [L, head_dim/2]
        emb   = torch.cat([freqs, freqs], dim=-1)           # [L, head_dim]
        self._cos[head_dim] = emb.cos()
        self._sin[head_dim] = emb.sin()

    def get_cos_sin(self, head_dim: int, seq_len: int,
                    device: torch.device, scale: float = 1.0):
        if (head_dim not in self._cos
                or self._cos[head_dim].shape[0] < seq_len
                or self._cos[head_dim].device != device):
            self._build_cache(head_dim, seq_len, device, scale)
        return (
            self._cos[head_dim][:seq_len].unsqueeze(0).unsqueeze(0),
            self._sin[head_dim][:seq_len].unsqueeze(0).unsqueeze(0),
        )

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def apply(self, q: torch.Tensor, k: torch.Tensor,
              scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate Q and K.  q/k: [B, H, T, head_dim]."""
        T        = q.shape[2]
        head_dim = q.shape[3]
        cos, sin = self.get_cos_sin(head_dim, T, q.device, scale)
        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin
        return q_rot, k_rot


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ALiBi  –  Attention with Linear Biases
# ─────────────────────────────────────────────────────────────────────────────
@register_pos_encoding("alibi")
class ALiBiEncoding(_PassThroughPE):
    """
    ALiBi from "Train Short, Test Long: Attention with Linear Biases
    Enables Input Length Extrapolation" (Press et al. 2021).

    Adds a fixed linear penalty −m_h · |i−j| to attention logits.
    No positional information is added to token embeddings.
    Extrapolates far beyond training length since the bias is well-defined
    for any distance.
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__(d_model, seq_len, dropout)
        # Slopes are built lazily once we know n_heads
        self._slopes: torch.Tensor | None = None
        self._n_heads: int | None = None

    @staticmethod
    def _compute_slopes(n: int) -> torch.Tensor:
        def _pow2_slopes(n):
            start = 2 ** (-(2 ** -(math.log2(n) - 3)))
            return [start * (start ** i) for i in range(n)]

        if math.log2(n).is_integer():
            return torch.tensor(_pow2_slopes(n))

        closest = 2 ** math.floor(math.log2(n))
        slopes  = _pow2_slopes(closest)
        slopes += _pow2_slopes(2 * closest)[0::2][: n - closest]
        return torch.tensor(slopes)

    def get_bias(self, n_heads: int, seq_len: int,
                 device: torch.device) -> torch.Tensor:
        """Returns additive bias [1, n_heads, seq_len, seq_len]."""
        if self._slopes is None or self._n_heads != n_heads:
            self._slopes  = self._compute_slopes(n_heads).to(device)
            self._n_heads = n_heads

        pos      = torch.arange(seq_len, device=device)
        dist     = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().float()  # [T,T]
        slopes   = self._slopes.view(n_heads, 1, 1)
        bias     = -slopes * dist.unsqueeze(0)                          # [H,T,T]
        return bias.unsqueeze(0)                                        # [1,H,T,T]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Relative Positional Encoding (Shaw et al.)
# ─────────────────────────────────────────────────────────────────────────────
@register_pos_encoding("relative")
class RelativeEncoding(_PassThroughPE):
    """
    Relative PE from "Self-Attention with Relative Position Representations"
    (Shaw et al. 2018).

    Learns embeddings for each relative offset clipped to ±max_relative.
    Added to attention logits as an extra q·r^T term per head.
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__(d_model, seq_len, dropout)
        self.max_relative = min(seq_len, 128)   # clip; 128 is sufficient for most lengths
        vocab = 2 * self.max_relative + 1
        # head_dim is not known yet; embeddings are built lazily
        self._embeddings: nn.Embedding | None = None
        self._head_dim: int | None = None

    def _ensure_embeddings(self, head_dim: int, device: torch.device) -> None:
        if self._embeddings is None or self._head_dim != head_dim:
            vocab = 2 * self.max_relative + 1
            emb   = nn.Embedding(vocab, head_dim).to(device)
            nn.init.xavier_uniform_(emb.weight)
            self._embeddings = emb
            self._head_dim   = head_dim

    def get_rel_emb(self, head_dim: int, seq_len: int,
                    device: torch.device) -> torch.Tensor:
        """Returns relative key embeddings [T, T, head_dim]."""
        self._ensure_embeddings(head_dim, device)
        r      = torch.arange(seq_len, device=device)
        dist   = (r.unsqueeze(0) - r.unsqueeze(1))          # [T,T]  (i-j)
        dist   = dist.clamp(-self.max_relative, self.max_relative)
        idx    = dist + self.max_relative                    # shift to [0, 2*max]
        return self._embeddings(idx)                         # [T, T, head_dim]


# ─────────────────────────────────────────────────────────────────────────────
# Attention wrappers
# Each wraps any existing attention class and injects the PE inside the
# dot-product. They are registered under the same name as the base class
# but with a pe_type suffix, and train.py selects them automatically.
# ─────────────────────────────────────────────────────────────────────────────

def _make_rope_attention(base_cls):
    """Wraps a base attention class to apply RoPE inside the dot-product."""

    class RoPEAttention(base_cls):
        def __init__(self, d_model, h, dropout, cfg=None):
            super().__init__(d_model, h, dropout, cfg=cfg)
            self._pe_module: RoPEEncoding | None = (
                cfg._pe_instance if cfg is not None else None
            )
            self._rope_scale: float = getattr(cfg, "rope_scale", 1.0)

        def forward(self, q, k, v, mask=None):
            # --- only standard MHA has the simple [B,T,h,d_k] Q/K/V layout ---
            # For other bases (GQA, MQA) we fall back to the base forward and
            # apply RoPE by monkey-patching the scores: not as clean but safe.
            # A cleaner approach: re-implement the full forward here.
            B, T, _ = q.shape
            d_k = self.d_k

            # Project Q always as [B,T,h,d_k]
            Q = self.w_q(q).view(B, T, self.h, d_k).transpose(1, 2)  # [B,h,T,d_k]

            # Project K — handle GQA/MQA (smaller K projection)
            k_out = self.w_k(k)
            k_heads = k_out.shape[-1] // d_k          # 1 for MQA, n_kv for GQA, h for MHA
            K = k_out.view(B, T, k_heads, d_k).transpose(1, 2)        # [B,k_heads,T,d_k]

            v_out = self.w_v(v)
            v_heads = v_out.shape[-1] // d_k
            V = v_out.view(B, T, v_heads, d_k).transpose(1, 2)

            # Expand K/V to match Q heads if needed (MQA/GQA)
            if K.shape[1] != self.h:
                n_rep = self.h // K.shape[1]
                K = K.repeat_interleave(n_rep, dim=1)
                V = V.repeat_interleave(n_rep, dim=1)

            # Apply RoPE rotation to Q and K
            if self._pe_module is not None:
                Q, K = self._pe_module.apply(Q, K, scale=self._rope_scale)

            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
            if mask is not None:
                scores = scores.masked_fill(mask == 0, -1e9)
            scores = scores.softmax(dim=-1)
            scores = self.dropout(scores)

            x = (scores @ V).transpose(1, 2).contiguous().view(B, T, self.d_model)
            return self.w_o(x)

    RoPEAttention.__name__ = f"RoPE_{base_cls.__name__}"
    return RoPEAttention


def _make_alibi_attention(base_cls):
    """Wraps a base attention class to add ALiBi bias before softmax."""

    class ALiBiAttention(base_cls):
        def __init__(self, d_model, h, dropout, cfg=None):
            super().__init__(d_model, h, dropout, cfg=cfg)
            self._pe_module: ALiBiEncoding | None = (
                cfg._pe_instance if cfg is not None else None
            )

        def forward(self, q, k, v, mask=None):
            B, T, _ = q.shape
            d_k = self.d_k

            Q = self.w_q(q).view(B, T, self.h, d_k).transpose(1, 2)

            k_out   = self.w_k(k)
            k_heads = k_out.shape[-1] // d_k
            K = k_out.view(B, T, k_heads, d_k).transpose(1, 2)

            v_out   = self.w_v(v)
            v_heads = v_out.shape[-1] // d_k
            V = v_out.view(B, T, v_heads, d_k).transpose(1, 2)

            if K.shape[1] != self.h:
                n_rep = self.h // K.shape[1]
                K = K.repeat_interleave(n_rep, dim=1)
                V = V.repeat_interleave(n_rep, dim=1)

            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)

            # Add ALiBi bias BEFORE mask and softmax
            if self._pe_module is not None:
                alibi_bias = self._pe_module.get_bias(self.h, T, q.device)
                scores = scores + alibi_bias

            if mask is not None:
                scores = scores.masked_fill(mask == 0, -1e9)
            scores = scores.softmax(dim=-1)
            scores = self.dropout(scores)

            x = (scores @ V).transpose(1, 2).contiguous().view(B, T, self.d_model)
            return self.w_o(x)

    ALiBiAttention.__name__ = f"ALiBi_{base_cls.__name__}"
    return ALiBiAttention


def _make_relative_attention(base_cls):
    """Wraps a base attention class to add relative position q·r^T term."""

    class RelativeAttention(base_cls):
        def __init__(self, d_model, h, dropout, cfg=None):
            super().__init__(d_model, h, dropout, cfg=cfg)
            self._pe_module: RelativeEncoding | None = (
                cfg._pe_instance if cfg is not None else None
            )

        def forward(self, q, k, v, mask=None):
            B, T, _ = q.shape
            d_k = self.d_k

            Q = self.w_q(q).view(B, T, self.h, d_k).transpose(1, 2)

            k_out   = self.w_k(k)
            k_heads = k_out.shape[-1] // d_k
            K = k_out.view(B, T, k_heads, d_k).transpose(1, 2)

            v_out   = self.w_v(v)
            v_heads = v_out.shape[-1] // d_k
            V = v_out.view(B, T, v_heads, d_k).transpose(1, 2)

            if K.shape[1] != self.h:
                n_rep = self.h // K.shape[1]
                K = K.repeat_interleave(n_rep, dim=1)
                V = V.repeat_interleave(n_rep, dim=1)

            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)

            # Add q·r^T relative bias
            if self._pe_module is not None:
                rel_emb = self._pe_module.get_rel_emb(d_k, T, q.device)
                rel_bias = torch.einsum("bhid,ijd->bhij", Q, rel_emb) / math.sqrt(d_k)
                scores = scores + rel_bias

            if mask is not None:
                scores = scores.masked_fill(mask == 0, -1e9)
            scores = scores.softmax(dim=-1)
            scores = self.dropout(scores)

            x = (scores @ V).transpose(1, 2).contiguous().view(B, T, self.d_model)
            return self.w_o(x)

    RelativeAttention.__name__ = f"Relative_{base_cls.__name__}"
    return RelativeAttention


# ─────────────────────────────────────────────────────────────────────────────
# Auto-register wrapped attention variants for every existing attention class.
# e.g.  pos=rope   + attn=standard  → uses RoPEAttention(standard)
#        pos=alibi  + attn=gqa      → uses ALiBiAttention(gqa)
# ─────────────────────────────────────────────────────────────────────────────
_PE_WRAPPERS = {
    "rope":     _make_rope_attention,
    "alibi":    _make_alibi_attention,
    "relative": _make_relative_attention,
}

_BASE_ATTENTION_NAMES = list(ATTENTION_REGISTRY.keys())   # snapshot before we add

for _pe_name, _wrapper_fn in _PE_WRAPPERS.items():
    for _attn_name in _BASE_ATTENTION_NAMES:
        _wrapped_key = f"{_pe_name}__{_attn_name}"        # e.g. "rope__standard"
        ATTENTION_REGISTRY[_wrapped_key] = _wrapper_fn(ATTENTION_REGISTRY[_attn_name])
