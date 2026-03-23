"""Small GPT model for tensor phase transition experiments."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import CONFIG


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.shape
        q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (self.d_head ** -0.5)
        if mask is not None:
            att = att.masked_fill(mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.W_O(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.W_FFN1 = nn.Linear(d_model, d_ff, bias=False)
        self.W_FFN2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_FFN2(F.gelu(self.W_FFN1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ffn(self.ln2(x))
        return x


class SmallGPT(nn.Module):
    def __init__(
        self,
        n_layers: int = CONFIG["n_layers"],
        d_model: int = CONFIG["d_model"],
        n_heads: int = CONFIG["n_heads"],
        d_ff: int = CONFIG["d_ff"],
        vocab_size: int = CONFIG["vocab_size"],
        context_length: int = CONFIG["context_length"],
    ):
        super().__init__()
        self.d_model = d_model
        self.context_length = context_length

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(1, 1, context_length, context_length)),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor = None
    ) -> tuple:
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos

        for block in self.blocks:
            x = block(x, self.causal_mask)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss

    def get_linear_layers(self) -> dict:
        """Return a dict mapping layer names to their weight tensors.

        Names follow the pattern: block_{i}.{W_Q|W_K|W_V|W_O|W_FFN1|W_FFN2}
        """
        layers = {}
        for i, block in enumerate(self.blocks):
            layers[f"block_{i}.W_Q"] = block.attn.W_Q.weight
            layers[f"block_{i}.W_K"] = block.attn.W_K.weight
            layers[f"block_{i}.W_V"] = block.attn.W_V.weight
            layers[f"block_{i}.W_O"] = block.attn.W_O.weight
            layers[f"block_{i}.W_FFN1"] = block.ffn.W_FFN1.weight
            layers[f"block_{i}.W_FFN2"] = block.ffn.W_FFN2.weight
        return layers

    def get_reshape_config(self, layer_name: str) -> tuple:
        """Return (shape_in, shape_out) for a given layer name.

        shape_in and shape_out must have the same length (= number of MPO sites).
        """
        r256 = CONFIG["reshape_256"]    # [4, 4, 4, 4]
        r1024 = CONFIG["reshape_1024"]  # [4, 4, 4, 16]

        if "W_Q" in layer_name or "W_K" in layer_name or "W_V" in layer_name or "W_O" in layer_name:
            # (d_model, d_model) -> both sides use reshape_256
            return r256, r256
        elif "W_FFN1" in layer_name:
            # W_FFN1.weight shape: (d_ff, d_model) -> shape_out=r1024, shape_in=r256
            return r256, r1024
        elif "W_FFN2" in layer_name:
            # W_FFN2.weight shape: (d_model, d_ff) -> shape_out=r256, shape_in=r1024
            return r1024, r256
        else:
            raise ValueError(f"Unknown layer name: {layer_name}")
