"""
Relation prototype construction from K support pair embeddings.

Three aggregation modes:
  - 'mean':        simple average (GMatching baseline)
  - 'attention':   learned scalar weight per support based on neighborhood
                   entropy; contribution over naive mean pooling
  - 'transformer': small transformer encoder over K support embeddings,
                   then mean-pool the contextualized representations
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AttentionPrototype(nn.Module):
    """
    Attention-weighted prototype aggregation.

    The attention score for each support embedding is derived from a learned
    linear projection of its embedding (informativeness proxy).  Optionally
    fused with an external informativeness signal (e.g., entropy of neighbor
    degree distribution precomputed per pair).
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.score_proj = nn.Linear(dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, support_embs: Tensor, entropy_scores: Tensor | None = None) -> Tensor:
        """
        Args:
            support_embs:   [K, dim] support pair embeddings.
            entropy_scores: [K] optional external informativeness scores.

        Returns:
            prototype: [dim]
        """
        # [K, 1] learned attention logits
        logits = self.score_proj(support_embs)  # [K, 1]

        if entropy_scores is not None:
            # Fuse: higher entropy → more diverse neighborhood → more informative
            logits = logits + entropy_scores.unsqueeze(-1).to(logits.device)

        weights = torch.softmax(logits, dim=0)  # [K, 1]
        weights = self.dropout(weights)
        prototype = (weights * support_embs).sum(dim=0)  # [dim]
        return prototype


class TransformerPrototype(nn.Module):
    """
    Transformer encoder over support set, then mean-pool contextualized reps.

    Models interactions between support examples before forming the prototype.
    Uses learned positional encodings since support order is arbitrary.
    """

    def __init__(self, dim: int, num_heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN for stability with small K
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Learnable per-position embedding (max 32 support examples)
        self.pos_emb = nn.Embedding(32, dim)

    def forward(self, support_embs: Tensor, entropy_scores: Tensor | None = None) -> Tensor:
        """
        Args:
            support_embs: [K, dim]

        Returns:
            prototype: [dim]
        """
        K = support_embs.size(0)
        pos = torch.arange(K, device=support_embs.device)
        x = support_embs + self.pos_emb(pos)         # [K, dim]
        x = x.unsqueeze(0)                           # [1, K, dim]  (batch=1)
        out = self.transformer(x).squeeze(0)         # [K, dim]
        return out.mean(dim=0)                        # [dim]


class ProtoNet(nn.Module):
    """
    Full prototype network: encodes support pairs → prototype vector.

    Also exposes a method to compute contrastive loss over a batch of
    relation prototypes (NT-Xent, optional contribution).
    """

    def __init__(self, dim: int, agg: str = "attention", num_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.1,
                 contrastive_temp: float = 0.07):
        super().__init__()
        self.dim = dim
        self.agg = agg
        self.temp = contrastive_temp

        if agg == "attention":
            self.aggregator = AttentionPrototype(dim, dropout)
        elif agg == "transformer":
            self.aggregator = TransformerPrototype(dim, num_heads, num_layers, dropout)
        elif agg == "mean":
            self.aggregator = None
        else:
            raise ValueError(f"Unknown prototype aggregation: {agg}")

        # Final normalization + projection for prototype space
        self.proto_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

    def build_prototype(
        self,
        support_embs: Tensor,
        entropy_scores: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            support_embs:   [K, dim]
            entropy_scores: [K] optional

        Returns:
            prototype: [dim]  (L2-normalized in embedding space)
        """
        if self.agg == "mean" or self.aggregator is None:
            proto = support_embs.mean(dim=0)
        else:
            proto = self.aggregator(support_embs, entropy_scores)

        proto = self.proto_proj(proto)
        return F.normalize(proto, dim=-1)

    def build_batch_prototypes(
        self,
        support_embs: Tensor,
        entropy_scores: Tensor | None = None,
    ) -> Tensor:
        """
        Build prototypes for a meta-batch of tasks.

        Args:
            support_embs:   [B, K, dim]
            entropy_scores: [B, K] optional

        Returns:
            prototypes: [B, dim]
        """
        B, K, D = support_embs.shape
        protos = []
        for i in range(B):
            ent = entropy_scores[i] if entropy_scores is not None else None
            protos.append(self.build_prototype(support_embs[i], ent))
        return torch.stack(protos)  # [B, dim]

    def contrastive_loss(self, prototypes: Tensor) -> Tensor:
        """
        NT-Xent loss over B relation prototypes in a meta-batch.

        Each prototype is its own positive; all others are negatives.
        Pushes different-relation prototypes apart in embedding space.

        Args:
            prototypes: [B, dim]  (already L2-normalized)

        Returns:
            scalar loss
        """
        B = prototypes.size(0)
        if B < 2:
            return prototypes.new_zeros(1).squeeze()

        # Similarity matrix [B, B]
        sim = torch.mm(prototypes, prototypes.t()) / self.temp
        # Mask diagonal (self-similarity)
        mask = torch.eye(B, dtype=torch.bool, device=prototypes.device)
        sim.masked_fill_(mask, float("-inf"))

        # Each row: target is also itself but we want to push away from all others.
        # Standard NT-Xent: positive = augmented view (we don't have one), so we
        # use a uniformity loss variant that simply maximizes average distance.
        # Equivalent to minimizing log-sum-exp of off-diagonal similarities.
        loss = torch.logsumexp(sim.masked_fill(mask, 0.0), dim=1).mean()
        return loss
