"""
Relational GNN encoders: CompGCN and R-GCN.

CompGCN (Vashishth et al., 2020) jointly embeds entities and relations via
composition operations applied to neighboring (entity, relation) pairs before
aggregation, avoiding the O(R) parameter blowup of R-GCN's basis decomposition.

After encoding, the representation for a pair (h, t) is:
    e_pair = MLP([e_h || e_t || mean_pool(subgraph)])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax


# ---------------------------------------------------------------------------
# Composition operations
# ---------------------------------------------------------------------------

def compose(x_e: Tensor, x_r: Tensor, op: str) -> Tensor:
    """Element-wise composition of entity and relation embeddings."""
    if op == "sub":
        return x_e - x_r
    elif op == "mul":
        return x_e * x_r
    elif op == "corr":
        # Circular correlation via FFT: real(ifft(conj(fft(a)) * fft(b)))
        fa = torch.fft.rfft(x_e, dim=-1)
        fb = torch.fft.rfft(x_r, dim=-1)
        return torch.fft.irfft(fa.conj() * fb, n=x_e.shape[-1], dim=-1)
    else:
        raise ValueError(f"Unknown composition op: {op}")


# ---------------------------------------------------------------------------
# CompGCN layer
# ---------------------------------------------------------------------------

class CompGCNLayer(MessagePassing):
    """
    Single CompGCN message-passing layer.

    Messages from neighbor j to i via relation r:
        m_{j->i} = W_dir * compose(h_j, h_r, op)

    where dir ∈ {original, inverse, self-loop} has separate weight matrices.
    Relation embeddings are also updated after aggregation.
    """

    def __init__(self, in_dim: int, out_dim: int, num_rels: int, op: str = "sub",
                 dropout: float = 0.2):
        super().__init__(aggr="add")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.op = op
        self.dropout = dropout
        self.num_rels = num_rels  # original relations (inverse added internally)

        # Three weight matrices: forward, inverse, self-loop
        self.W_fwd = nn.Linear(in_dim, out_dim, bias=False)
        self.W_inv = nn.Linear(in_dim, out_dim, bias=False)
        self.W_self = nn.Linear(in_dim, out_dim, bias=False)

        # Relation update projection
        self.W_rel = nn.Linear(in_dim, out_dim, bias=False)

        self.bn = nn.BatchNorm1d(out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_fwd.weight)
        nn.init.xavier_uniform_(self.W_inv.weight)
        nn.init.xavier_uniform_(self.W_self.weight)
        nn.init.xavier_uniform_(self.W_rel.weight)

    def forward(
        self,
        x: Tensor,           # [N, in_dim]
        edge_index: Tensor,  # [2, E]
        edge_type: Tensor,   # [E] — original relation ids (inverse handled below)
        rel_emb: Tensor,     # [2*R, in_dim] — original + inverse embeddings
    ) -> tuple[Tensor, Tensor]:
        N = x.size(0)

        # Forward pass
        out_fwd = self.propagate(
            edge_index, x=x, rel_emb=rel_emb, edge_type=edge_type,
            W=self.W_fwd, is_inv=False, size=(N, N),
        )

        # Inverse pass (swap src/dst, use inverse relation ids)
        inv_edge_index = edge_index[[1, 0]]
        inv_edge_type = edge_type + self.num_rels  # inverse offset
        out_inv = self.propagate(
            inv_edge_index, x=x, rel_emb=rel_emb, edge_type=inv_edge_type,
            W=self.W_inv, is_inv=True, size=(N, N),
        )

        # Self-loop
        out_self = self.W_self(x)

        out = out_fwd + out_inv + out_self
        out = self.bn(out)
        out = F.relu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)

        # Update relation embeddings (only original relations)
        new_rel_emb = self.W_rel(rel_emb)

        return out, new_rel_emb

    def message(self, x_j: Tensor, rel_emb: Tensor, edge_type: Tensor,
                W: nn.Linear, is_inv: bool) -> Tensor:
        r_emb = rel_emb[edge_type]        # [E, in_dim]
        msg = compose(x_j, r_emb, self.op)
        return W(msg)


# ---------------------------------------------------------------------------
# Full CompGCN encoder
# ---------------------------------------------------------------------------

class CompGCN(nn.Module):
    """
    Multi-layer CompGCN encoder.

    Args:
        num_entities: Size of entity vocabulary.
        num_rels:     Number of original (non-inverse) relation types.
        entity_dim:   Entity embedding dimension.
        relation_dim: Relation embedding dimension (= entity_dim for composition).
        num_layers:   Number of CompGCN layers.
        op:           Composition operator: 'sub', 'mul', or 'corr'.
        dropout:      Dropout probability.
        pair_dim:     Output dimension of the pair MLP.
    """

    def __init__(
        self,
        num_entities: int,
        num_rels: int,
        entity_dim: int = 200,
        relation_dim: int = 200,
        num_layers: int = 2,
        op: str = "sub",
        dropout: float = 0.2,
        pair_dim: int = 200,
    ):
        super().__init__()
        assert entity_dim == relation_dim, \
            "CompGCN requires entity_dim == relation_dim for composition"
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.num_rels = num_rels
        self.pair_dim = pair_dim

        # Learnable initial embeddings (num_rels * 2 for inverse relations)
        self.ent_emb = nn.Embedding(num_entities, entity_dim)
        self.rel_emb = nn.Embedding(num_rels * 2, relation_dim)

        self.layers = nn.ModuleList([
            CompGCNLayer(entity_dim, entity_dim, num_rels, op, dropout)
            for _ in range(num_layers)
        ])

        # Pair representation MLP: [h || t || mean_pool] -> pair_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(entity_dim * 3, pair_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, pair_dim),
        )

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def encode_graph(
        self, node_ids: Tensor, edge_index: Tensor, edge_type: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Run CompGCN layers on a (sub)graph.

        Args:
            node_ids:   [N] global entity ids for nodes in the subgraph.
            edge_index: [2, E] local edge index.
            edge_type:  [E] relation ids (must be < num_rels).

        Returns:
            node_emb: [N, entity_dim]
            rel_emb:  [2*num_rels, relation_dim]
        """
        x = self.ent_emb(node_ids)           # [N, D]
        rel = self.rel_emb.weight            # [2R, D]

        for layer in self.layers:
            x, rel = layer(x, edge_index, edge_type, rel)

        return x, rel

    def encode_pair(
        self,
        node_ids: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        pair: Tensor,
    ) -> Tensor:
        """
        Encode a single (h, t) pair from its enclosing subgraph.

        Args:
            node_ids:   [N] global entity ids.
            edge_index: [2, E].
            edge_type:  [E].
            pair:       [2] local indices of (h, t) in the subgraph.

        Returns:
            pair_emb: [pair_dim]
        """
        node_emb, _ = self.encode_graph(node_ids, edge_index, edge_type)
        h_emb = node_emb[pair[0]]              # [D]
        t_emb = node_emb[pair[1]]              # [D]
        pool = node_emb.mean(dim=0)            # [D]
        cat = torch.cat([h_emb, t_emb, pool])  # [3D]
        return self.pair_mlp(cat)              # [pair_dim]

    def encode_batch(self, batch) -> Tensor:
        """
        Encode a PyG Batch of subgraphs.

        Returns:
            pair_embs: [B, pair_dim]
        """
        from torch_geometric.utils import unbatch
        node_emb, _ = self.encode_graph(
            batch.node_ids, batch.edge_index, batch.edge_attr
        )
        # Per-graph pooling using batch.batch assignment
        from torch_geometric.nn import global_mean_pool
        pool = global_mean_pool(node_emb, batch.batch)  # [B, D]

        # Retrieve h and t embeddings using pair offsets
        # batch.pair gives local indices per graph, cumsum offsets them
        pair = batch.pair               # [2*B] or [B, 2]
        if pair.dim() == 1:
            pair = pair.view(-1, 2)     # [B, 2]

        # Global indices after batching
        ptr = batch.ptr                 # [B+1]
        offsets = ptr[:-1]             # [B] — start index of each graph
        h_global = offsets + pair[:, 0]
        t_global = offsets + pair[:, 1]

        h_emb = node_emb[h_global]     # [B, D]
        t_emb = node_emb[t_global]     # [B, D]

        cat = torch.cat([h_emb, t_emb, pool], dim=-1)  # [B, 3D]
        return self.pair_mlp(cat)                        # [B, pair_dim]


# ---------------------------------------------------------------------------
# R-GCN (baseline / fallback)
# ---------------------------------------------------------------------------

class RGCNLayer(MessagePassing):
    """Basis-decomposition R-GCN layer (Schlichtkrull et al., 2018)."""

    def __init__(self, in_dim: int, out_dim: int, num_rels: int,
                 num_bases: int = 30, dropout: float = 0.2):
        super().__init__(aggr="mean")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_rels = num_rels
        self.num_bases = num_bases
        self.dropout = dropout

        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.coeff = nn.Parameter(torch.empty(num_rels, num_bases))
        self.W_self = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coeff)
        nn.init.xavier_uniform_(self.W_self.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        # Combine bases: W[r] = sum_b coeff[r,b] * bases[b]
        W = (self.coeff.unsqueeze(-1).unsqueeze(-1) * self.bases.unsqueeze(0)).sum(1)
        # W: [R, in_dim, out_dim]
        out = self.propagate(edge_index, x=x, edge_type=edge_type, W=W)
        out = out + self.W_self(x) + self.bias
        return F.relu(F.dropout(out, p=self.dropout, training=self.training))

    def message(self, x_j: Tensor, edge_type: Tensor, W: Tensor) -> Tensor:
        # x_j: [E, in_dim], W[edge_type]: [E, in_dim, out_dim]
        Wr = W[edge_type]  # [E, in_dim, out_dim]
        return torch.bmm(x_j.unsqueeze(1), Wr).squeeze(1)  # [E, out_dim]


class RGCN(nn.Module):
    def __init__(self, num_entities: int, num_rels: int, entity_dim: int = 200,
                 num_layers: int = 2, num_bases: int = 30, dropout: float = 0.2,
                 pair_dim: int = 200):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, entity_dim)
        self.layers = nn.ModuleList([
            RGCNLayer(entity_dim, entity_dim, num_rels, num_bases, dropout)
            for _ in range(num_layers)
        ])
        self.pair_mlp = nn.Sequential(
            nn.Linear(entity_dim * 3, pair_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, pair_dim),
        )
        self.pair_dim = pair_dim
        nn.init.xavier_uniform_(self.ent_emb.weight)

    def encode_batch(self, batch) -> Tensor:
        from torch_geometric.nn import global_mean_pool
        x = self.ent_emb(batch.node_ids)
        for layer in self.layers:
            x = layer(x, batch.edge_index, batch.edge_attr)
        pool = global_mean_pool(x, batch.batch)
        pair = batch.pair.view(-1, 2)
        ptr = batch.ptr
        offsets = ptr[:-1]
        h_emb = x[offsets + pair[:, 0]]
        t_emb = x[offsets + pair[:, 1]]
        return self.pair_mlp(torch.cat([h_emb, t_emb, pool], dim=-1))


def build_encoder(cfg: dict, num_entities: int, num_rels: int) -> nn.Module:
    """Factory: instantiate encoder from config dict."""
    kind = cfg.get("encoder", "compgcn")
    d = cfg.get("entity_dim", 200)
    pair_dim = d
    if kind == "compgcn":
        return CompGCN(
            num_entities=num_entities,
            num_rels=num_rels,
            entity_dim=d,
            relation_dim=cfg.get("relation_dim", d),
            num_layers=cfg.get("num_layers", 2),
            op=cfg.get("comp_op", "sub"),
            dropout=cfg.get("dropout", 0.2),
            pair_dim=pair_dim,
        )
    elif kind == "rgcn":
        return RGCN(
            num_entities=num_entities,
            num_rels=num_rels,
            entity_dim=d,
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.2),
            pair_dim=pair_dim,
        )
    else:
        raise ValueError(f"Unknown encoder: {kind}")
