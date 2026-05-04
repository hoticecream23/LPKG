"""
GMatching baseline (Xiong et al., 2018) — One-Shot Relational Learning.

Uses a neighbor encoder (GNN over 1-hop neighborhoods) + matching network
(cosine similarity with learned metric) for one-shot link prediction.

This is a simplified re-implementation for comparison purposes.
Refer to the original repo for the full paper implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import yaml
import argparse
from collections import defaultdict
from torch_geometric.nn import SAGEConv


class NeighborEncoder(nn.Module):
    """Encode an entity's 1-hop neighborhood into a fixed vector."""

    def __init__(self, num_ents: int, num_rels: int, dim: int = 100):
        super().__init__()
        self.ent_emb = nn.Embedding(num_ents, dim)
        self.rel_emb = nn.Embedding(num_rels * 2 + 1, dim)  # +1 for padding
        self.lstm = nn.LSTM(dim * 2, dim, batch_first=True)
        self.dim = dim
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, entity: int, neighbors: list[tuple[int, int]],
                device) -> torch.Tensor:
        """
        Args:
            entity: entity id
            neighbors: list of (relation_id, neighbor_entity_id) pairs

        Returns:
            [dim] entity encoding
        """
        if not neighbors:
            return self.ent_emb(torch.tensor(entity, device=device))

        # Cap at 50 neighbors
        if len(neighbors) > 50:
            neighbors = random.sample(neighbors, 50)

        rels = torch.tensor([r for r, _ in neighbors], device=device)
        ents = torch.tensor([e for _, e in neighbors], device=device)
        r_embs = self.rel_emb(rels)                # [N, dim]
        e_embs = self.ent_emb(ents)                # [N, dim]
        inputs = torch.cat([r_embs, e_embs], dim=-1).unsqueeze(0)  # [1, N, 2*dim]
        _, (h_n, _) = self.lstm(inputs)
        return h_n.squeeze(0).squeeze(0)            # [dim]


class GMatchingModel(nn.Module):
    """
    Matching network: pair encoding via neighbor LSTM + cosine similarity.
    """

    def __init__(self, num_ents: int, num_rels: int, dim: int = 100):
        super().__init__()
        self.encoder = NeighborEncoder(num_ents, num_rels, dim)
        # Pair encoder: concat head and tail neighbor encodings → pair emb
        self.pair_proj = nn.Linear(dim * 2, dim)
        self.dim = dim

    def encode_pair(self, h: int, t: int, adj, device) -> torch.Tensor:
        h_enc = self.encoder(h, adj.get(h, []), device)
        t_enc = self.encoder(t, adj.get(t, []), device)
        return F.relu(self.pair_proj(torch.cat([h_enc, t_enc])))

    def forward(self, support_pairs, query_pair, adj, device):
        s_embs = torch.stack([
            self.encode_pair(h, t, adj, device) for h, t in support_pairs
        ])                                                         # [K, dim]
        q_emb = self.encode_pair(*query_pair, adj, device)        # [dim]

        proto = s_embs.mean(0)                                     # [dim]
        score = F.cosine_similarity(q_emb.unsqueeze(0), proto.unsqueeze(0))
        return score.squeeze()


def build_adj(triples):
    """Build adjacency list: {entity: [(rel, neighbor), ...]}"""
    adj = defaultdict(list)
    for h, r, t in triples:
        adj[h].append((r, t))
        adj[t].append((r, h))
    return adj


def train_gmatching(cfg: dict):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from matching import load_nell_one, KGData

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_kg, val_kg, test_kg, e2id, r2id = load_nell_one(cfg["data_dir"])
    adj = build_adj(train_kg.triples)

    model = GMatchingModel(len(e2id), len(r2id), dim=100).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))

    K = cfg.get("K", 1)
    relations = [
        r for r, pairs in train_kg.rel2triples.items()
        if len(pairs) >= K + 5
    ]

    print(f"Training GMatching K={K} on {len(relations)} relations ...")
    for step in range(1, cfg.get("max_steps", 30000) + 1):
        model.train()
        r = random.choice(relations)
        pairs = train_kg.rel2triples[r].copy()
        random.shuffle(pairs)
        support = pairs[:K]
        query_pos = random.choice(pairs[K:])

        # Negative: corrupt tail
        all_ents = train_kg.all_entities
        neg_t = random.choice(all_ents)
        query_neg = (query_pos[0], neg_t)

        score_pos = model(support, query_pos, adj, device)
        score_neg = model(support, query_neg, adj, device)

        loss = F.relu(1.0 - score_pos + score_neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 1000 == 0:
            print(f"  step {step} loss={loss.item():.4f}")

    # Quick eval on test
    model.eval()
    ranks = []
    with torch.no_grad():
        for r, pairs in test_kg.rel2triples.items():
            if len(pairs) < K + 1:
                continue
            support = pairs[:K]
            for h, true_t in pairs[K:K + 20]:
                candidates = test_kg.all_entities[:500]  # sample for speed
                if true_t not in candidates:
                    candidates = [true_t] + candidates[:499]

                scores = {e: model(support, (h, e), adj, device).item()
                          for e in candidates}
                true_score = scores[true_t]
                rank = sum(1 for s in scores.values() if s > true_score) + 1
                ranks.append(rank)

    arr = np.array(ranks, dtype=float)
    print(f"\nGMatching Test  MRR={np.mean(1/arr):.4f}  H@1={np.mean(arr<=1):.4f}  H@10={np.mean(arr<=10):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../configs/nell_one_k5.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train_gmatching(cfg)
