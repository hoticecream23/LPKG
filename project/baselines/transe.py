"""
TransE baseline — static embedding, no few-shot support.

Trained on all seen-relation triples; evaluated on test triples of unseen
relations (giving a lower-bound reference point).

Score: -||h + r - t||_2  (higher = more likely)
"""

import argparse
import random
import yaml
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class TransE(nn.Module):
    def __init__(self, num_entities: int, num_rels: int, dim: int = 200,
                 margin: float = 1.0, norm: int = 2):
        super().__init__()
        self.norm = norm
        self.margin = margin
        self.ent_emb = nn.Embedding(num_entities, dim)
        self.rel_emb = nn.Embedding(num_rels, dim)
        nn.init.uniform_(self.ent_emb.weight, -6 / dim**0.5, 6 / dim**0.5)
        nn.init.uniform_(self.rel_emb.weight, -6 / dim**0.5, 6 / dim**0.5)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h_e = F.normalize(self.ent_emb(h), dim=-1)
        r_e = self.rel_emb(r)
        t_e = F.normalize(self.ent_emb(t), dim=-1)
        return -torch.norm(h_e + r_e - t_e, p=self.norm, dim=-1)

    def forward(self, pos_h, pos_r, pos_t, neg_h, neg_r, neg_t):
        pos_score = self.score(pos_h, pos_r, pos_t)
        neg_score = self.score(neg_h, neg_r, neg_t)
        return F.relu(self.margin - pos_score + neg_score).mean()


def train_transe(cfg: dict):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from matching import load_nell_one

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_kg, val_kg, test_kg, e2id, r2id = load_nell_one(cfg["data_dir"])

    model = TransE(
        num_entities=len(e2id),
        num_rels=len(r2id),
        dim=cfg.get("entity_dim", 200),
        margin=cfg.get("margin", 1.0),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    triples = train_kg.triples
    all_ents = list(range(len(e2id)))

    for epoch in range(cfg.get("epochs", 200)):
        model.train()
        random.shuffle(triples)
        total_loss = 0.0
        for i in range(0, len(triples), 512):
            batch = triples[i: i + 512]
            if not batch:
                continue
            pos_h = torch.tensor([x[0] for x in batch], device=device)
            pos_r = torch.tensor([x[1] for x in batch], device=device)
            pos_t = torch.tensor([x[2] for x in batch], device=device)
            neg_t = torch.tensor(
                [random.choice(all_ents) for _ in batch], device=device
            )
            loss = model(pos_h, pos_r, pos_t, pos_h, pos_r, neg_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: loss={total_loss:.4f}")

    # Evaluate (unfiltered, test relations may be unseen)
    model.eval()
    ranks = []
    with torch.no_grad():
        for r, pairs in test_kg.rel2triples.items():
            for h, true_t in pairs[:50]:   # cap per relation for speed
                h_t = torch.tensor([h], device=device)
                r_t = torch.tensor([r], device=device)
                all_t = torch.arange(len(e2id), device=device)
                scores = model.score(
                    h_t.expand(len(e2id)),
                    r_t.expand(len(e2id)),
                    all_t,
                ).cpu().numpy()
                true_score = scores[true_t]
                rank = int((scores > true_score).sum()) + 1
                ranks.append(rank)

    arr = np.array(ranks, dtype=float)
    print(f"\nTransE Test  MRR={np.mean(1/arr):.4f}  H@1={np.mean(arr<=1):.4f}  H@10={np.mean(arr<=10):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../configs/nell_one_k5.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train_transe(cfg)
