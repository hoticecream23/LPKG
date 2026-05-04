"""
Scoring, episodic sampler, and data loading utilities.

Scoring: scaled dot-product similarity between query pair embedding and
         relation prototype.

Episodic sampler: builds (support_set, query_set, negatives) episodes for
                  meta-training from the seen-relation triples.

Type-constrained negative sampling: corrupt head or tail with an entity of
the same observed entity type (domain/range) as seen in the training triples
for that relation.
"""

import os
import random
import pickle
from collections import defaultdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data, Batch


# ---------------------------------------------------------------------------
# Scoring module
# ---------------------------------------------------------------------------

class MatchingScorer(nn.Module):
    """
    Scores query pair embedding against a relation prototype.

    Uses scaled dot-product (cosine similarity after L2 norm is equivalent
    since prototypes are already normalized in ProtoNet.build_prototype).
    """

    def __init__(self, dim: int, temperature: float = 1.0):
        super().__init__()
        # Learnable temperature for sharpening/smoothing
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, query_emb: Tensor, prototype: Tensor) -> Tensor:
        """
        Args:
            query_emb:  [B, dim] or [dim]
            prototype:  [dim] or [B, dim]

        Returns:
            score: scalar or [B]
        """
        q = F.normalize(query_emb, dim=-1)
        p = F.normalize(prototype, dim=-1)
        temp = self.log_temp.exp().clamp(0.01, 10.0)
        if q.dim() == 1:
            return (q * p).sum() / temp
        if p.dim() == 1:
            return (q * p.unsqueeze(0)).sum(-1) / temp
        return (q * p).sum(-1) / temp


# ---------------------------------------------------------------------------
# KG data structures
# ---------------------------------------------------------------------------

class KGData:
    """
    Holds triples for a single relation split (train/val/test).

    Attributes:
        triples:     list of (h, r, t) int tuples
        rel2triples: dict mapping relation id → list of (h, t) pairs
        ent2type:    optional dict entity → set of type strings (for constraints)
        rel2domain:  dict relation id → set of head entity ids seen in training
        rel2range:   dict relation id → set of tail entity ids seen in training
    """

    def __init__(self, triples: list[tuple[int, int, int]]):
        self.triples = triples
        self.rel2triples: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.rel2domain: dict[int, set[int]] = defaultdict(set)
        self.rel2range: dict[int, set[int]] = defaultdict(set)

        for h, r, t in triples:
            self.rel2triples[r].append((h, t))
            self.rel2domain[r].add(h)
            self.rel2range[r].add(t)

        self.all_entities: list[int] = list({e for h, r, t in triples for e in (h, t)})

    def type_constrained_neg(
        self, h: int, t: int, r: int, corrupt: str = "tail"
    ) -> int:
        """Sample a type-constrained negative by corrupting head or tail."""
        candidates = (self.rel2range[r] if corrupt == "tail" else self.rel2domain[r])
        cands = list(candidates - {t if corrupt == "tail" else h})
        if not cands:
            # Fall back to random entity
            cands = self.all_entities
        return random.choice(cands)


# ---------------------------------------------------------------------------
# Episodic dataset
# ---------------------------------------------------------------------------

class EpisodicSampler:
    """
    Samples few-shot episodes for meta-training.

    Each episode = (support_pairs, query_pairs, negative_pairs)
    where support_pairs are K (h,t) pairs for relation r,
    query_pairs are num_query pairs for r, and negatives are
    type-constrained corruptions of the query pairs.
    """

    def __init__(
        self,
        kg: KGData,
        subgraph_extractor,       # SubgraphExtractor instance
        K: int = 5,
        num_query: int = 10,
        num_neg: int = 64,
        relations: Optional[list[int]] = None,
    ):
        self.kg = kg
        self.extractor = subgraph_extractor
        self.K = K
        self.num_query = num_query
        self.num_neg = num_neg

        # Relations eligible for sampling (must have enough triples)
        min_triples = K + num_query
        self.relations = [
            r for r in (relations or list(kg.rel2triples.keys()))
            if len(kg.rel2triples[r]) >= min_triples
        ]

    def sample_episode(self, relation: Optional[int] = None):
        """
        Returns a dict with:
          support_graphs: list of K PyG Data objects
          query_graphs:   list of num_query PyG Data objects
          neg_graphs:     list of num_query * num_neg PyG Data objects
          relation:       int relation id
        """
        r = relation if relation is not None else random.choice(self.relations)
        pairs = self.kg.rel2triples[r].copy()
        random.shuffle(pairs)

        support_pairs = pairs[: self.K]
        query_pairs = pairs[self.K: self.K + self.num_query]

        support_graphs = [self.extractor.extract(h, t) for h, t in support_pairs]
        query_graphs = [self.extractor.extract(h, t) for h, t in query_pairs]

        neg_graphs = []
        for h, t in query_pairs:
            for _ in range(self.num_neg):
                corrupt = random.choice(["head", "tail"])
                neg = self.kg.type_constrained_neg(h, t, r, corrupt=corrupt)
                if corrupt == "tail":
                    neg_graphs.append(self.extractor.extract(h, neg))
                else:
                    neg_graphs.append(self.extractor.extract(neg, t))

        return {
            "relation": r,
            "support_graphs": support_graphs,
            "query_graphs": query_graphs,
            "neg_graphs": neg_graphs,
        }

    def collate_episode(self, episode: dict) -> dict:
        """Batch PyG Data lists into Batch objects for the encoder."""
        return {
            "relation": episode["relation"],
            "support_batch": Batch.from_data_list(episode["support_graphs"]),
            "query_batch": Batch.from_data_list(episode["query_graphs"]),
            "neg_batch": Batch.from_data_list(episode["neg_graphs"]),
        }


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def episode_loss(
    query_scores: Tensor,   # [Q]  scores for positive queries
    neg_scores: Tensor,     # [Q, N_neg]  scores for negatives per query
    margin: float = 0.0,
) -> Tensor:
    """
    Cross-entropy loss: for each query, classify correct pair against N negatives.
    Optionally add a margin.
    """
    Q, N = neg_scores.shape
    # Label 0 = correct class (query is positive)
    # Concatenate [query_score, neg_scores] → logits [Q, 1+N]
    logits = torch.cat([query_scores.unsqueeze(-1), neg_scores], dim=-1)  # [Q, 1+N]
    labels = torch.zeros(Q, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# File I/O for NELL-One / Wiki-One format
# ---------------------------------------------------------------------------

def load_nell_one(data_dir: str) -> tuple[KGData, KGData, KGData, dict, dict]:
    """
    Load NELL-One dataset (GMatching format).

    Directory layout expected:
        data_dir/
          train_tasks.json     relation → list of [h, r, t] triples
          dev_tasks.json
          test_tasks.json
          entity2id.txt
          relation2id.txt
          path_graph           background graph triples

    Returns:
        train_kg, val_kg, test_kg: KGData instances
        entity2id: dict str → int
        relation2id: dict str → int
    """
    import json

    def _load_entity_map(path: str) -> dict[str, int]:
        m = {}
        with open(path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    m[parts[0]] = int(parts[1])
        return m

    def _load_tasks(path: str, e2id: dict, r2id: dict) -> list[tuple[int, int, int]]:
        with open(path) as f:
            tasks = json.load(f)
        triples = []
        for rel, pairs in tasks.items():
            rid = r2id.get(rel, -1)
            for triple in pairs:
                h, r_str, t = triple
                triples.append((e2id.get(h, -1), rid, e2id.get(t, -1)))
        return [(h, r, t) for h, r, t in triples if h != -1 and r != -1 and t != -1]

    e2id = _load_entity_map(os.path.join(data_dir, "entity2id.txt"))
    r2id = _load_entity_map(os.path.join(data_dir, "relation2id.txt"))

    train_triples = _load_tasks(os.path.join(data_dir, "train_tasks.json"), e2id, r2id)
    val_triples = _load_tasks(os.path.join(data_dir, "dev_tasks.json"), e2id, r2id)
    test_triples = _load_tasks(os.path.join(data_dir, "test_tasks.json"), e2id, r2id)

    return KGData(train_triples), KGData(val_triples), KGData(test_triples), e2id, r2id


def load_background_graph(data_dir: str, e2id: dict, r2id: dict) -> tuple[Tensor, Tensor, int]:
    """
    Load the background (path_graph) triples and return edge_index + edge_type.
    Adds reverse edges with relation id offset = num_rels.
    """
    triples = []
    path = os.path.join(data_dir, "path_graph")
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                h, r, t = parts
                hid = e2id.get(h, -1)
                rid = r2id.get(r, -1)
                tid = e2id.get(t, -1)
                if hid != -1 and rid != -1 and tid != -1:
                    triples.append((hid, rid, tid))

    src = [h for h, r, t in triples]
    dst = [t for h, r, t in triples]
    rel = [r for h, r, t in triples]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_type = torch.tensor(rel, dtype=torch.long)
    num_nodes = len(e2id)
    return edge_index, edge_type, num_nodes
