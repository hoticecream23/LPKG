"""
Filtered MRR and Hits@N evaluation following the GMatching protocol.

For each test relation r_q:
  1. Build prototype from K support pairs.
  2. For each query triple (h, r_q, t), rank ALL candidate tail entities.
  3. Remove other true tail entities from the ranking (filtered setting).
  4. Record rank of the true tail.

Reports mean MRR and Hits@{1,5,10} across all query triples, with optional
per-relation breakdown.
"""

import random
from collections import defaultdict
from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Batch


def _score_all_tails(
    encoder,
    proto_net,
    scorer,
    h: int,
    true_t: int,
    all_entities: list[int],
    prototype,
    extractor,
    device,
    batch_size: int = 512,
) -> dict[int, float]:
    """
    Score h paired with every candidate tail entity.
    Returns {entity_id: score}.
    """
    encoder.eval()
    proto_net.eval()
    scorer.eval()

    scores = {}
    for start in range(0, len(all_entities), batch_size):
        batch_ents = all_entities[start: start + batch_size]
        graphs = []
        for t_cand in batch_ents:
            try:
                graphs.append(extractor.extract(h, t_cand))
            except Exception:
                # Empty subgraph fallback: single-node graph
                import torch
                from torch_geometric.data import Data
                graphs.append(Data(
                    x=torch.zeros(2, 4),
                    edge_index=torch.zeros(2, 0, dtype=torch.long),
                    edge_attr=torch.zeros(0, dtype=torch.long),
                    pair=torch.tensor([0, 1], dtype=torch.long),
                    num_nodes=2,
                ))

        batch = Batch.from_data_list(graphs).to(device)
        with torch.no_grad():
            embs = encoder.encode_batch(batch)          # [B, D]
            s = scorer(embs, prototype)                 # [B]
        for eid, sc in zip(batch_ents, s.cpu().tolist()):
            scores[eid] = sc

    return scores


def evaluate(
    encoder,
    proto_net,
    scorer,
    kg,
    extractor,
    cfg: dict,
    device,
    split: str = "val",
    verbose: bool = False,
    all_true_triples: Optional[dict[tuple[int, int], set[int]]] = None,
) -> dict[str, float]:
    """
    Filtered MRR / Hits@N evaluation.

    Args:
        encoder, proto_net, scorer: model components
        kg:         KGData for the split to evaluate
        extractor:  SubgraphExtractor
        cfg:        config dict (needs 'K', 'num_query')
        device:     torch device
        split:      label for logging only
        all_true_triples: {(h, r): set(true_tails)} for filtering.
                    If None, no filtering beyond the query triple itself.

    Returns:
        dict with mrr, hits@1, hits@5, hits@10
    """
    K = cfg["K"]
    ranks = []
    per_rel_ranks: dict[int, list[int]] = defaultdict(list)

    encoder.eval()
    proto_net.eval()
    scorer.eval()

    for r, pairs in kg.rel2triples.items():
        if len(pairs) < K + 1:
            continue

        random.shuffle(pairs)
        support_pairs = pairs[:K]
        query_pairs = pairs[K:]

        # Build prototype
        sup_graphs = []
        for h, t in support_pairs:
            try:
                sup_graphs.append(extractor.extract(h, t))
            except Exception:
                continue
        if not sup_graphs:
            continue

        sup_batch = Batch.from_data_list(sup_graphs).to(device)
        with torch.no_grad():
            sup_embs = encoder.encode_batch(sup_batch)   # [K, D]
            prototype = proto_net.build_prototype(sup_embs)  # [D]

        all_entities = kg.all_entities

        for h, true_t in query_pairs:
            score_map = _score_all_tails(
                encoder, proto_net, scorer,
                h, true_t, all_entities, prototype, extractor, device,
            )

            # Filtered ranking: exclude other known true tails for (h, r)
            if all_true_triples is not None:
                true_tails = all_true_triples.get((h, r), set()) - {true_t}
            else:
                true_tails = set()

            true_score = score_map.get(true_t, float("-inf"))
            rank = 1
            for eid, sc in score_map.items():
                if eid != true_t and eid not in true_tails:
                    if sc > true_score:
                        rank += 1

            ranks.append(rank)
            per_rel_ranks[r].append(rank)

    if not ranks:
        return {"mrr": 0.0, "hits@1": 0.0, "hits@5": 0.0, "hits@10": 0.0}

    ranks_arr = np.array(ranks, dtype=float)
    mrr = float(np.mean(1.0 / ranks_arr))
    h1 = float(np.mean(ranks_arr <= 1))
    h5 = float(np.mean(ranks_arr <= 5))
    h10 = float(np.mean(ranks_arr <= 10))

    metrics = {"mrr": mrr, "hits@1": h1, "hits@5": h5, "hits@10": h10}

    if verbose:
        print(f"\n[{split}] MRR={mrr:.4f}  H@1={h1:.4f}  H@5={h5:.4f}  H@10={h10:.4f}")
        print(f"  Evaluated {len(ranks)} queries across {len(per_rel_ranks)} relations")

    return metrics


def evaluate_multi_seed(
    train_fn,
    cfg: dict,
    num_seeds: int = 5,
    base_seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """
    Run training+evaluation over multiple seeds; return mean ± std for each metric.
    """
    all_metrics: dict[str, list[float]] = defaultdict(list)
    for i in range(num_seeds):
        seed_cfg = {**cfg, "seed": base_seed + i, "use_wandb": False}
        metrics = train_fn(seed_cfg)
        for k, v in metrics.items():
            all_metrics[k].append(v)

    result = {}
    for k, vals in all_metrics.items():
        arr = np.array(vals)
        result[k] = (float(arr.mean()), float(arr.std()))
    return result
