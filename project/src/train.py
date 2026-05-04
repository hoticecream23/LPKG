"""
Meta-training loop with episodic sampling, cosine LR schedule, and wandb logging.
"""

import os
import math
import random
import argparse
import yaml
from copy import deepcopy

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

from encoder import build_encoder
from prototype import ProtoNet
from matching import (
    MatchingScorer,
    EpisodicSampler,
    episode_loss,
    load_nell_one,
    load_background_graph,
)
from subgraph import SubgraphExtractor
from evaluate import evaluate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(optimizer, step: int, warmup_steps: int, total_steps: int, base_lr: float):
    if step < warmup_steps:
        lr = base_lr * step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


# ---------------------------------------------------------------------------
# Build subgraph edge_index from background graph + seen task triples
# ---------------------------------------------------------------------------

def build_subgraph_extractor(cfg, train_kg, e2id, r2id, data_dir):
    edge_index, edge_type, num_nodes = load_background_graph(data_dir, e2id, r2id)
    extractor = SubgraphExtractor(
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=num_nodes,
        hop=cfg["hop"],
        max_nodes=cfg["max_nodes"],
        cache_dir=cfg.get("cache_dir"),
    )
    return extractor, num_nodes


# ---------------------------------------------------------------------------
# Full training function
# ---------------------------------------------------------------------------

def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])

    use_wandb = cfg.get("use_wandb", False)
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg.get("wandb_project", "fs-kgc"),
            name=cfg.get("run_name", "run"),
            config=cfg,
        )

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------
    data_dir = cfg["data_dir"]
    train_kg, val_kg, test_kg, e2id, r2id = load_nell_one(data_dir)
    num_entities = len(e2id)
    num_rels = len(r2id)

    extractor, _ = build_subgraph_extractor(cfg, train_kg, e2id, r2id, data_dir)

    # Precompute all training subgraphs to disk before training starts
    print("Precomputing support subgraphs (this runs once, results cached) ...")
    all_train_pairs = [(h, t) for triples in train_kg.rel2triples.values() for h, t in triples]
    extractor.precompute_all(all_train_pairs)

    sampler = EpisodicSampler(
        kg=train_kg,
        subgraph_extractor=extractor,
        K=cfg["K"],
        num_query=cfg["num_query"],
        num_neg=cfg["num_neg"],
    )

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    encoder = build_encoder(cfg, num_entities, num_rels).to(device)
    proto_net = ProtoNet(
        dim=cfg.get("entity_dim", 200),
        agg=cfg.get("proto_agg", "attention"),
        num_heads=cfg.get("transformer_heads", 4),
        num_layers=cfg.get("transformer_layers", 2),
        dropout=cfg.get("dropout", 0.1),
        contrastive_temp=cfg.get("contrastive_temp", 0.07),
    ).to(device)
    scorer = MatchingScorer(dim=cfg.get("entity_dim", 200)).to(device)

    params = list(encoder.parameters()) + list(proto_net.parameters()) + list(scorer.parameters())
    optimizer = optim.Adam(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-5))

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    max_steps = cfg.get("max_steps", 100_000)
    meta_batch = cfg.get("meta_batch_size", 32)
    eval_every = cfg.get("eval_every", 1000)
    patience = cfg.get("patience", 10)
    warmup = cfg.get("warmup_steps", 1000)
    grad_clip = cfg.get("grad_clip", 1.0)
    use_contrastive = cfg.get("use_contrastive", True)
    contrastive_weight = cfg.get("contrastive_weight", 0.1)

    best_val_mrr = 0.0
    no_improve = 0
    best_state = None

    print(f"Training on {device} | steps={max_steps} | K={cfg['K']}")

    for step in tqdm(range(1, max_steps + 1)):
        encoder.train()
        proto_net.train()
        scorer.train()

        lr = cosine_lr(optimizer, step, warmup, max_steps, cfg["lr"])
        optimizer.zero_grad()

        total_loss = 0.0
        batch_protos = []

        for _ in range(meta_batch):
            ep = sampler.sample_episode()
            col = sampler.collate_episode(ep)

            sup_batch = col["support_batch"].to(device)
            qry_batch = col["query_batch"].to(device)
            neg_batch = col["neg_batch"].to(device)

            # Encode support pairs → prototype
            sup_embs = encoder.encode_batch(sup_batch)   # [K, D]
            proto = proto_net.build_prototype(sup_embs)  # [D]
            batch_protos.append(proto)

            # Encode query and negatives
            qry_embs = encoder.encode_batch(qry_batch)   # [Q, D]
            neg_embs = encoder.encode_batch(neg_batch)   # [Q*N, D]

            Q = qry_embs.size(0)
            N = neg_embs.size(0) // Q
            neg_embs = neg_embs.view(Q, N, -1)           # [Q, N, D]

            # Score
            qry_scores = scorer(qry_embs, proto)          # [Q]
            neg_scores = torch.stack([
                scorer(neg_embs[:, i, :], proto) for i in range(N)
            ], dim=-1)                                    # [Q, N]

            loss = episode_loss(qry_scores, neg_scores)
            total_loss += loss

        task_loss = total_loss / meta_batch

        # Contrastive prototype regularization
        if use_contrastive and len(batch_protos) > 1:
            protos_tensor = torch.stack(batch_protos)     # [B, D]
            c_loss = proto_net.contrastive_loss(protos_tensor)
            task_loss = task_loss + contrastive_weight * c_loss

        task_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()

        # -----------------------------------------------------------------------
        # Evaluation
        # -----------------------------------------------------------------------
        if step % eval_every == 0:
            val_metrics = evaluate(
                encoder, proto_net, scorer,
                val_kg, extractor, cfg, device, split="val",
            )
            mrr = val_metrics["mrr"]
            print(
                f"[step {step}] loss={task_loss.item():.4f} "
                f"val_mrr={mrr:.4f} hits@1={val_metrics['hits@1']:.4f} "
                f"hits@10={val_metrics['hits@10']:.4f}"
            )

            if use_wandb:
                import wandb
                wandb.log({"loss": task_loss.item(), "lr": lr, **{f"val/{k}": v for k, v in val_metrics.items()}}, step=step)

            if mrr > best_val_mrr:
                best_val_mrr = mrr
                no_improve = 0
                best_state = {
                    "encoder": deepcopy(encoder.state_dict()),
                    "proto_net": deepcopy(proto_net.state_dict()),
                    "scorer": deepcopy(scorer.state_dict()),
                    "step": step,
                    "val_mrr": mrr,
                }
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at step {step} (best val MRR={best_val_mrr:.4f})")
                    break

    # -----------------------------------------------------------------------
    # Final test evaluation
    # -----------------------------------------------------------------------
    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        proto_net.load_state_dict(best_state["proto_net"])
        scorer.load_state_dict(best_state["scorer"])

    test_metrics = evaluate(
        encoder, proto_net, scorer,
        test_kg, extractor, cfg, device, split="test",
    )
    print("\n=== Test Results ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    if use_wandb:
        import wandb
        wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
        wandb.finish()

    # Save checkpoint
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg.get('run_name', 'run')}_best.pt")
    torch.save(best_state or {
        "encoder": encoder.state_dict(),
        "proto_net": proto_net.state_dict(),
        "scorer": scorer.state_dict(),
    }, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path}")

    return test_metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nell_one_k5.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--K", type=int, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # YAML parses scientific notation (e.g. 1e-3) as strings in some versions
    for key in ("lr", "weight_decay", "contrastive_temp", "contrastive_weight", "dropout"):
        if key in cfg and isinstance(cfg[key], str):
            cfg[key] = float(cfg[key])

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.K is not None:
        cfg["K"] = args.K
    if args.no_wandb:
        cfg["use_wandb"] = False

    train(cfg)


if __name__ == "__main__":
    main()
