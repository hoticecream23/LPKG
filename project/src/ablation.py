"""
Ablation runner.

Sweeps over:
  - proto_agg: [attention, mean]
  - use_contrastive: [True, False]
  - K: [1, 5]

Prints a Markdown table of mean ± std MRR / Hits@1 / Hits@10 per condition.
"""

import sys
import os
import yaml
import itertools
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from train import train
from evaluate import evaluate_multi_seed


ABLATION_GRID = {
    "proto_agg":       ["attention", "mean"],
    "use_contrastive": [True, False],
    "K":               [1, 5],
}


def run_ablation(base_cfg: dict, num_seeds: int = 3):
    keys = list(ABLATION_GRID.keys())
    values = list(ABLATION_GRID.values())
    results = []

    for combo in itertools.product(*values):
        cfg = {**base_cfg, **dict(zip(keys, combo))}
        cfg["use_wandb"] = False
        cfg["run_name"] = (
            f"abl_proto{cfg['proto_agg']}_"
            f"contr{int(cfg['use_contrastive'])}_"
            f"K{cfg['K']}"
        )
        print(f"\n>>> Running: {cfg['run_name']}")
        multi = evaluate_multi_seed(train, cfg, num_seeds=num_seeds)
        results.append((dict(zip(keys, combo)), multi))

    # Print Markdown table
    header = "| " + " | ".join(keys + ["MRR", "H@1", "H@10"]) + " |"
    sep = "|" + "|".join(["---"] * (len(keys) + 3)) + "|"
    print("\n## Ablation Results\n")
    print(header)
    print(sep)
    for combo_dict, metrics in results:
        row = [str(combo_dict[k]) for k in keys]
        mrr_mean, mrr_std = metrics["mrr"]
        h1_mean, h1_std = metrics["hits@1"]
        h10_mean, h10_std = metrics["hits@10"]
        row += [
            f"{mrr_mean:.4f}±{mrr_std:.4f}",
            f"{h1_mean:.4f}±{h1_std:.4f}",
            f"{h10_mean:.4f}±{h10_std:.4f}",
        ]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nell_one_k5.yaml")
    parser.add_argument("--num_seeds", type=int, default=3)
    args = parser.parse_args()

    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)

    run_ablation(base_cfg, num_seeds=args.num_seeds)
