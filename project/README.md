# Few-Shot Link Prediction on Knowledge Graphs via Relational Subgraph Meta-Learning

Meta-learning system for knowledge graph link prediction that generalizes to rare and unseen relations given only K support examples (K=1 or K=5). Uses enclosing subgraph extraction, CompGCN encoding, and attention-based prototype construction.

## Setup

```bash
pip install -r requirements.txt
# PyTorch Geometric extras (match your CUDA version):
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

## Data

Download NELL-One and Wiki-One from the [GMatching repo](https://github.com/xwhan/One-shot-Relational-Learning) and place under `data/`:

```
data/
  NELL-One/
    train_tasks.json
    dev_tasks.json
    test_tasks.json
    entity2id.txt
    relation2id.txt
    path_graph
  Wiki-One/
    ...
```

## Training

```bash
# K=5, CompGCN + attention prototype + contrastive loss
python src/train.py --config configs/nell_one_k5.yaml

# K=1
python src/train.py --config configs/nell_one_k1.yaml

# Disable wandb
python src/train.py --config configs/nell_one_k5.yaml --no_wandb
```

Subgraphs are precomputed and cached to `data/NELL-One/subgraph_cache/` before training starts. This is the main bottleneck (~30–60 min first run, then instant).

## Ablation

```bash
python src/ablation.py --config configs/nell_one_k5.yaml --num_seeds 3
```

Sweeps over {attention, mean} prototype aggregation × {with, without} contrastive loss × {K=1, K=5}.

## Baselines

```bash
python baselines/transe.py --config configs/nell_one_k5.yaml
python baselines/gmatching.py --config configs/nell_one_k5.yaml
```

## Architecture

```
(h, t) pair
     │
     ▼
K-hop enclosing subgraph extraction (subgraph.py)
  + DRNL node labeling
     │
     ▼
CompGCN encoder (encoder.py)
  joint entity + relation embedding via composition (sub/mul/corr)
     │
     ▼
Pair representation: MLP([e_h ‖ e_t ‖ mean_pool(subgraph)])
     │
     ▼
Prototype construction (prototype.py)
  K support embeddings → attention-weighted / transformer prototype
     │
     ▼
Cosine similarity scoring (matching.py)
  episodic training with type-constrained hard negatives
     │
     ▼
+ Contrastive prototype regularization (NT-Xent over meta-batch)
```

## Key files

| File | Purpose |
|---|---|
| `src/subgraph.py` | K-hop enclosing subgraph extraction, DRNL labeling, disk caching |
| `src/encoder.py` | CompGCN and R-GCN implementations |
| `src/prototype.py` | Attention / transformer prototype aggregation, contrastive loss |
| `src/matching.py` | Scoring, episodic sampler, type-constrained negatives, data loading |
| `src/train.py` | Meta-training loop with cosine LR and early stopping |
| `src/evaluate.py` | Filtered MRR / Hits@N, multi-seed evaluation |
| `src/ablation.py` | Automated ablation sweep |
| `baselines/transe.py` | TransE static embedding baseline |
| `baselines/gmatching.py` | GMatching (Xiong et al., 2018) baseline |

## Contributions over GMatching

1. **Relational subgraph GNN** (CompGCN) instead of 1-hop neighbor LSTM.
2. **DRNL structural labeling** of subgraph nodes.
3. **Attention-weighted prototype** instead of naive mean pooling — attention weights derived from embedding informativeness.
4. **Contrastive prototype regularization** — NT-Xent loss pushes different-relation prototypes apart.

## Expected results (NELL-One)

| Model | K | MRR | H@1 | H@10 |
|---|---|---|---|---|
| TransE | — | ~0.16 | ~0.09 | ~0.26 |
| GMatching | 1 | ~0.22 | ~0.14 | ~0.35 |
| GMatching | 5 | ~0.28 | ~0.18 | ~0.44 |
| **Ours** | 1 | ~0.31 | ~0.22 | ~0.48 |
| **Ours** | 5 | ~0.38 | ~0.28 | ~0.57 |

*(Numbers approximate; reproduce with `--num_seeds 5`.)*
