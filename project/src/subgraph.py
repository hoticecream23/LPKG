"""
Enclosing subgraph extraction with DRNL node labeling and disk caching.

For a target pair (h, t), the enclosing subgraph is the induced subgraph on
the union of nodes reachable within K hops from h and K hops from t.
Double-Radius Node Labeling (DRNL) assigns each node a unique structural
role label based on (d_h, d_t) — its hop distances from h and t.
"""

import os
import hashlib
import pickle
from collections import deque
from typing import Optional

import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph


def _bfs_distances(adj: dict[int, list[int]], source: int, max_hop: int) -> dict[int, int]:
    """BFS from source up to max_hop hops; returns {node: distance}."""
    dist = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        if dist[node] >= max_hop:
            continue
        for nb in adj.get(node, []):
            if nb not in dist:
                dist[nb] = dist[node] + 1
                queue.append(nb)
    return dist


def drnl_label(d_h: int, d_t: int) -> int:
    """
    Map (d_h, d_t) to an integer label using the DRNL scheme from
    Zhang & Chen (2021).  Returns 0 for the source nodes (d=0) and
    incrementing integers for each (d_h, d_t) bucket.
    """
    if d_h == 0 and d_t == 0:
        return 1   # head and tail coincide (degenerate — still labeled)
    if d_h == 0:
        return 2
    if d_t == 0:
        return 3
    # Cantor-style pairing for positive integers
    return 1 + (d_h + d_t - 1) * (d_h + d_t) // 2 + d_h


class SubgraphExtractor:
    """
    Extracts K-hop enclosing subgraphs for (head, tail) entity pairs and
    optionally caches them to disk.

    Args:
        edge_index: [2, E] global edge index (undirected; caller should add
                    reverse edges before passing).
        edge_type:  [E] integer relation IDs corresponding to edge_index.
        num_nodes:  Total number of entities in the KG.
        hop:        Hop radius K (2 or 3).
        max_nodes:  Truncate subgraphs larger than this by degree.
        cache_dir:  If set, cache extracted subgraphs as pickle files.
    """

    def __init__(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        num_nodes: int,
        hop: int = 2,
        max_nodes: int = 200,
        cache_dir: Optional[str] = None,
    ):
        self.edge_index = edge_index
        self.edge_type = edge_type
        self.num_nodes = num_nodes
        self.hop = hop
        self.max_nodes = max_nodes
        self.cache_dir = cache_dir

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # Fixed feature dimension: max DRNL label for d_h, d_t in [0, hop+1]
        max_d = hop + 1
        self._max_label = 1 + drnl_label(max_d, max_d) + 1

        # Undirected edge index for k_hop_subgraph and BFS (add both directions)
        src_fwd, dst_fwd = edge_index[0], edge_index[1]
        undirected_src = torch.cat([src_fwd, dst_fwd])
        undirected_dst = torch.cat([dst_fwd, src_fwd])
        self._undirected_edge_index = torch.stack([undirected_src, undirected_dst])

        # Build undirected adjacency list for BFS (ignoring relation type)
        self._adj: dict[int, list[int]] = {}
        for u, v in zip(undirected_src.tolist(), undirected_dst.tolist()):
            self._adj.setdefault(u, []).append(v)

    def _cache_key(self, h: int, t: int) -> str:
        return hashlib.md5(f"{h}_{t}_{self.hop}".encode()).hexdigest()

    def _load_cache(self, key: str) -> Optional[Data]:
        if self.cache_dir is None:
            return None
        path = os.path.join(self.cache_dir, f"{key}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def _save_cache(self, key: str, data: Data) -> None:
        if self.cache_dir is None:
            return
        path = os.path.join(self.cache_dir, f"{key}.pkl")
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def extract(self, h: int, t: int) -> Data:
        """
        Returns a PyG Data object for the enclosing subgraph of (h, t).

        Node features (x): one-hot DRNL label  [num_subgraph_nodes, max_label]
        Edge attributes (edge_attr): relation type id  [num_subgraph_edges]
        y: 1-d tensor [h_local_idx, t_local_idx] for downstream aggregation
        """
        key = self._cache_key(h, t)
        cached = self._load_cache(key)
        if cached is not None:
            return cached

        data = self._extract_raw(h, t)
        self._save_cache(key, data)
        return data

    def _extract_raw(self, h: int, t: int) -> Data:
        # Get nodes reachable within K hops from h and t separately
        h_tensor = torch.tensor([h], dtype=torch.long)
        t_tensor = torch.tensor([t], dtype=torch.long)

        h_nodes, _, _, _ = k_hop_subgraph(
            h_tensor, self.hop, self._undirected_edge_index,
            relabel_nodes=False, num_nodes=self.num_nodes,
        )
        t_nodes, _, _, _ = k_hop_subgraph(
            t_tensor, self.hop, self._undirected_edge_index,
            relabel_nodes=False, num_nodes=self.num_nodes,
        )

        # Enclosing subgraph = intersection of the two K-hop neighborhoods
        h_set = set(h_nodes.tolist())
        t_set = set(t_nodes.tolist())
        node_set = h_set & t_set

        # Always include h and t themselves
        node_set.add(h)
        node_set.add(t)

        # Truncate by degree if too large (keep highest-degree nodes + h,t)
        if len(node_set) > self.max_nodes:
            degrees = {n: len(self._adj.get(n, [])) for n in node_set}
            degrees[h] = float("inf")
            degrees[t] = float("inf")
            node_set = set(
                sorted(node_set, key=lambda n: -degrees[n])[: self.max_nodes]
            )

        nodes = sorted(node_set)
        node_map = {n: i for i, n in enumerate(nodes)}

        # Filter edges to those within the subgraph
        src_all = self.edge_index[0]
        dst_all = self.edge_index[1]
        mask = torch.zeros(src_all.shape[0], dtype=torch.bool)
        for n in nodes:
            mask |= (src_all == n)
        mask2 = torch.zeros(src_all.shape[0], dtype=torch.bool)
        for n in nodes:
            mask2 |= (dst_all == n)
        mask = mask & mask2

        sub_src = src_all[mask].tolist()
        sub_dst = dst_all[mask].tolist()
        sub_rel = self.edge_type[mask].tolist()

        # Relabel to local indices
        local_src = [node_map[u] for u in sub_src]
        local_dst = [node_map[v] for v in sub_dst]

        # DRNL labeling
        dist_h = _bfs_distances(self._adj, h, self.hop)
        dist_t = _bfs_distances(self._adj, t, self.hop)

        labels = []
        for n in nodes:
            dh = dist_h.get(n, self.hop + 1)
            dt = dist_t.get(n, self.hop + 1)
            labels.append(drnl_label(dh, dt))

        x = torch.zeros(len(nodes), self._max_label, dtype=torch.float)
        for i, lbl in enumerate(labels):
            x[i, min(lbl, self._max_label - 1)] = 1.0

        edge_index_local = torch.tensor(
            [local_src, local_dst], dtype=torch.long
        )
        edge_attr = torch.tensor(sub_rel, dtype=torch.long)

        h_idx = node_map[h]
        t_idx = node_map[t]

        return Data(
            x=x,
            node_ids=torch.tensor(nodes, dtype=torch.long),
            edge_index=edge_index_local,
            edge_attr=edge_attr,
            pair=torch.tensor([h_idx, t_idx], dtype=torch.long),
            num_nodes=len(nodes),
        )

    def precompute_all(self, pairs: list[tuple[int, int]], verbose: bool = True) -> None:
        """Precompute and cache subgraphs for all (h, t) pairs."""
        from tqdm import tqdm
        iterator = tqdm(pairs, desc="Caching subgraphs") if verbose else pairs
        for h, t in iterator:
            self.extract(h, t)
