"""Human skeleton graph representation and normalized adjacency matrix computation for ST-GCN."""
from typing import List, Tuple
import numpy as np
import torch
from ..config import SKELETON_CONNECTIONS


class SkeletonGraph:
    """Represents the human skeleton topological graph structure for GCN operations.

    Supports standard COCO 17-keypoint layout and builds normalized adjacency matrices
    for spatial graph convolution using either uniform or spatial partitioning.
    """

    def __init__(self, num_nodes: int = 17, connections: List[Tuple[int, int]] = None, strategy: str = "spatial"):
        self.num_nodes = num_nodes
        self.connections = connections or SKELETON_CONNECTIONS
        self.strategy = strategy
        self.edges = self._build_edges()
        self.A = self._build_adjacency_matrix()

    def _build_edges(self) -> List[Tuple[int, int]]:
        """Return the graph edges in a stable form."""
        return list(self.connections)

    def _normalize_digraph(self, A: np.ndarray) -> np.ndarray:
        """Applies degree-based row normalization: D^{-1} * A."""
        Dl = np.sum(A, axis=0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node), dtype=np.float32)
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i] ** (-1)
        return np.dot(A, Dn)

    def _build_adjacency_matrix(self) -> np.ndarray:
        """Constructs a normalized adjacency matrix."""
        A_binary = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for i, j in self.edges:
            if 0 <= i < self.num_nodes and 0 <= j < self.num_nodes:
                A_binary[i, j] = 1.0

        A_self = np.eye(self.num_nodes, dtype=np.float32)

        if self.strategy == "uniform":
            A_all = A_binary + A_self
            A_norm = self._normalize_digraph(A_all)
            return np.expand_dims(A_norm, 0)

        if self.strategy == "spatial":
            root_nodes = [11, 12]
            dist_to_root = self._compute_node_depths(root_nodes)
            A_inward = np.zeros_like(A_binary)
            A_outward = np.zeros_like(A_binary)
            for i in range(self.num_nodes):
                for j in range(self.num_nodes):
                    if A_binary[i, j] > 0:
                        if dist_to_root[j] < dist_to_root[i]:
                            A_inward[i, j] = 1.0
                        elif dist_to_root[j] > dist_to_root[i]:
                            A_outward[i, j] = 1.0
                        else:
                            A_inward[i, j] = 1.0
            A_all = A_inward + A_outward + A_self
            A_norm = self._normalize_digraph(A_all)
            return np.expand_dims(A_norm, 0)

        raise ValueError(f"Unsupported graph strategy: {self.strategy}")

    def _compute_node_depths(self, root_nodes: List[int]) -> np.ndarray:
        """BFS to compute topological distance of every node from the root center."""
        depths = np.full(self.num_nodes, fill_value=999, dtype=int)
        queue = []
        for r in root_nodes:
            if 0 <= r < self.num_nodes:
                depths[r] = 0
                queue.append(r)

        while queue:
            curr = queue.pop(0)
            curr_depth = depths[curr]
            for i, j in self.connections:
                nbr = None
                if i == curr and depths[j] > curr_depth + 1:
                    nbr = j
                elif j == curr and depths[i] > curr_depth + 1:
                    nbr = i
                if nbr is not None:
                    depths[nbr] = curr_depth + 1
                    queue.append(nbr)
        return depths

    def get_torch_adjacency(self) -> torch.Tensor:
        """Returns adjacency matrix as a PyTorch FloatTensor."""
        return torch.from_numpy(self.A).float()

