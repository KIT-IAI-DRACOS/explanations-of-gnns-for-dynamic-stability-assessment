#!/usr/bin/env python3
"""
Shared utilities for GNN sensitivity analysis scripts.

Contains common code for:
- Dataset loading
- Model initialization
- Configuration management
- Helper functions
"""

import os
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, Union

import torch
import numpy as np
import h5py
import networkx as nx
from torch_geometric.data import Dataset as gDataset, Data as gData
import sys

project_root = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.train.homo_gnn.gnn import GNN

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Node feature indices
FEATURE_IDX_INVERTER = 0
FEATURE_IDX_LOAD = 1
FEATURE_IDX_SLACK = 2

# Thresholds
FEATURE_THRESHOLD = 0.5

# Model state file candidates
MODEL_STATE_CANDIDATES = ["model_state_dict", "model_state_dict.pth", "best_model.pth", "model.pth"]

# -----------------------------------------------------------------------------
# Model & Config Loading
# -----------------------------------------------------------------------------

def find_state_file(model_dir: Path) -> Path:
    """
    Locate the model state file in the given directory.

    Args:
        model_dir: Directory containing model checkpoint or direct path to checkpoint

    Returns:
        Path to the model state file

    Raises:
        FileNotFoundError: If no valid state file is found
    """
    if model_dir.is_file():
        return model_dir

    for candidate in MODEL_STATE_CANDIDATES:
        candidate_path = model_dir / candidate
        if candidate_path.exists():
            return candidate_path

    raise FileNotFoundError(f"No model state file found in {model_dir}")


def load_config(model_dir: Path) -> Dict:
    """
    Load configuration JSON from model directory.

    Args:
        model_dir: Directory containing config.json or parent of model file

    Returns:
        Configuration dictionary
    """
    search_dir = model_dir.parent if model_dir.is_file() else model_dir
    config_path = search_dir / "config.json"

    with open(config_path, "r") as f:
        return json.load(f)


def load_model(
    model_dir: Path,
    device: torch.device,
    dataset_path: Optional[str] = None,
    target: str = "surv"
) -> Tuple[GNN, Dict]:
    """
    Load trained GNN model and configuration.

    Args:
        model_dir: Directory containing model checkpoint and config
        device: PyTorch device to load model onto
        dataset_path: Optional override for dataset path in config
        target: Target variable name

    Returns:
        Tuple of (loaded GNN model, configuration dict)

    Raises:
        Exception: If model loading fails
    """
    cfg = load_config(model_dir)

    # Override config if needed
    if dataset_path:
        cfg["dataset::path"] = dataset_path
    cfg["target"] = target
    cfg["cuda"] = device.type == "cuda"

    # Initialize model
    gnn = GNN(cfg, config_ray=False)
    gnn.model.to(device)
    gnn.model.eval()

    # Load state dict
    state = torch.load(find_state_file(model_dir), map_location=device)

    # Handle different checkpoint formats
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Remove 'module.' prefix if present (from DataParallel)
    state = {k.replace("module.", ""): v for k, v in state.items()}

    gnn.model.load_state_dict(state)

    return gnn, cfg


# -----------------------------------------------------------------------------
# Graph Helper Functions
# -----------------------------------------------------------------------------

def check_connectivity(edge_index: torch.Tensor, num_nodes: int) -> bool:
    """
    Check if graph remains connected after edge modification.

    Args:
        edge_index: Edge index tensor [2, num_edges]
        num_nodes: Total number of nodes in graph

    Returns:
        True if graph is connected, False otherwise
    """
    edge_list = edge_index.t().tolist()
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_list)
    return nx.is_connected(G)


def get_node_type(feature_vector: np.ndarray) -> str:
    """
    Determine node type from feature vector.

    Args:
        feature_vector: Node features [Is Inverter, Is Load, Is Slack, ...]

    Returns:
        String description of node type
    """
    if feature_vector[FEATURE_IDX_SLACK] > FEATURE_THRESHOLD:
        return "Slack"
    if feature_vector[FEATURE_IDX_INVERTER] > FEATURE_THRESHOLD:
        return "Inverter"
    if feature_vector[FEATURE_IDX_LOAD] > FEATURE_THRESHOLD:
        return "Load"
    return "Bus/Gen"


def get_hops(G: nx.Graph, u_edge: int, v_edge: int, target_node: int) -> Union[int, float]:
    """
    Calculate minimum hop distance from an edge to a target node.

    Args:
        G: NetworkX graph
        u_edge: First endpoint of edge
        v_edge: Second endpoint of edge
        target_node: Target node index

    Returns:
        Minimum hops from edge endpoints to target, or inf if no path exists
    """
    try:
        d1 = nx.shortest_path_length(G, source=u_edge, target=target_node)
        d2 = nx.shortest_path_length(G, source=v_edge, target=target_node)
        return min(d1, d2)
    except nx.NetworkXNoPath:
        return float('inf')


def get_file_path(dataset_path: Union[str, Path], grid_type: str) -> str:
    """
    Construct path to HDF5 data file.

    Args:
        dataset_path: Base dataset directory
        grid_type: Type of grid (currently unused but kept for compatibility)

    Returns:
        Path to input_data.h5
    """
    return str(dataset_path) + "/input_data.h5"


# -----------------------------------------------------------------------------
# Dataset Class
# -----------------------------------------------------------------------------

class GraphDataset(gDataset):
    """
    PyTorch Geometric Dataset for loading graph data from HDF5 files.

    Attributes:
        dataset_path: Path to dataset directory
        target_name: Name of target variable in HDF5
        grid_type: Type of power grid
        dtype: Data type for features
        slice_index: Slice object defining data range
        data: Dictionary mapping indices to PyG Data objects
    """

    def __init__(
        self,
        dataset_path: Union[str, Path],
        target_name: str,
        grid_type: str,
        slice_index: Union[slice, str, list],
        dtype: str = "float32"
    ):
        """
        Initialize dataset.

        Args:
            dataset_path: Path to dataset directory containing input_data.h5
            target_name: Name of target variable
            grid_type: Grid type identifier
            slice_index: Slice, string repr of slice, or [start, stop] list
            dtype: NumPy dtype for loading features
        """
        super(GraphDataset, self).__init__()
        self.dataset_path = dataset_path
        self.target_name = target_name
        self.grid_type = grid_type
        self.dtype = dtype
        self.slice_index = self._ensure_slice(slice_index)
        self._validate()
        self.data = {}
        self._load_data()

    def _ensure_slice(self, s: Union[slice, str, list]) -> slice:
        """
        Convert various slice representations to slice object.

        Args:
            s: Slice in various formats

        Returns:
            Proper slice object
        """
        if isinstance(s, slice):
            return s

        if isinstance(s, str) and s.startswith("slice("):
            try:
                content = s[6:-1].split(',')
                start = int(content[0])
                stop = int(content[1]) if content[1].strip() != 'None' else None
                return slice(start, stop)
            except Exception:
                return slice(0, 1)

        if isinstance(s, list):
            return slice(int(s[0]), int(s[1]))

        return s

    def _validate(self):
        """Validate dataset path exists."""
        if not os.path.exists(self.dataset_path):
            raise ValueError(f"Dataset path not found: {self.dataset_path}")

    def _load_data(self):
        """Load graph data from HDF5 file."""
        h5_path = get_file_path(self.dataset_path, self.grid_type)
        with h5py.File(h5_path, "r") as f:
            self._read_data(f)

    def _read_data(self, h5_file: h5py.File):
        """
        Read data from opened HDF5 file.

        Args:
            h5_file: Opened HDF5 file handle
        """
        if not isinstance(self.slice_index, slice):
            return

        start = self.slice_index.start or 0
        stop = self.slice_index.stop or 0

        for index in range(start, stop + 1):
            if str(index) not in h5_file:
                continue

            g = h5_file[str(index)]

            # Note: edge_index is 1-indexed in HDF5, convert to 0-indexed
            self.data[index - start] = gData(
                x=torch.tensor(np.array(g["node_features"], dtype=self.dtype), dtype=torch.float32),
                edge_index=torch.tensor(np.array(g["edge_index"], dtype="int64") - 1, dtype=torch.long),
                edge_attr=torch.tensor(np.array(g["edge_features"], dtype=self.dtype), dtype=torch.float32),
                y=torch.tensor(np.array(g["targets"][self.target_name], dtype=self.dtype).T, dtype=torch.float32),
                mask=torch.tensor(np.array(g["mask"], dtype="int32") > 0.1, dtype=torch.bool)
            )

    def len(self) -> int:
        """Return dataset size."""
        return len(self.data)

    def get(self, idx: int) -> gData:
        """Get graph at index."""
        return self.data[idx]


def init_dataset(cfg: Dict) -> Tuple[None, None, GraphDataset]:
    """
    Initialize dataset from configuration.

    Args:
        cfg: Configuration dictionary

    Returns:
        Tuple of (None, None, test_dataset) for compatibility with training code
    """
    return None, None, GraphDataset(
        cfg["dataset::path"],
        cfg["target"],
        cfg["grid_type"],
        cfg["test_slice"]
    )
