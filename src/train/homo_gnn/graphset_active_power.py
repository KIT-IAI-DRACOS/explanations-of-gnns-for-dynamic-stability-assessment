import os
import numpy as np
import h5py
import torch
from torch_geometric.data import Dataset as gDataset, Data as gData


class GraphDatasetActivePower(gDataset):
    """
    A PyTorch Geometric Dataset for homogeneous grid data.
    Loads raw data directly from HDF5 without derived transformations.
    """
    def __init__(self, dataset_path, target_name, grid_type, slice_index, dtype="float32"):
        super(GraphDatasetActivePower, self).__init__()

        self.dataset_path = dataset_path
        self.target_name = target_name
        self.grid_type = grid_type
        self.slice_index = slice_index
        self.dtype = dtype  
        
        # Validate dataset compatibility

        self._validate_dataset_compatibility()

        
        # Define the full list of node feature names (order must match the data in H5)
        self.node_features_names = [
            "Reactive Power (Q)",
            "Voltage Magnitude (V)",
            "Voltage Angle (θ)",
            
        ]
        
        # Define the full list of edge feature names
        self.edge_features_names = [
            "Conductance (G)",
            "Susceptance (B)",
        ]

        self.data = {}

        self._load_data()

    
    def _validate_dataset_compatibility(self):
        """Validate that the dataset path exists and grid type is supported."""
        if not os.path.exists(self.dataset_path):
            raise ValueError(f"Dataset path does not exist: {self.dataset_path}")
        
        file_path = get_file_path(self.dataset_path, self.grid_type)
        if not os.path.exists(file_path):
            raise ValueError(f"Dataset file not found: {file_path}")
        
        if self.grid_type not in ["homo"]:
            raise ValueError(f"Unsupported grid type: {self.grid_type}. Only 'homo' is supported.")

    def _load_data(self):
        """Load data based on grid type."""
        if self.grid_type == "homo":

            file_path = get_file_path(self.dataset_path, self.grid_type)

            with h5py.File(file_path, "r") as f:
                self._read_homo_data(f)
        else:
            raise ValueError(f"Unsupported grid type: {self.grid_type}")

    def _read_homo_data(self, h5_file):
        """
        Reads homo grid data and stores it in the dataset.
        """
        index_start, index_stop = self.slice_index.start, self.slice_index.stop
        
        
        for index in range(index_start, index_stop + 1):
            # Check if index exists in file to avoid crashes
            if str(index) not in h5_file:
                continue

            grid_data = h5_file[str(index)]
            
            # Load basic graph structure
            edge_index = np.array(grid_data["edge_index"], dtype="int64") - 1
            
            # Load Features
            full_node_features_array = np.array(grid_data["node_features"], dtype=self.dtype)
            edge_features = np.array(grid_data["edge_features"], dtype=self.dtype)
            
            # Load Targets and Mask
            targets = np.array(grid_data["targets"][self.target_name], dtype=self.dtype)
            #mask = np.array(grid_data["mask"], dtype="int32")
            # mask is probably here for the slack node or something but not used in active power dataset for now
            
            # Tensor conversions
            t_edge_index = torch.tensor(edge_index, dtype=torch.long)
            t_node_features = torch.tensor(full_node_features_array, dtype=torch.float32)
            t_edge_features = torch.tensor(edge_features, dtype=torch.float32)
            t_targets = torch.tensor(targets.T, dtype=torch.float32) 
            #t_mask = torch.tensor(mask > 0.1, dtype=torch.bool)
            
            # Store data
            # Note: We keep x and full_x identical here as no filtering is applied
            sample = gData(
                x=t_node_features,
                edge_index=t_edge_index,
                edge_attr=t_edge_features,
                y=t_targets,
                #mask=t_mask,
                full_x=t_node_features, 
                full_edge_attr=t_edge_features,
            )
            self.data[index - index_start] = sample

    def save_to_h5(self, file_path):
        """Saves the current dataset to an HDF5 file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with h5py.File(file_path, 'w') as h5_file:
            for idx, data in self.data.items():
                group = h5_file.create_group(str(idx+1))
                group.create_dataset("node_features", data=data.x.numpy())
                group.create_dataset("edge_index", data=data.edge_index.numpy()+1)
                
                if data.edge_attr is not None:
                    group.create_dataset("edge_features", data=data.edge_attr.numpy())
                if data.y is not None:
                    group.create_dataset("targets", data=data.y.numpy())
                if data.mask is not None:
                    group.create_dataset("mask", data=data.mask.numpy())

    def len(self):
        return len(self.data)

    def get(self, idx):
        return self.data[idx]


def init_active_power_dataset(config, ieee_eval=False):
    """
    Initializes train/valid/test splits without derived logic.
    """
    dtype = config.get("dtype", "float32")
    target = config["target"]



    if ieee_eval:
        # exception for active-power task as no OOD dataset is defined
        raise ValueError("IEEE96 evaluation is not applicable for active-power task.")

    dataset_path = config["dataset::path"]

    train_set = GraphDatasetActivePower(dataset_path, target, config["grid_type"], config["train_slice"], dtype)
    valid_set = GraphDatasetActivePower(dataset_path, target, config["grid_type"], config["valid_slice"], dtype)
    test_set = GraphDatasetActivePower(dataset_path, target, config["grid_type"], config["test_slice"], dtype)

    # Apply dummy feature transformation if requested
    if config.get("with_dummy", False):
        print("Applying dummy feature transformation to all splits...")
        from .data_transforms import add_shuffled_dummy_feature

        for idx in range(len(train_set)):
            train_set.data[idx] = add_shuffled_dummy_feature(train_set.data[idx], feature_index=0)

        for idx in range(len(valid_set)):
            valid_set.data[idx] = add_shuffled_dummy_feature(valid_set.data[idx], feature_index=0)

        for idx in range(len(test_set)):
            test_set.data[idx] = add_shuffled_dummy_feature(test_set.data[idx], feature_index=0)

        print(f"Dummy feature added. New feature dimension: {train_set[0].x.shape[1]}")

    return train_set, valid_set, test_set


def get_file_path(dataset_path, grid_type):
    """
    Returns the standard input_data.h5 file path.
    """
    if grid_type != "homo":
        raise ValueError(f"Invalid grid type: {grid_type}. Only 'homo' is supported.")
    
    # Strictly looks for the standard file
    return str(dataset_path) + "/input_data.h5"