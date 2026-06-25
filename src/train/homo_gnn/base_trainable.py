import torch
import math
from pathlib import Path
from torch_geometric.loader import DataLoader, NeighborLoader

from .gnn import GNN
from .graphset import init_surv_nf_dataset
from .graphset_active_power import init_active_power_dataset
from .train import train_epoch_regression
from .eval import eval_model_regression


class BaseTrainable:
    """Base class containing shared functionality for neural network training."""
    
    def __init__(self, config):
        self.config = config
        self.seed = config.get("manual_seed", 0)
        self.cuda = config.get("cuda", False)
        self.task_type = "regression"  # Only regression tasks supported
        self.grid_type = config.get("grid_type")
        self.use_single_grid = config.get("dataset::single_grid", False)
        self.dataloader_neighbor_loader = config.get("dataloader::neighbor_loader", False)
        self.num_workers = config.get("num_workers", 1)
        self.pin_memory = self.cuda and torch.cuda.is_available()
        
        # Early stopping configuration
        self.early_stopping_patience = config.get("early_stopping_patience", 100)
        self.min_improvement = config.get("min_improvement", 0.001)
        self.performance_threshold = config.get("performance_threshold", 0.65)  # Stop if below baseline after grace period
        self.grace_period = config.get("grace_period", 100)
        
        # Early stopping state
        self.best_valid_r2 = float('-inf')
        self.epochs_without_improvement = 0

        # Node type tracking - enabled by default for surv, always disabled for active-power
        target = config.get("target", "surv")
        if target == "active-power":
            self.track_node_types = False
        else:
            # For surv and other targets, default to True but allow override
            self.track_node_types = config.get("track_node_types", True)

        # Initialize datasets, loaders, and model
        self._init_datasets()
        self._init_loaders()
        self._init_model()

    def _init_datasets(self):
        """Initialize training, validation, and test datasets."""
        if self.config["target"] == "active-power":
            self.train_set, self.valid_set, self.test_set = init_active_power_dataset(self.config)
            self.ood_dataset = None
        else:
            self.train_set, self.valid_set, self.test_set = init_surv_nf_dataset(self.config)
            try:
                self.ood_dataset = init_surv_nf_dataset(self.config, ieee_eval=True)
            except (ValueError, FileNotFoundError) as e:
                print(f"Warning: IEEE96 OOD dataset not available ({e}). Skipping OOD evaluation.")
                self.ood_dataset = None


    def _init_loaders(self):
        """Initialize data loaders for training, validation, and testing."""
        if self.dataloader_neighbor_loader:
            self._init_neighbor_loaders()
        else:
            self._init_standard_loaders()
        
    def _init_neighbor_loaders(self):
        """Initialize neighbor loaders for single-graph datasets."""
        data = self.train_set[0] if hasattr(self.train_set, "__getitem__") else self.train_set
        num_neighbors = self.config.get("dataloader::neighbor_loader::num_neighbors", 0)
        num_iterations = self.config.get("dataloader::neighbor_loader::iterations", 0)
        
        loader_args = dict(
            num_neighbors=[num_neighbors] * num_iterations,
            batch_size=self.config["train_set::batchsize"],
        )
        
        self.train_loader = NeighborLoader(
            data, input_nodes=getattr(data, "train_mask", None), **loader_args
        )
        self.valid_loader = NeighborLoader(
            data,
            num_neighbors=[num_neighbors] * num_iterations,
            input_nodes=getattr(data, "val_mask", None),
            batch_size=self.config["valid_set::batchsize"],
        )
        self.test_loader = NeighborLoader(
            data,
            num_neighbors=[num_neighbors] * num_iterations,
            input_nodes=getattr(data, "test_mask", None),
            batch_size=self.config["test_set::batchsize"],
        )

    def _init_standard_loaders(self):
        """Initialize standard data loaders."""
        self.train_loader = DataLoader(
            self.train_set,
            batch_size=self.config["train_set::batchsize"],
            shuffle=self.config["train_set::shuffle"],
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        self.valid_loader = DataLoader(
            self.valid_set,
            batch_size=self.config["valid_set::batchsize"],
            shuffle=self.config["valid_set::shuffle"],
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        self.test_loader = DataLoader(
            self.test_set,
            batch_size=self.config["test_set::batchsize"],
            shuffle=self.config["test_set::shuffle"],
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def _init_model(self):
        """Initialize the neural network model."""
        cfg_ray = {"len_trainloader": len(self.train_loader) if not self.use_single_grid else 1}
        self.NN = GNN(self.config, cfg_ray)
        self.gnn_task_type = self.config.get("gnn_task_type", None)

    def step_regression(self):
        """Single training step for regression task."""
        # Train
        train_epoch_regression(self.NN, self.train_loader, self.gnn_task_type)
        
        # Evaluate
        if self.track_node_types:
            from .eval import eval_model_regression_with_node_types
            # Train metrics
            train_metrics = eval_model_regression_with_node_types(
                self.NN, self.train_loader, self.gnn_task_type, verbose=False
            )
            # Valid metrics
            valid_metrics = eval_model_regression_with_node_types(
                self.NN, self.valid_loader, self.gnn_task_type, verbose=False
            )
            # Test metrics
            test_metrics = eval_model_regression_with_node_types(
                self.NN, self.test_loader, self.gnn_task_type, verbose=False
            )
            
            results = {
                "train_loss": train_metrics['loss'],
                "train_r2": train_metrics['overall_r2'],
                "train_mae": train_metrics['overall_mae'],
                "train_mse": train_metrics['overall_mse'],
                "valid_loss": valid_metrics['loss'],
                "valid_r2": valid_metrics['overall_r2'],
                "valid_mae": valid_metrics['overall_mae'],
                "valid_mse": valid_metrics['overall_mse'],
                "valid_weighted_r2": valid_metrics['weighted_r2'],
                "test_loss": test_metrics['loss'],
                "test_r2": test_metrics['overall_r2'],
                "test_mae": test_metrics['overall_mae'],
                "test_mse": test_metrics['overall_mse'],
                "test_weighted_r2": test_metrics['weighted_r2'],
                "test_inverter_r2": test_metrics['inverter_r2'],
                "test_load_r2": test_metrics['load_r2'],
                "test_slack_r2": test_metrics['slack_r2'],
                "test_loss_inverter": test_metrics['loss_inverter'],
                "test_loss_load": test_metrics['loss_load'],
                "test_loss_slack": test_metrics['loss_slack'],
                "test_loss_least_stable_load_node": test_metrics['loss_least_stable_load_node'],
                "test_loss_most_stable_inverter_node": test_metrics['loss_most_stable_inverter_node'],
            }
            return results
        else:
            loss_train, r2_train, mae_train, mse_train = eval_model_regression(
                self.NN, self.train_loader, self.gnn_task_type
            )
            loss_valid, r2_valid, mae_valid, mse_valid = eval_model_regression(
                self.NN, self.valid_loader, self.gnn_task_type
            )
            loss_test, r2_test, mae_test, mse_test = eval_model_regression(
                self.NN, self.test_loader, self.gnn_task_type
            )
            results = {
                "train_loss": loss_train,
                "train_r2": r2_train,
                "train_mae": mae_train,
                "train_mse": mse_train,
                "valid_loss": loss_valid,
                "valid_r2": r2_valid,
                "valid_mae": mae_valid,
                "valid_mse": mse_valid,
                "test_loss": loss_test,
                "test_r2": r2_test,
                "test_mae": mae_test,
                "test_mse": mse_test,
            }
            return results

    def check_nan_loss(self, results):
        """Check if any loss values are NaN."""
        train_loss = results.get("train_loss", float('inf'))
        valid_loss = results.get("valid_loss", float('inf'))
        test_loss = results.get("test_loss", float('inf'))
        
        return (math.isnan(train_loss) or math.isnan(valid_loss) or math.isnan(test_loss))
    
    def _update_early_stopping_state(self, current_valid_r2):
        """Update early stopping state based on validation R²."""
        if current_valid_r2 > self.best_valid_r2 + self.min_improvement:
            self.best_valid_r2 = current_valid_r2
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
    
    def should_early_stop(self, epoch):
        """Check if training should stop early."""
        # Stop if no improvement for patience epochs
        if self.epochs_without_improvement >= self.early_stopping_patience:
            print(f"Early stopping: No improvement for {self.early_stopping_patience} epochs")
            return True
        
        # Stop if performance is below threshold after grace period
        if epoch > self.grace_period and self.best_valid_r2 < self.performance_threshold:
            print(f"Early stopping: Performance below threshold {self.performance_threshold} after {self.grace_period} epochs")
            return True
        
        return False

    def save_checkpoint(self, checkpoint_dir):
        """Save model checkpoint."""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dicts
        torch.save(self.NN.model.state_dict(), checkpoint_dir / "model_state_dict")
        torch.save(self.NN.optimizer.state_dict(), checkpoint_dir / "opt_state_dict")
        if getattr(self.NN, "scheduler", None):
            torch.save(self.NN.scheduler.state_dict(), checkpoint_dir / "scheduler_state_dict")
        
        # Save configuration for explanation purposes
        import json
        config_path = checkpoint_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2, default=str)

    def load_checkpoint(self, checkpoint_dir):
        """Load model checkpoint."""
        checkpoint_dir = Path(checkpoint_dir)
        map_location = None if torch.cuda.is_available() else torch.device('cpu')
        self.NN.model.load_state_dict(torch.load(checkpoint_dir / "model_state_dict", map_location=map_location))
        self.NN.optimizer.load_state_dict(torch.load(checkpoint_dir / "opt_state_dict", map_location=map_location))
        if getattr(self.NN, "scheduler", None):
            self.NN.scheduler.load_state_dict(torch.load(checkpoint_dir / "scheduler_state_dict", map_location=map_location))

    def load_model_state_dict(self, checkpoint_dir):
        """Load only model state dict."""
        checkpoint_dir = Path(checkpoint_dir)
        map_location = None if torch.cuda.is_available() else torch.device('cpu')
        self.NN.model.load_state_dict(torch.load(checkpoint_dir / "model_state_dict", map_location=map_location))
