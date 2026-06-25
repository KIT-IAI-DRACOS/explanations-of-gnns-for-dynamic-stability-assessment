import torch
import math
from pathlib import Path

from .gnn import GNN
from .train import train_epoch_regression
from .eval import eval_model_regression
from .base_trainable import BaseTrainable

class NNTrainable(BaseTrainable):
    def __init__(self, config, use_wandb=False, wandb_run=None, save_models=False, save_best=False, save_last=False, weighted_loss=False, track_node_types=False):
        # Initialize base class first (this sets track_node_types based on target)
        super().__init__(config)

        # NNTrainable specific attributes
        self.best_r2 = float("-inf")
        self.best_test_r2 = 0.0
        self.best_test_loss = float("inf")
        self.best_epoch = 0

        # Wandb configuration
        self.use_wandb = use_wandb
        self.wandb_run = wandb_run

        # Model saving configuration
        self.save_models = save_models
        self.save_best = save_best
        self.save_last = save_last

        # Weighted loss configuration
        self.weighted_loss = weighted_loss

        # Override track_node_types only if not active-power
        # For active-power, it's always False regardless of command-line flag
        target = config.get("target", "surv")
        if target != "active-power":
            # For surv/other targets, allow command-line override
            self.track_node_types = track_node_types if track_node_types else self.track_node_types
        # else: keep the False value set by BaseTrainable for active-power

        # Determine what to save based on flags
        self.save_best_model = save_models or save_best
        self.save_last_model = save_models or save_last
        


    def train(self, num_epochs, checkpoint_dir):

        checkpoint_dir = Path(checkpoint_dir)
        results_history = []
        
        # Create model directories based on saving preferences
        best_model_dir = None
        last_model_dir = None
        
        if self.save_best_model:
            best_model_dir = checkpoint_dir / "best_model"
            best_model_dir.mkdir(parents=True, exist_ok=True)
        
        if self.save_last_model:
            last_model_dir = checkpoint_dir / "last_model"
            last_model_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(num_epochs):
            if self.use_single_grid:
                results = self.step_single_grid()
            elif self.task_type == "regression":
                results = self.step_regression()
            elif self.task_type == "regressionThresholding":
                results = self.step_regression_thresholding()
            else:
                raise ValueError(f"Unsupported task type: {self.task_type}")

            # Check for NaN in loss values using base class method
            if self.check_nan_loss(results):
                print(f"Epoch {epoch + 1}: NaN loss detected. Stopping training early.")
                print(f"Train loss: {results.get('train_loss')}, Valid loss: {results.get('valid_loss')}, Test loss: {results.get('test_loss')}")
                # Add NaN indicator to results
                results['nan_detected'] = True
                results_history.append(results)
                break
            
            # Update early stopping state with current validation R²
            current_valid_r2 = results.get('valid_r2', float('-inf'))
            self._update_early_stopping_state(current_valid_r2)
            
            # Check for early stopping based on validation performance
            if self.should_early_stop(epoch + 1):
                print(f"Epoch {epoch + 1}: Early stopping triggered.")
                results['early_stopped'] = True
                results_history.append(results)
                break

            # Print training and validation metrics (not test during training)
            train_r2 = results.get('train_r2', 0)
            valid_r2 = results.get('valid_r2', 0)
            train_loss = results.get('train_loss', 0)
            valid_loss = results.get('valid_loss', 0)
            
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"Train Loss: {train_loss:.6f} | Train R²: {train_r2:.6f} | "
                  f"Val Loss: {valid_loss:.6f} | Val R²: {valid_r2:.6f}")
            results_history.append(results)

            # Log to wandb
            if self.use_wandb and self.wandb_run is not None:
                try:
                    import wandb
                    # Add epoch to results
                    wandb_results = results.copy()
                    wandb_results['epoch'] = epoch + 1
                    wandb.log(wandb_results, step=epoch + 1)
                except Exception as e:
                    print(f"Warning: Failed to log to wandb at epoch {epoch + 1}: {e}")

            # Check for best model
            if self.weighted_loss:
                current_metric = results.get("valid_weighted_r2", float("-inf"))
            else:
                current_metric = results.get("valid_r2", float("-inf"))
            
            current_test_r2 = results.get("test_r2", float("-inf"))
            current_test_loss = results.get("test_loss", float("inf"))
            
            if current_metric > self.best_r2:
                self.best_r2 = current_metric
                self.best_test_r2 = current_test_r2
                self.best_test_loss = current_test_loss
                self.best_epoch = epoch + 1
                
                if self.save_best_model:
                    self.save_checkpoint(best_model_dir)
                
                # Log best model to wandb
                if self.use_wandb and self.wandb_run is not None:
                    try:
                        import wandb
                        wandb_best = {
                            "best_val_r2": self.best_r2,
                            "best_test_r2": self.best_test_r2,
                            "best_test_loss": self.best_test_loss,
                            "best_epoch": epoch + 1
                        }
                        wandb.log(wandb_best, step=epoch + 1)
                    except Exception as e:
                        print(f"Warning: Failed to log best model to wandb: {e}")

            # Save last model if requested
            if self.save_last_model:
                self.save_checkpoint(last_model_dir)

        # Print final summary with best test metrics
        print(f"\n=== TRAINING COMPLETE ===")
        print(f"Best Validation R²: {self.best_r2:.6f}")
        print(f"Corresponding Test Loss: {self.best_test_loss:.6f}")
        print(f"Corresponding Test R²: {self.best_test_r2:.6f}")
        print(f"Best epoch: {self.best_epoch}")
        print("="*50)

        return results_history

    def eval_metrics_model_regression(self):
        """Evaluate model with comprehensive metrics for research purposes."""
        def get_metrics(loader):
            return eval_model_regression(self.NN, loader, self.gnn_task_type)
        loss_train, r2_train, mae_train, mse_train = get_metrics(self.train_loader)
        loss_valid, r2_valid, mae_valid, mse_valid = get_metrics(self.valid_loader)
        loss_test, r2_test, mae_test, mse_test = get_metrics(self.test_loader)
        return {
            "train_loss": loss_train, "train_r2": r2_train, "train_mae": mae_train, "train_mse": mse_train,
            "valid_loss": loss_valid, "valid_r2": r2_valid, "valid_mae": mae_valid, "valid_mse": mse_valid,
            "test_loss": loss_test, "test_r2": r2_test, "test_mae": mae_test, "test_mse": mse_test,
        }

    def eval_metrics_model_regression_samples(self, data_set, separate_r2_scores=True):
        """Evaluate model with sample-specific metrics for research."""
        if self.track_node_types and separate_r2_scores:
            from .eval import eval_model_regression_with_node_types
            return eval_model_regression_with_node_types(self.NN, data_set, self.gnn_task_type, verbose=self.track_node_types)
        else:
            return eval_model_regression(self.NN, data_set, self.gnn_task_type)

    def eval_intermediate_result(self, idx=0):
        """Evaluate intermediate results for analysis."""
        # This function is not available in the current eval.py
        # Using basic regression evaluation instead
        return eval_model_regression(self.NN, self.test_loader, self.gnn_task_type)

    def train_intermediate(self, num_epochs):
        """Train for intermediate analysis."""
        # This function uses non-existent parameters
        # Using basic training instead
        results = []
        for _ in range(num_epochs):
            train_epoch_regression(self.NN, self.train_loader, self.gnn_task_type)
            results.append(eval_model_regression(self.NN, self.test_loader, self.gnn_task_type))
        return results

    def eval_for_sample(self, sample):
        """Evaluate a specific sample."""
        # This function is not available in the current eval.py
        # Using basic regression evaluation instead
        return eval_model_regression(self.NN, [sample], self.gnn_task_type)

    # Placeholder methods for unimplemented steps

    def step_regression_thresholding(self):
        raise NotImplementedError("Regression thresholding step not implemented.")

    def step_single_grid(self):
        raise NotImplementedError("Single grid step not implemented.")
