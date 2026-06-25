import math
from pathlib import Path

import torch
from ray.tune import Trainable, tune

from .base_trainable import BaseTrainable

class NN_tune_trainable(Trainable, BaseTrainable):
    def setup(self, config):
        # Initialize Ray Tune specific attributes
        self.results_folder = config.get("result::path", None)
        
        # Initialize base class (this will set up datasets, loaders, and model)
        BaseTrainable.__init__(self, config)

        if config.get("checkpoint::load_checkpoint", False):
            self.load_checkpoint(config["checkpoint::experiment_dir"])

    def step(self):
        if not self.use_single_grid:
            if self.task_type == "regression":
                results = self._step_regression()
            elif self.task_type == "regressionThresholding":
                results = self._step_regression_thresholding()
            else:
                raise ValueError(f"Unknown task_type: {self.task_type}")
        else:
            results = self._step_single_grid()

        # Save model at the last epoch
        if getattr(self, "iteration", 0) == self.config.get("epochs", -1):
            if self.results_folder is not None:
                # Save in models directory
                experiment_dir = Path(self.results_folder).parent / "models" / "ray_models" / f"final_model_{getattr(self, 'trial_id', 'unknown')}"
                self.save_checkpoint(experiment_dir)
                print(f"Final model saved at {experiment_dir}")
            else:
                print("No results folder specified. Model not saved.")

        return results

    def _step_regression(self):
        """Execute one training step for regression tasks using base class method."""
        return self.step_regression()

    def _step_regression_thresholding(self):
        # Placeholder for regressionThresholding logic
        raise NotImplementedError("regressionThresholding step not implemented.")

    def _step_single_grid(self):
        # Placeholder for single grid logic
        raise NotImplementedError("Single grid step not implemented.")

    def save_checkpoint(self, experiment_dir):
        """Save model checkpoint with Ray-specific file extensions."""
        experiment_dir = Path(experiment_dir)
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dicts
        torch.save(self.NN.model.state_dict(), experiment_dir / "model_state_dict.pth")
        torch.save(self.NN.optimizer.state_dict(), experiment_dir / "opt_state_dict.pth")
        if getattr(self.NN, "scheduler", None):
            torch.save(self.NN.scheduler.state_dict(), experiment_dir / "scheduler_state_dict.pth")
        
        # Save configuration for explanation purposes
        import json
        config_path = experiment_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2, default=str)
        
        print(f"Model, optimizer, and config saved to {experiment_dir}")
        return str(experiment_dir)

    def load_checkpoint(self, experiment_dir):
        """Load model checkpoint with Ray-specific file extensions."""
        experiment_dir = Path(experiment_dir)
        self.NN.model.load_state_dict(torch.load(experiment_dir / "model_state_dict.pth"))
        self.NN.optimizer.load_state_dict(torch.load(experiment_dir / "opt_state_dict.pth"))
        if getattr(self.NN, "scheduler", None):
            self.NN.scheduler.load_state_dict(torch.load(experiment_dir / "scheduler_state_dict.pth"))

class NaNStopper(tune.Stopper):
    def __init__(self):
        print("NaN stopper initialized")

    def __call__(self, trial_id, result):
        return math.isnan(result.get("valid_loss", float("nan")))

    def stop_all(self):
        return False
