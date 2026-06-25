#!/usr/bin/env python3
"""
Unified Model Saving Utility

This module provides a clean, unified approach to saving GNN models, replacing
the messy wandb/ray scattered approach.
"""

import json
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union
import pickle


class ModelSaver:
    """
    Unified model saving utility for GNN models.
    
    Provides consistent model saving across GNNs with proper organization and
    metadata tracking.
    """
    
    def __init__(self, 
                 base_dir: Union[str, Path] = "models",
                 experiment_name: Optional[str] = None,
                 model_type: str = "gnn"):
        """
        Initialize the model saver.
        
        Args:
            base_dir: Base directory for saving models
            experiment_name: Name for this experiment (auto-generated if None)
            model_type: Type of model (e.g., 'homo_gnn')
        """
        self.base_dir = Path(base_dir)
        self.model_type = model_type
        
        # Create experiment directory
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"{model_type}_{timestamp}"
        
        self.experiment_dir = self.base_dir / "experiments" / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.best_model_dir = self.experiment_dir / "best_model"
        self.last_model_dir = self.experiment_dir / "last_model"
        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        
        # Initialize tracking
        self.best_metrics = {}
        self.best_epoch = 0
        self.current_epoch = 0
        
        print(f"ModelSaver initialized: {self.experiment_dir}")
    
    def save_best_model(self, 
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[Any] = None,
                       config: Optional[Dict[str, Any]] = None,
                       metrics: Optional[Dict[str, float]] = None,
                       epoch: Optional[int] = None) -> Path:
        """
        Save the best model based on validation metrics.
        
        Args:
            model: The model to save
            optimizer: Optimizer state (optional)
            scheduler: Scheduler state (optional)
            config: Training configuration
            metrics: Current metrics dictionary
            epoch: Current epoch number
            
        Returns:
            Path to the saved model directory
        """
        self.best_model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(model.state_dict(), self.best_model_dir / "model_state_dict.pth")
        
        # Save optimizer if provided
        if optimizer is not None:
            torch.save(optimizer.state_dict(), self.best_model_dir / "optimizer_state_dict.pth")
        
        # Save scheduler if provided
        if scheduler is not None:
            torch.save(scheduler.state_dict(), self.best_model_dir / "scheduler_state_dict.pth")
        
        # Save configuration
        if config is not None:
            config_path = self.best_model_dir / "config.json"
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2, default=str)
        
        # Save metrics and metadata
        metadata = {
            'model_type': self.model_type,
            'epoch': epoch or self.current_epoch,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {},
            'best_metrics': self.best_metrics.copy()
        }
        
        metadata_path = self.best_model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print(f"Best model saved to: {self.best_model_dir}")
        return self.best_model_dir
    
    def save_last_model(self,
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[Any] = None,
                       config: Optional[Dict[str, Any]] = None,
                       metrics: Optional[Dict[str, float]] = None,
                       epoch: Optional[int] = None) -> Path:
        """
        Save the last model (overwrites previous last model).
        
        Args:
            model: The model to save
            optimizer: Optimizer state (optional)
            scheduler: Scheduler state (optional)
            config: Training configuration
            metrics: Current metrics dictionary
            epoch: Current epoch number
            
        Returns:
            Path to the saved model directory
        """
        self.last_model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(model.state_dict(), self.last_model_dir / "model_state_dict.pth")
        
        # Save optimizer if provided
        if optimizer is not None:
            torch.save(optimizer.state_dict(), self.last_model_dir / "optimizer_state_dict.pth")
        
        # Save scheduler if provided
        if scheduler is not None:
            torch.save(scheduler.state_dict(), self.last_model_dir / "scheduler_state_dict.pth")
        
        # Save configuration
        if config is not None:
            config_path = self.last_model_dir / "config.json"
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2, default=str)
        
        # Save metrics and metadata
        metadata = {
            'model_type': self.model_type,
            'epoch': epoch or self.current_epoch,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {}
        }
        
        metadata_path = self.last_model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print(f"Last model saved to: {self.last_model_dir}")
        return self.last_model_dir
    
    def save_checkpoint(self,
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[Any] = None,
                       config: Optional[Dict[str, Any]] = None,
                       metrics: Optional[Dict[str, float]] = None,
                       epoch: Optional[int] = None) -> Path:
        """
        Save a checkpoint for a specific epoch.
        
        Args:
            model: The model to save
            optimizer: Optimizer state (optional)
            scheduler: Scheduler state (optional)
            config: Training configuration
            metrics: Current metrics dictionary
            epoch: Current epoch number
            
        Returns:
            Path to the saved checkpoint directory
        """
        epoch = epoch or self.current_epoch
        checkpoint_dir = self.checkpoints_dir / f"epoch_{epoch:04d}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(model.state_dict(), checkpoint_dir / "model_state_dict.pth")
        
        # Save optimizer if provided
        if optimizer is not None:
            torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer_state_dict.pth")
        
        # Save scheduler if provided
        if scheduler is not None:
            torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler_state_dict.pth")
        
        # Save configuration
        if config is not None:
            config_path = checkpoint_dir / "config.json"
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2, default=str)
        
        # Save metrics and metadata
        metadata = {
            'model_type': self.model_type,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {}
        }
        
        metadata_path = checkpoint_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print(f"Checkpoint saved to: {checkpoint_dir}")
        return checkpoint_dir
    
    def update_best_metrics(self, metrics: Dict[str, float], epoch: int) -> bool:
        """
        Update best metrics and return True if this is a new best.
        
        Args:
            metrics: Current metrics dictionary
            epoch: Current epoch number
            
        Returns:
            True if this is a new best model
        """
        self.current_epoch = epoch
        
        # Determine if this is a new best based on validation weighted R²
        current_val_weighted_r2 = metrics.get('val_weighted_r2', metrics.get('valid_weighted_r2', float('-inf')))
        best_val_weighted_r2 = self.best_metrics.get('val_weighted_r2', self.best_metrics.get('valid_weighted_r2', float('-inf')))
        
        # Check for improvement (with minimum threshold)
        min_improvement = 0.001  # 0.1% improvement threshold
        is_new_best = current_val_weighted_r2 > best_val_weighted_r2 + min_improvement
        
        if is_new_best:
            self.best_metrics = metrics.copy()
            self.best_epoch = epoch
            print(f"New best model at epoch {epoch}: val_weighted_r2 = {current_val_weighted_r2:.6f}")
        
        return is_new_best
    
    def load_best_model(self, model: torch.nn.Module, device: str = 'cpu') -> Dict[str, Any]:
        """
        Load the best model state dict.
        
        Args:
            model: Model to load state dict into
            device: Device to load on
            
        Returns:
            Metadata dictionary
        """
        model_path = self.best_model_dir / "model_state_dict.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"Best model not found at {model_path}")
        
        # Load model state dict
        map_location = device if device != 'cuda' or torch.cuda.is_available() else 'cpu'
        model.load_state_dict(torch.load(model_path, map_location=map_location))
        
        # Load metadata
        metadata_path = self.best_model_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        print(f"Best model loaded from: {model_path}")
        return metadata
    
    def load_checkpoint(self, 
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[Any] = None,
                       epoch: Optional[int] = None,
                       device: str = 'cpu') -> Dict[str, Any]:
        """
        Load a checkpoint.
        
        Args:
            model: Model to load state dict into
            optimizer: Optimizer to load state dict into (optional)
            scheduler: Scheduler to load state dict into (optional)
            epoch: Specific epoch to load (loads best if None)
            device: Device to load on
            
        Returns:
            Metadata dictionary
        """
        if epoch is None:
            # Load best model
            return self.load_best_model(model, device)
        
        checkpoint_dir = self.checkpoints_dir / f"epoch_{epoch:04d}"
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_dir}")
        
        # Load model state dict
        map_location = device if device != 'cuda' or torch.cuda.is_available() else 'cpu'
        model.load_state_dict(torch.load(checkpoint_dir / "model_state_dict.pth", map_location=map_location))
        
        # Load optimizer if provided
        if optimizer is not None:
            opt_path = checkpoint_dir / "optimizer_state_dict.pth"
            if opt_path.exists():
                optimizer.load_state_dict(torch.load(opt_path, map_location=map_location))
        
        # Load scheduler if provided
        if scheduler is not None:
            sched_path = checkpoint_dir / "scheduler_state_dict.pth"
            if sched_path.exists():
                scheduler.load_state_dict(torch.load(sched_path, map_location=map_location))
        
        # Load metadata
        metadata_path = checkpoint_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        print(f"Checkpoint loaded from: {checkpoint_dir}")
        return metadata
    
    def save_baseline_model(self, baseline_model: Any, model_name: str = "baseline") -> Path:
        """
        Save a baseline model (e.g., linear regression).
        
        Args:
            baseline_model: The baseline model to save
            model_name: Name for the baseline model
            
        Returns:
            Path to the saved baseline model
        """
        baseline_dir = self.experiment_dir / f"{model_name}_model"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        
        # Save baseline model
        baseline_path = baseline_dir / f"{model_name}.pkl"
        with open(baseline_path, 'wb') as f:
            pickle.dump(baseline_model, f)
        
        # Save metadata
        metadata = {
            'model_type': model_name,
            'timestamp': datetime.now().isoformat(),
            'experiment_dir': str(self.experiment_dir)
        }
        
        metadata_path = baseline_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print(f"Baseline model saved to: {baseline_path}")
        return baseline_path
    
    def get_experiment_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the experiment.
        
        Returns:
            Dictionary with experiment summary
        """
        summary = {
            'experiment_dir': str(self.experiment_dir),
            'model_type': self.model_type,
            'best_epoch': self.best_epoch,
            'current_epoch': self.current_epoch,
            'best_metrics': self.best_metrics.copy(),
            'has_best_model': (self.best_model_dir / "model_state_dict.pth").exists(),
            'has_last_model': (self.last_model_dir / "model_state_dict.pth").exists(),
            'checkpoint_count': len(list(self.checkpoints_dir.glob("epoch_*"))) if self.checkpoints_dir.exists() else 0
        }
        
        return summary


def create_model_saver(model_type: str, 
                      base_dir: Union[str, Path] = "models",
                      experiment_name: Optional[str] = None) -> ModelSaver:
    """
    Factory function to create a ModelSaver instance.
    
    Args:
        model_type: Type of model (e.g., 'homo_gnn')
        base_dir: Base directory for saving models
        experiment_name: Name for this experiment (auto-generated if None)
        
    Returns:
        ModelSaver instance
    """
    return ModelSaver(
        base_dir=base_dir,
        experiment_name=experiment_name,
        model_type=model_type
    )
