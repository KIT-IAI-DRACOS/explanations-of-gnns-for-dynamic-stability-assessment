#!/usr/bin/env python3
"""
Training script for non-graph ML models (MLP + GBT + Linear Regression).
"""

import os
import numpy as np # Import numpy first

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import h5py
from datetime import datetime
from pathlib import Path

DATASET_CHOICES = ("synthetic", "active-power")


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_dataset_config(dataset: str, project_root: Path) -> dict:
    if dataset not in DATASET_CHOICES:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choices: {DATASET_CHOICES}")

    if dataset == "synthetic":
        return {
            "data_path": project_root / "data/synthetic",
            "target_name": "surv",
            "input_dim": 9,
        }

    return {
        "data_path": project_root / "data/ieee39_ac_phys_dataset",
        "target_name": "active-power",
        "input_dim": 3,
    }

# --- SIMPLE MLP CLASS DEFINITION ---
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, output_dim=1):
        super(SimpleMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, x):
        return self.network(x)

# --- DATASET LOADER ---
class DatasetLoader:
    def __init__(self, dataset_path, target_name, slice_index, dtype="float32"):
        self.dataset_path = dataset_path 
        self.target_name = target_name
        self.dtype = dtype
        self.slice_index = slice_index
        self.X = np.empty(shape=[0, 0]) 
        self.targets = np.empty(shape=[0])
        self.read_features_targets()

    def read_features_targets(self):
        file_to_read = os.path.join(self.dataset_path, "input_data.h5")
        
        if not os.path.exists(file_to_read):
            print(f"Error: File not found at {file_to_read}")
            return

        with h5py.File(file_to_read, 'r') as f:
            index_start = self.slice_index.start
            index_stop = self.slice_index.stop
            
            x_list = []
            y_list = []
            
            for index_grid in range(index_start, index_stop + 1):
                key = str(index_grid)
                if key not in f: continue
                
                node_features = np.array(f[key].get("node_features"), dtype=self.dtype)
                
                if self.target_name in f[key]["targets"]:
                    targets = np.array(f[key]["targets"].get(self.target_name), dtype=self.dtype)
                else:
                    continue

                mask = np.array(f[key].get("mask"), dtype='int32')
                mask = mask > 0.1
                
                x_list.append(node_features[mask])
                y_list.append(targets[mask])

            if x_list:
                self.X = np.concatenate(x_list, axis=0)
                self.targets = np.concatenate(y_list, axis=0)

# --- EVALUATION HELPERS ---

def compute_per_node_metrics(X_test, y_test, predictions):
    """Compute R² and MSE for all nodes, inverter-only, and load-only."""
    metrics = {}

    metrics['test_r2_all'] = r2_score(y_test, predictions)
    metrics['mse_all'] = mean_squared_error(y_test, predictions)

    inverter_mask = X_test[:, 0] == 1
    load_mask = X_test[:, 1] == 1

    if np.sum(inverter_mask) > 1:
        metrics['test_r2_inverter'] = r2_score(y_test[inverter_mask], predictions[inverter_mask])
        metrics['mse_inverter'] = mean_squared_error(y_test[inverter_mask], predictions[inverter_mask])
    else:
        metrics['test_r2_inverter'] = None
        metrics['mse_inverter'] = None

    if np.sum(load_mask) > 1:
        metrics['test_r2_load'] = r2_score(y_test[load_mask], predictions[load_mask])
        metrics['mse_load'] = mean_squared_error(y_test[load_mask], predictions[load_mask])
    else:
        metrics['test_r2_load'] = None
        metrics['mse_load'] = None

    return metrics


# --- TRAINING FUNCTIONS ---

def train_eval_sklearn(model, data_train, data_test, dataset_type, verbose=True):
    model.fit(data_train.X, data_train.targets)
    train_pred = model.predict(data_train.X)
    test_pred = model.predict(data_test.X)

    train_r2 = r2_score(data_train.targets, train_pred)
    node_metrics = compute_per_node_metrics(data_test.X, data_test.targets, test_pred)

    metrics = {'train_r2': train_r2, **node_metrics}
    if verbose:
        print(f"  Train R2: {train_r2:.4f}")
        print(f"  Test R2 (all):      {node_metrics['test_r2_all']:.4f}")
        if node_metrics['test_r2_inverter'] is not None:
            print(f"  Test R2 (inverter): {node_metrics['test_r2_inverter']:.4f}")
        if node_metrics['test_r2_load'] is not None:
            print(f"  Test R2 (load):     {node_metrics['test_r2_load']:.4f}")
    return metrics

def train_mlp_with_early_stopping(model, data_train, data_test, dataset_type, 
                                  num_epochs=100, lr=0.001, weight_decay=1e-4):
    print(f"Training MLP ({data_train.X.shape[1]} inputs) with {num_epochs} epochs...")
    
    train_dataset = TensorDataset(
        torch.from_numpy(data_train.X).float(),
        torch.from_numpy(data_train.targets).float().view(-1, 1)
    )
    test_dataset = TensorDataset(
        torch.from_numpy(data_test.X).float(),
        torch.from_numpy(data_test.targets).float().view(-1, 1)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr*10, total_steps=num_epochs, pct_start=0.1, anneal_strategy='cos'
    )
    criterion = nn.MSELoss()
    
    best_test_r2 = -float('inf')
    best_model_state = None
    patience = 50
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        model.eval()
        test_predictions = []
        test_targets = []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                outputs = model(batch_x)
                test_predictions.extend(outputs.detach().cpu().numpy().flatten())
                test_targets.extend(batch_y.detach().cpu().numpy().flatten())
        
        test_r2 = r2_score(test_targets, test_predictions)
        
        if test_r2 > best_test_r2 + 0.001:
            best_test_r2 = test_r2
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            break
    
    if best_model_state:
        model.load_state_dict(best_model_state)

    # Final evaluation with best model for per-node-type metrics
    model.eval()
    final_preds = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            outputs = model(batch_x)
            final_preds.extend(outputs.detach().cpu().numpy().flatten())
    final_preds = np.array(final_preds)

    node_metrics = compute_per_node_metrics(data_test.X, data_test.targets, final_preds)
    print(f"  Test R2 (all):      {node_metrics['test_r2_all']:.4f}")
    if node_metrics['test_r2_inverter'] is not None:
        print(f"  Test R2 (inverter): {node_metrics['test_r2_inverter']:.4f}")
    if node_metrics['test_r2_load'] is not None:
        print(f"  Test R2 (load):     {node_metrics['test_r2_load']:.4f}")

    return node_metrics

def _train_single_seed(dataset, data_train, data_test, input_dim, output_dir, models_dir, seed):
    """Run a single-seed training pass for all non-graph models."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    all_results = {}

    print("\nTRAINING LINEAR REGRESSION...")
    lr_model = LinearRegression()
    lr_results = train_eval_sklearn(lr_model, data_train, data_test, dataset)
    all_results["Linear_Regression"] = lr_results
    joblib.dump(lr_model, models_dir / f"{dataset}_lr_model.pkl")

    print("\nTRAINING GRADIENT BOOSTING...")
    gbt_model = HistGradientBoostingRegressor(random_state=seed)
    gbt_results = train_eval_sklearn(gbt_model, data_train, data_test, dataset)
    all_results["Gradient_Boosting"] = gbt_results
    joblib.dump(gbt_model, models_dir / f"{dataset}_gbt_model.pkl")

    print("\nTRAINING SIMPLE MLP...")
    mlp_model = SimpleMLP(input_dim=input_dim, output_dim=1)
    mlp_results = train_mlp_with_early_stopping(mlp_model, data_train, data_test, dataset)
    all_results["MLP"] = mlp_results
    torch.save(mlp_model.state_dict(), models_dir / f"{dataset}_mlp_model.pth")

    # Compute skill scores (SS = 1 - MSE_model / MSE_lr) for GBT and MLP
    print("\n" + "=" * 80)
    print("SKILL SCORES (relative to Linear Regression)")
    print("=" * 80)
    for model_name in ("Gradient_Boosting", "MLP"):
        results = all_results[model_name]
        skill_scores = {}
        for suffix in ("all", "inverter", "load"):
            mse_model = results.get(f"mse_{suffix}")
            mse_lr = lr_results.get(f"mse_{suffix}")
            if mse_model is not None and mse_lr is not None and mse_lr > 0:
                skill_scores[f"skill_{suffix}"] = 1.0 - mse_model / mse_lr
            else:
                skill_scores[f"skill_{suffix}"] = None
        results.update(skill_scores)
        ss_all = skill_scores['skill_all']
        ss_inv = skill_scores['skill_inverter']
        ss_load = skill_scores['skill_load']
        print(f"  {model_name}:")
        print(f"    Skill (all):      {ss_all:.4f}" if ss_all is not None else "    Skill (all):      N/A")
        print(f"    Skill (inverter): {ss_inv:.4f}" if ss_inv is not None else "    Skill (inverter): N/A")
        print(f"    Skill (load):     {ss_load:.4f}" if ss_load is not None else "    Skill (load):     N/A")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(output_dir / f"{dataset}_results_seed{seed}_{timestamp}.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nDone. Results saved in: {output_dir}")
    print(f"Models saved in: {models_dir}")

    return all_results


def train_non_graph_models(
    dataset: str = "synthetic",
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    models_dir: Path | None = None,
    train_slice: slice = slice(1, 750),
    test_slice: slice = slice(751, 1000),
    seed: int = 1,
    num_seeds: int = 5,
) -> dict:
    project_root = get_project_root()
    dataset_cfg = resolve_dataset_config(dataset, project_root)

    data_path = data_dir or dataset_cfg["data_path"]
    target_name = dataset_cfg["target_name"]
    input_dim = dataset_cfg["input_dim"]

    output_dir = results_dir or project_root / "results/non_graph_ml"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = models_dir or project_root / "models/non_graph_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {data_path}")
    data_train = DatasetLoader(str(data_path), target_name, train_slice)
    data_test = DatasetLoader(str(data_path), target_name, test_slice)

    if data_train.X.shape[0] == 0:
        raise RuntimeError("No data loaded. Check dataset paths and slices.")

    seeds = list(range(seed, seed + num_seeds))
    all_seed_results = []

    for s in seeds:
        print("\n" + "#" * 80)
        print(f"SEED {s} ({seeds.index(s) + 1}/{len(seeds)}) — DATASET: {dataset.upper()}")
        print("#" * 80)
        seed_result = _train_single_seed(
            dataset, data_train, data_test, input_dim, output_dir, models_dir, s
        )
        all_seed_results.append({"seed": s, **seed_result})

    if len(seeds) > 1:
        _save_non_graph_multi_seed_summary(all_seed_results, seeds, dataset, output_dir)

    return all_seed_results[-1] if len(seeds) == 1 else all_seed_results


def _save_non_graph_multi_seed_summary(all_seed_results, seeds, dataset, output_dir):
    """Aggregate and save mean ± std across seeds for non-graph models."""
    model_names = ["Linear_Regression", "Gradient_Boosting", "MLP"]
    metric_keys = [
        "train_r2", "test_r2_all", "test_r2_inverter", "test_r2_load",
        "mse_all", "mse_inverter", "mse_load",
        "skill_all", "skill_inverter", "skill_load",
    ]

    summary = {}
    for model_name in model_names:
        model_summary = {}
        for key in metric_keys:
            values = [
                r[model_name][key]
                for r in all_seed_results
                if model_name in r and r[model_name].get(key) is not None
            ]
            if values:
                model_summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        summary[model_name] = model_summary

    # Print summary
    print("\n" + "=" * 80)
    print(f"MULTI-SEED SUMMARY ({len(seeds)} seeds: {seeds})")
    print("=" * 80)
    for model_name, metrics in summary.items():
        print(f"\n  {model_name}:")
        for key, stats in metrics.items():
            print(f"    {key:20s}  {stats['mean']:.4f} ± {stats['std']:.4f}")

    output = {
        "seeds": seeds,
        "dataset": dataset,
        "per_seed_results": all_seed_results,
        "summary": summary,
    }

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_file = output_dir / f"{dataset}_multi_seed_summary_{timestamp}.json"
    with open(out_file, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nMulti-seed summary saved to: {out_file}")
