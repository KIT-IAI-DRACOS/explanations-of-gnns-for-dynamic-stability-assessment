#!/usr/bin/env python3
"""
Non-graph ML model explanation (SHAP beeswarm plots).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import joblib

# NumPy 2.0 removed np.trapz and np.in1d, but numba (used by shap) still expects them.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
if not hasattr(np, "in1d"):
    np.in1d = np.isin

import matplotlib.pyplot as plt

from src.train.non_graph.train_models import (
    DatasetLoader,
    SimpleMLP,
    get_project_root,
    resolve_dataset_config,
    DATASET_CHOICES,
)

# Ensure plots work on headless servers (no display)
plt.switch_backend("Agg")


def get_feature_names(dataset: str) -> list[str]:
    if dataset == "active-power":
        return [
            "Reactive Power (Q)",
            "Voltage Magnitude (V)",
            "Voltage Angle (theta)",
        ]

    return [
        "Is Inverter Node",
        "Is Load Node",
        "Is Slack Node",
        "Active Power",
        "Reactive Power",
        "NF Parameter",
        "Aggregated Conductance",
        "Aggregated Susceptance",
        "Aggregated Shunt Susceptance",
    ]


def generate_shap_explanations(
    model,
    model_type: str,
    data_train: DatasetLoader,
    data_test: DatasetLoader,
    save_dir: Path,
    dataset_name: str,
    background_samples: int = 100,
) -> None:
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "SHAP is not installed. Install optional deps with "
            "`uv sync --extra explain-non-graph` (or use a Python <3.10 env)."
        ) from exc

    print(f"\nGenerating SHAP Beeswarm plot for {model_type}...")

    save_dir.mkdir(parents=True, exist_ok=True)
    feature_names = get_feature_names(dataset_name)

    X_background = shap.sample(data_train.X, background_samples)
    X_explain = data_test.X

    if model_type == "GBT":
        explainer = shap.Explainer(model.predict, X_background)
        shap_values_obj = explainer(X_explain)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values_obj,
            features=X_explain,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
        )

        plot_filename = save_dir / f"{dataset_name}_{model_type}_beeswarm.png"
        plt.savefig(plot_filename, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")
        np.save(save_dir / f"{dataset_name}_gbt_shap_values.npy", shap_values_obj.values)

    elif model_type == "LR":
        explainer = shap.Explainer(model.predict, X_background)
        shap_values_obj = explainer(X_explain)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values_obj,
            features=X_explain,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
        )

        plot_filename = save_dir / f"{dataset_name}_{model_type}_beeswarm.png"
        plt.savefig(plot_filename, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")
        np.save(save_dir / f"{dataset_name}_lr_shap_values.npy", shap_values_obj.values)

    elif model_type == "MLP":
        model.eval()
        model.cpu()

        bg_tensors = torch.from_numpy(X_background).float()
        explain_tensors = torch.from_numpy(X_explain).float()

        explainer = shap.DeepExplainer(model, bg_tensors)
        shap_values_array = explainer.shap_values(explain_tensors)

        if isinstance(shap_values_array, list):
            shap_values_array = shap_values_array[0]

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values_array,
            features=X_explain,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
        )

        plot_filename = save_dir / f"{dataset_name}_{model_type}_beeswarm.png"
        plt.savefig(plot_filename, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved plot to {plot_filename}")
        np.save(save_dir / f"{dataset_name}_mlp_shap_values.npy", shap_values_array)
    else:
        raise ValueError(f"Unsupported model type '{model_type}'.")


def explain_non_graph_models(
    dataset: str = "synthetic",
    model: str = "all",
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    models_dir: Path | None = None,
    train_slice: slice = slice(1, 750),
    test_slice: slice = slice(751, 1000),
    background_samples: int = 100,
) -> None:
    if dataset not in DATASET_CHOICES:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choices: {DATASET_CHOICES}")

    project_root = get_project_root()
    dataset_cfg = resolve_dataset_config(dataset, project_root)

    data_path = data_dir or dataset_cfg["data_path"]
    target_name = dataset_cfg["target_name"]
    input_dim = dataset_cfg["input_dim"]

    print("=" * 80)
    print(f"EXPLAINING NON-GRAPH MODELS ON DATASET: {dataset.upper()}")
    print("=" * 80)

    print(f"Loading data from: {data_path}")
    data_train = DatasetLoader(str(data_path), target_name, train_slice)
    data_test = DatasetLoader(str(data_path), target_name, test_slice)

    if data_train.X.shape[0] == 0:
        raise RuntimeError("No data loaded. Check dataset paths and slices.")

    results_dir = results_dir or project_root / "results/non_graph_explanations"
    models_dir = models_dir or project_root / "models/non_graph_models"

    model = model.lower()
    valid_models = {"gbt", "lr", "mlp", "all"}
    if model not in valid_models:
        raise ValueError(f"Unsupported model '{model}'. Choices: {sorted(valid_models)}")

    if model in {"gbt", "all"}:
        gbt_path = models_dir / f"{dataset}_gbt_model.pkl"
        if not gbt_path.exists():
            raise FileNotFoundError(f"Missing GBT model: {gbt_path}")
        gbt_model = joblib.load(gbt_path)
        generate_shap_explanations(
            gbt_model,
            "GBT",
            data_train,
            data_test,
            results_dir,
            dataset,
            background_samples=background_samples,
        )

    if model in {"lr", "all"}:
        lr_path = models_dir / f"{dataset}_lr_model.pkl"
        if not lr_path.exists():
            raise FileNotFoundError(f"Missing linear regression model: {lr_path}")
        lr_model = joblib.load(lr_path)
        generate_shap_explanations(
            lr_model,
            "LR",
            data_train,
            data_test,
            results_dir,
            dataset,
            background_samples=background_samples,
        )

    if model in {"mlp", "all"}:
        mlp_path = models_dir / f"{dataset}_mlp_model.pth"
        if not mlp_path.exists():
            raise FileNotFoundError(f"Missing MLP model: {mlp_path}")
        mlp_model = SimpleMLP(input_dim=input_dim, output_dim=1)
        mlp_model.load_state_dict(torch.load(mlp_path, map_location="cpu"))
        generate_shap_explanations(
            mlp_model,
            "MLP",
            data_train,
            data_test,
            results_dir,
            dataset,
            background_samples=background_samples,
        )
