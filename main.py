#!/usr/bin/env python3
"""
Main CLI for the FRT/active-power project.

Usage:
    python main.py train non-graph [args...]
    python main.py explain non-graph [args...]
    python main.py train gnn [args...]
    python main.py explain gnn [args...]
    python main.py eval model [args...]
    python main.py eval explanation [args...]
    python main.py data analyze [args...]
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Optional, List

import typer

DATASET_CHOICES = ("synthetic", "active-power")
TARGET_CHOICES = ("surv", "active-power")

app = typer.Typer(help="Unified CLI for training, explaining, and evaluating models.")
train_app = typer.Typer(help="Train models.")
explain_app = typer.Typer(help="Explain models.")
eval_app = typer.Typer(help="Evaluate models and explanations.")
data_app = typer.Typer(help="Dataset analysis utilities.")
eval_explain_app = typer.Typer(help="Evaluate explanation quality.")
data_analyze_app = typer.Typer(help="Dataset analysis tasks.")

app.add_typer(train_app, name="train")
app.add_typer(explain_app, name="explain")
app.add_typer(eval_app, name="eval")
app.add_typer(data_app, name="data")
eval_app.add_typer(eval_explain_app, name="explanation")
data_app.add_typer(data_analyze_app, name="analyze")


def _validate_choice(value: str, choices: tuple[str, ...], label: str) -> str:
    if value not in choices:
        raise typer.BadParameter(f"Unsupported {label} '{value}'. Choices: {choices}")
    return value


@train_app.command("non-graph")
def train_non_graph(
    dataset: str = typer.Option("synthetic", help="Dataset to use."),
    data_dir: Optional[Path] = typer.Option(None, help="Override dataset directory."),
    results_dir: Optional[Path] = typer.Option(None, help="Output directory for metrics."),
    models_dir: Optional[Path] = typer.Option(None, help="Output directory for trained models."),
    train_start: int = typer.Option(1, help="Inclusive train slice start index."),
    train_stop: int = typer.Option(750, help="Inclusive train slice stop index."),
    test_start: int = typer.Option(751, help="Inclusive test slice start index."),
    test_stop: int = typer.Option(1000, help="Inclusive test slice stop index."),
    seed: int = typer.Option(1, help="Starting random seed."),
    num_seeds: int = typer.Option(5, help="Number of seeds to train."),
) -> None:
    dataset = _validate_choice(dataset, DATASET_CHOICES, "dataset")
    from src.train.non_graph.train_models import train_non_graph_models

    train_non_graph_models(
        dataset=dataset,
        data_dir=data_dir,
        results_dir=results_dir,
        models_dir=models_dir,
        train_slice=slice(train_start, train_stop),
        test_slice=slice(test_start, test_stop),
        seed=seed,
        num_seeds=num_seeds,
    )


@explain_app.command("non-graph")
def explain_non_graph(
    dataset: str = typer.Option("synthetic", help="Dataset to use."),
    model: str = typer.Option("all", help="Model to explain: gbt, lr, mlp, or all."),
    data_dir: Optional[Path] = typer.Option(None, help="Override dataset directory."),
    results_dir: Optional[Path] = typer.Option(None, help="Output directory for explanation artifacts."),
    models_dir: Optional[Path] = typer.Option(None, help="Directory containing trained models."),
    train_start: int = typer.Option(1, help="Inclusive train slice start index."),
    train_stop: int = typer.Option(750, help="Inclusive train slice stop index."),
    test_start: int = typer.Option(751, help="Inclusive test slice start index."),
    test_stop: int = typer.Option(1000, help="Inclusive test slice stop index."),
    background_samples: int = typer.Option(100, help="Background sample count for SHAP."),
) -> None:
    dataset = _validate_choice(dataset, DATASET_CHOICES, "dataset")
    from src.explain.non_graph.main import explain_non_graph_models

    explain_non_graph_models(
        dataset=dataset,
        model=model,
        data_dir=data_dir,
        results_dir=results_dir,
        models_dir=models_dir,
        train_slice=slice(train_start, train_stop),
        test_slice=slice(test_start, test_stop),
        background_samples=background_samples,
    )


@train_app.command("gnn")
def train_gnn(
    dataset: str = typer.Option("synthetic", help="Dataset to use."),
    target: str = typer.Option("surv", help="Target variable."),
    model_name: str = typer.Option("GCN", help="Model name: DBGNN, TAG, GAT, GCN."),
    epochs: int = typer.Option(100, help="Number of training epochs."),
    num_layers: Optional[int] = typer.Option(None, help="Override number of GNN layers."),
    use_ray: bool = typer.Option(False, help="Use Ray Tune for optimization."),
    use_gpu: bool = typer.Option(False, help="Use GPU acceleration."),
    save_models: bool = typer.Option(False, help="Save best and last models."),
    save_best: bool = typer.Option(False, help="Save only the best model."),
    save_last: bool = typer.Option(False, help="Save only the last model."),
    use_wandb: bool = typer.Option(False, help="Enable Weights & Biases logging."),
    wandb_project: str = typer.Option("gnn-training", help="Wandb project name."),
    wandb_entity: Optional[str] = typer.Option(None, help="Wandb entity/username."),
    wandb_run_name: Optional[str] = typer.Option(None, help="Custom wandb run name."),
    ieee96_eval: bool = typer.Option(False, help="Enable IEEE96 out-of-distribution evaluation."),
    with_dummy: bool = typer.Option(False, help="Add shuffled dummy feature (active-power only)."),
    no_track_node_types: bool = typer.Option(
        False, "--no-track-node-types", help="Disable node type tracking for surv."
    ),
    file_name: str = typer.Option("main", help="File name label for wandb run names."),
    seed: int = typer.Option(1, help="Starting random seed."),
    num_seeds: int = typer.Option(5, help="Number of seeds to train."),
) -> None:
    dataset = _validate_choice(dataset, DATASET_CHOICES, "dataset")
    target = _validate_choice(target, TARGET_CHOICES, "target")
    from src.train.homo_gnn.main import main as train_main

    args = SimpleNamespace(
        dataset=dataset,
        target=target,
        model_name=model_name,
        epochs=epochs,
        num_layers=num_layers,
        use_ray=use_ray,
        use_gpu=use_gpu,
        save_models=save_models,
        save_best=save_best,
        save_last=save_last,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        ieee96_eval=ieee96_eval,
        with_dummy=with_dummy,
        no_track_node_types=no_track_node_types,
        file_name=file_name,
        seed=seed,
        num_seeds=num_seeds,
    )
    train_main(args)


@explain_app.command("gnn")
def explain_gnn(
    checkpoint_path: Path = typer.Option(..., help="Path to model checkpoint directory."),
    config_path: Optional[Path] = typer.Option(None, help="Path to model configuration file."),
    sample_index: int = typer.Option(0, help="Sample index to explain."),
    sample_indices: Optional[str] = typer.Option(None, help="Comma-separated sample indices."),
    node_indices: Optional[str] = typer.Option(None, help="Comma-separated node indices."),
    algorithms: Optional[List[str]] = typer.Option(None, help="Explanation algorithms to use."),
    plot_types: Optional[List[str]] = typer.Option(None, help="Plot types to generate."),
    node_mask_type: str = typer.Option("attributes", help="Node mask type."),
    edge_mask_type: Optional[str] = typer.Option(None, help="Edge mask type."),
    node_selection_mode: str = typer.Option("manual", help="Node selection mode."),
    node_types: Optional[List[str]] = typer.Option(None, help="Node types to explain."),
    category: Optional[str] = typer.Option(None, help="Category to explain."),
    aggregation: str = typer.Option("Max", help="Aggregation method for by_category mode."),
    one_load_node: bool = typer.Option(False, help="Explain one representative load node."),
    one_inverter_node: bool = typer.Option(False, help="Explain one representative inverter node."),
    the_most_stable_inverter_node: bool = typer.Option(False, help="Explain most stable inverter node."),
    the_most_unstable_load_node: bool = typer.Option(False, help="Explain most unstable load node."),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for results."),
    gnn_explainer_epochs: int = typer.Option(100, help="GNNExplainer epochs."),
    gnn_explainer_lr: float = typer.Option(0.01, help="GNNExplainer learning rate."),
    shapley_n_samples: int = typer.Option(10, help="ShapleyValueSampling permutations."),
    shapley_perturbations_per_eval: int = typer.Option(1, help="Shapley perturbations per eval."),
    with_dummy: bool = typer.Option(False, help="Add shuffled dummy feature (active-power only)."),
    use_ood_sample: bool = typer.Option(False, help="Use the IEEE96 OOD sample instead of the test set."),
) -> None:
    from src.explain.homo_gnn.main import main as explain_main

    edge_mask_value = None if edge_mask_type in (None, "none", "None") else edge_mask_type

    args = SimpleNamespace(
        checkpoint_path=str(checkpoint_path),
        config_path=str(config_path) if config_path else None,
        sample_index=sample_index,
        sample_indices=sample_indices,
        node_indices=node_indices,
        algorithms=algorithms,
        plot_types=plot_types,
        node_mask_type=node_mask_type,
        edge_mask_type=edge_mask_value,
        node_selection_mode=node_selection_mode,
        node_types=node_types,
        category=category,
        aggregation=aggregation,
        one_load_node=one_load_node,
        one_inverter_node=one_inverter_node,
        the_most_stable_inverter_node=the_most_stable_inverter_node,
        the_most_unstable_load_node=the_most_unstable_load_node,
        output_dir=str(output_dir) if output_dir else None,
        gnn_explainer_epochs=gnn_explainer_epochs,
        gnn_explainer_lr=gnn_explainer_lr,
        shapley_n_samples=shapley_n_samples,
        shapley_perturbations_per_eval=shapley_perturbations_per_eval,
        with_dummy=with_dummy,
        use_ood_sample=use_ood_sample,
    )
    explain_main(args)


@eval_app.command("model")
def eval_model(
    checkpoint_path: Path = typer.Option(..., help="Path to model checkpoint directory."),
    config_path: Optional[Path] = typer.Option(None, help="Path to model configuration file."),
) -> None:
    from src.train.homo_gnn.eval_model import evaluate_model

    args = SimpleNamespace(
        checkpoint_path=str(checkpoint_path),
        config_path=str(config_path) if config_path else None,
    )
    evaluate_model(args)


@eval_explain_app.command("edge-removal")
def eval_explanation_edge_removal(
    model_dir: Path = typer.Option(..., help="Path to model checkpoint directory."),
    dataset_path: Optional[Path] = typer.Option(None, help="Path to dataset directory."),
    num_grids: int = typer.Option(20, help="Number of grids to analyze."),
    output: Optional[Path] = typer.Option(None, help="Output directory for results."),
    random_seed: int = typer.Option(42, help="Random seed for grid selection."),
    cpu: bool = typer.Option(False, help="Force CPU usage."),
) -> None:
    from src.cf_analysis.analyze_edge_removal_impact import run_edge_removal_analysis

    run_edge_removal_analysis(
        model_dir=model_dir,
        dataset_path=dataset_path,
        num_grids=num_grids,
        output=output,
        random_seed=random_seed,
        cpu=cpu,
    )


@eval_explain_app.command("locality")
def eval_explanation_locality(
    model_dir: Path = typer.Option(..., help="Path to model checkpoint directory."),
    dataset_path: Optional[Path] = typer.Option(None, help="Path to dataset directory."),
    num_grids: int = typer.Option(20, help="Number of grids to analyze."),
    output: Optional[Path] = typer.Option(None, help="Output directory for results."),
    random_seed: int = typer.Option(42, help="Random seed for grid selection."),
    cpu: bool = typer.Option(False, help="Force CPU usage."),
) -> None:
    from src.cf_analysis.analyze_locality import run_locality_analysis

    run_locality_analysis(
        model_dir=model_dir,
        dataset_path=dataset_path,
        num_grids=num_grids,
        output=output,
        random_seed=random_seed,
        cpu=cpu,
    )


@data_analyze_app.command("correlations")
def data_analyze_correlations(
    dataset_path: Optional[Path] = typer.Option(None, help="Path to input_data.h5"),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for plots."),
    num_samples: Optional[int] = typer.Option(None, help="Number of samples to load."),
    scatter: bool = typer.Option(False, help="Also create scatter plots."),
) -> None:
    from src.data_analysis.plot_feature_correlations import run_feature_correlation_plots

    run_feature_correlation_plots(
        dataset_path=dataset_path,
        output_dir=output_dir,
        num_samples=num_samples,
        scatter=scatter,
    )


@data_analyze_app.command("distribution")
def data_analyze_distribution(
    dataset_path: Optional[Path] = typer.Option(None, help="Path to FRT-Stability input_data.h5"),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for plots."),
    num_samples: Optional[int] = typer.Option(None, help="Number of samples to load."),
) -> None:
    from src.data_analysis.plot_frt_distribution import run_frt_distribution_plots

    run_frt_distribution_plots(
        dataset_path=dataset_path,
        output_dir=output_dir,
        num_samples=num_samples,
    )


@data_analyze_app.command("node-influence")
def data_analyze_node_influence(
    checkpoint_path: Path = typer.Option(..., help="Path to model checkpoint directory."),
    num_samples: int = typer.Option(10, help="Number of test samples."),
    max_hops: int = typer.Option(5, help="Maximum hops for analysis."),
    random_seed: int = typer.Option(42, help="Random seed for sampling."),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for plots."),
    algorithm: str = typer.Option(
        "IntegratedGradients",
        help="Explanation algorithm to use.",
    ),
    gnn_explainer_epochs: int = typer.Option(100, help="GNNExplainer epochs."),
    gnn_explainer_lr: float = typer.Option(0.01, help="GNNExplainer learning rate."),
    plot_all_nodes: bool = typer.Option(False, help="Plot all nodes by stability."),
    plot_neighborhood_composition: bool = typer.Option(False, help="Plot neighborhood composition vs stability."),
    plot_hop_vs_stability: bool = typer.Option(False, help="Plot hop influence vs stability."),
    plot_composition_grid: bool = typer.Option(False, help="Plot neighborhood composition grid."),
) -> None:
    from types import SimpleNamespace
    from src.data_analysis.analyse_node_features import run_influence_analysis

    args = SimpleNamespace(
        checkpoint_path=str(checkpoint_path),
        num_samples=num_samples,
        max_hops=max_hops,
        random_seed=random_seed,
        output_dir=str(output_dir) if output_dir else None,
        algorithm=algorithm,
        gnn_explainer_epochs=gnn_explainer_epochs,
        gnn_explainer_lr=gnn_explainer_lr,
        plot_all_nodes=plot_all_nodes,
        plot_neighborhood_composition=plot_neighborhood_composition,
        plot_hop_vs_stability=plot_hop_vs_stability,
        plot_composition_grid=plot_composition_grid,
    )
    run_influence_analysis(args)


if __name__ == "__main__":
    app()
