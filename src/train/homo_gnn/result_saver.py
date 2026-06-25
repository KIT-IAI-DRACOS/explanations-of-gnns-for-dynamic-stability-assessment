import json
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import time

def save_training_results_locally(
    config: Dict[str, Any],
    full_results: List[Dict[str, Any]],
    skill_score_results: Optional[Dict[str, Any]],
    training_metadata: Dict[str, Any],
    experiment_dir: Path,
    training_start_time: datetime,
    training_end_time: datetime
) -> None:
    """
    Save comprehensive training results to local files including training duration
    and detailed per-epoch progress.
    
    Args:
        config: Training configuration
        full_results: List of results from each epoch
        skill_score_results: Skill score analysis results
        training_metadata: Comprehensive training metadata
        experiment_dir: Directory to save results
        training_start_time: When training started
        training_end_time: When training ended
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Calculate training duration
    training_duration = training_end_time - training_start_time
    training_duration_seconds = training_duration.total_seconds()
    training_duration_human = format_duration(training_duration_seconds)
    
    # Extract baseline training duration if available
    baseline_training_duration = None
    if skill_score_results and 'baseline_training_duration' in skill_score_results:
        baseline_training_duration = skill_score_results['baseline_training_duration']
    
    print(f"\n{'='*60}")
    print("SAVING TRAINING RESULTS LOCALLY")
    print(f"{'='*60}")
    print(f"Training Duration: {training_duration_human}")
    if baseline_training_duration:
        baseline_duration_human = format_duration(baseline_training_duration)
        duration_ratio = training_duration_seconds / baseline_training_duration
        print(f"Baseline Duration: {baseline_duration_human}")
        print(f"Duration Ratio (DBGNN/Baseline): {duration_ratio:.1f}x")
    print(f"Total Epochs: {len(full_results)}")
    print(f"Experiment Directory: {experiment_dir}")
    
    # 1. Save comprehensive results as JSON with timing information
    results_data = {
        "experiment_metadata": training_metadata,
        "training_timing": {
            "start_time": training_start_time.isoformat(),
            "end_time": training_end_time.isoformat(),
            "duration_seconds": training_duration_seconds,
            "duration_human": training_duration_human,
            "epochs": len(full_results),
            "avg_seconds_per_epoch": training_duration_seconds / len(full_results) if full_results else 0,
            "baseline_duration_seconds": baseline_training_duration,
            "baseline_duration_human": format_duration(baseline_training_duration) if baseline_training_duration else None,
            "duration_vs_baseline_ratio": training_duration_seconds / baseline_training_duration if baseline_training_duration else None,
            "duration_vs_baseline_difference": training_duration_seconds - baseline_training_duration if baseline_training_duration else None
        },
        "config": config,
        "epoch_results": full_results,
        "skill_score_analysis": skill_score_results,
        "timestamp": timestamp
    }
    
    # Convert numpy types for JSON serialization
    results_data = convert_numpy_types(results_data)
    
    results_file = experiment_dir / f"training_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    print(f"✓ Comprehensive results saved to: {results_file}")
    
    # 2. Save detailed per-epoch training progress as CSV
    if full_results:
        epoch_df = create_detailed_epoch_csv(full_results, training_start_time, training_duration_seconds)
        epoch_file = experiment_dir / f"epoch_progress_{timestamp}.csv"
        epoch_df.to_csv(epoch_file, index=False)
        print(f"✓ Per-epoch progress saved to: {epoch_file}")
    
    # 3. Save training summary as CSV
    if full_results:
        summary_df = create_training_summary(
            full_results, 
            skill_score_results, 
            training_metadata, 
            training_duration_human,
            training_duration_seconds,
            baseline_training_duration
        )
        summary_file = experiment_dir / f"training_summary_{timestamp}.csv"
        summary_df.to_csv(summary_file, index=False)
        print(f"✓ Training summary saved to: {summary_file}")
    
    # 4. Save skill scores comparison if available
    if skill_score_results:
        skill_scores_df = create_skill_scores_summary(skill_score_results)
        skill_file = experiment_dir / f"skill_scores_comparison_{timestamp}.csv"
        skill_scores_df.to_csv(skill_file, index=False)
        print(f"✓ Skill scores comparison saved to: {skill_file}")
    
    # 5. Save final performance metrics with timing
    final_metrics = create_final_metrics_summary(full_results, skill_score_results, training_metadata, training_duration_human)
    metrics_file = experiment_dir / f"final_metrics_{timestamp}.json"
    with open(metrics_file, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    print(f"✓ Final metrics saved to: {metrics_file}")
    
    # 6. Save training duration comparison if baseline available
    if baseline_training_duration:
        duration_comparison_df = create_duration_comparison(training_duration_seconds, baseline_training_duration, final_metrics)
        duration_file = experiment_dir / f"training_duration_comparison_{timestamp}.csv"
        duration_comparison_df.to_csv(duration_file, index=False)
        print(f"✓ Training duration comparison saved to: {duration_file}")
    
    # 7. Create a quick results overview file
    overview_file = experiment_dir / f"results_overview_{timestamp}.txt"
    create_results_overview(overview_file, final_metrics, skill_score_results, training_duration_human)
    print(f"✓ Results overview saved to: {overview_file}")
    
    print(f"{'='*60}")
    print("ALL TRAINING RESULTS SAVED SUCCESSFULLY!")
    print(f"{'='*60}\n")

def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} minutes"
    else:
        hours = seconds / 3600
        minutes = (seconds % 3600) / 60
        return f"{hours:.1f} hours, {minutes:.0f} minutes"

def create_detailed_epoch_csv(full_results: List[Dict[str, Any]], 
                             training_start_time: datetime,
                             total_training_seconds: float) -> pd.DataFrame:
    """
    Create a detailed CSV with all per-epoch metrics including timing information.
    """
    detailed_data = []
    
    for epoch, result in enumerate(full_results):
        # Calculate elapsed time for this epoch (approximate)
        elapsed_seconds = (epoch + 1) * (total_training_seconds / len(full_results))
        elapsed_time = training_start_time + timedelta(seconds=elapsed_seconds)
        
        row = {
            # Basic info
            'epoch': epoch + 1,
            'elapsed_time': elapsed_time.strftime('%H:%M:%S'),
            'elapsed_seconds': elapsed_seconds,
            
            # Training metrics
            'train_loss': result.get('train_loss', 0),
            'train_r2': result.get('train_r2', 0),
            'train_mae': result.get('train_mae', 0),
            'train_mse': result.get('train_mse', 0),
            
            # Validation metrics
            'valid_loss': result.get('valid_loss', 0),
            'valid_r2': result.get('valid_r2', 0),
            'valid_mae': result.get('valid_mae', 0),
            'valid_mse': result.get('valid_mse', 0),
            'valid_weighted_r2': result.get('valid_weighted_r2', 0),
            'valid_inverter_r2': result.get('valid_inverter_r2', 0),
            'valid_load_r2': result.get('valid_load_r2', 0),
            'valid_slack_r2': result.get('valid_slack_r2', 0),
            
            # Test metrics
            'test_loss': result.get('test_loss', 0),
            'test_r2': result.get('test_r2', 0),
            'test_mae': result.get('test_mae', 0),
            'test_mse': result.get('test_mse', 0),
            'test_weighted_r2': result.get('test_weighted_r2', 0),
            'test_inverter_r2': result.get('test_inverter_r2', 0),
            'test_load_r2': result.get('test_load_r2', 0),
            'test_slack_r2': result.get('test_slack_r2', 0),
            
            # Learning rate (if available)
            'learning_rate': result.get('learning_rate', 0),
            
            # Additional metrics
            'nan_detected': result.get('nan_detected', False),
        }
        detailed_data.append(row)
    
    return pd.DataFrame(detailed_data)

def convert_numpy_types(obj):
    """Convert numpy types, Path objects, and other non-serializable types to JSON-serializable types."""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return list(convert_numpy_types(item) for item in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Path):
        return str(obj)
    elif hasattr(obj, '__fspath__'):  # Handle any path-like object
        return str(obj)
    elif isinstance(obj, slice):
        return f"slice({obj.start}, {obj.stop}, {obj.step})"
    elif hasattr(obj, '__dict__'):  # Handle complex objects by converting to string
        return str(obj)
    elif callable(obj):  # Handle functions/methods
        return str(obj)
    else:
        # Try to convert to string for any other non-serializable type
        try:
            # Test if it's already JSON serializable by checking basic types
            if isinstance(obj, (str, int, float, bool, type(None))):
                return obj
            else:
                return str(obj)
        except:
            return str(obj)

def create_training_summary(full_results: List[Dict[str, Any]], 
                          skill_score_results: Optional[Dict[str, Any]],
                          training_metadata: Dict[str, Any],
                          training_duration: str,
                          training_duration_seconds: float = 0,
                          baseline_training_duration: Optional[float] = None) -> pd.DataFrame:
    """Create a high-level training summary."""
    if not full_results:
        return pd.DataFrame()
    
    final_result = full_results[-1]
    best_result = max(full_results, key=lambda x: x.get('test_r2', 0))
    best_epoch = full_results.index(best_result) + 1
    
    summary_data = [{
        'experiment_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_name': training_metadata.get('config', {}).get('model_name', 'unknown'),
        'training_duration': training_duration,
        'training_duration_seconds': training_duration_seconds,
        'baseline_duration_seconds': baseline_training_duration if baseline_training_duration else 0,
        'baseline_duration_human': format_duration(baseline_training_duration) if baseline_training_duration else 'N/A',
        'duration_ratio_vs_baseline': training_duration_seconds / baseline_training_duration if baseline_training_duration else 'N/A',
        'total_epochs': len(full_results),
        'best_epoch': best_epoch,
        'best_test_r2': best_result.get('test_r2', 0),
        'final_test_r2': final_result.get('test_r2', 0),
        'final_train_r2': final_result.get('train_r2', 0),
        'final_valid_r2': final_result.get('valid_r2', 0),
        'final_weighted_r2': final_result.get('test_weighted_r2', 0),
        'final_inverter_r2': final_result.get('test_inverter_r2', 0),
        'final_load_r2': final_result.get('test_load_r2', 0),
        'final_train_loss': final_result.get('train_loss', 0),
        'final_valid_loss': final_result.get('valid_loss', 0),
        'final_test_loss': final_result.get('test_loss', 0),
    }]
    
    # Add skill scores if available
    if skill_score_results:
        skill_scores = skill_score_results.get('skill_scores', {})
        summary_data[0].update({
            'test_r2_skill_score': skill_scores.get('test_r2_skill', 0),
            'train_r2_skill_score': skill_scores.get('train_r2_skill', 0),
            'weighted_r2_skill_score': skill_scores.get('weighted_r2_skill', 0),
            'inverter_r2_skill_score': skill_scores.get('inverter_r2_skill', 0),
            'load_r2_skill_score': skill_scores.get('load_r2_skill', 0),
        })
        
        # Add baseline comparison
        baseline = skill_score_results.get('baseline_performance', {})
        summary_data[0].update({
            'baseline_test_r2': baseline.get('test_r2', 0),
            'baseline_train_r2': baseline.get('train_r2', 0),
            'baseline_weighted_r2': baseline.get('weighted_r2', 0),
        })
    
    return pd.DataFrame(summary_data)

def create_skill_scores_summary(skill_score_results: Dict[str, Any]) -> pd.DataFrame:
    """Create a detailed comparison between baseline and GNN model."""
    skill_scores = skill_score_results.get('skill_scores', {})
    baseline_performance = skill_score_results.get('baseline_performance', {})
    gnn_performance = skill_score_results.get('gnn_performance', {})
    
    data = []
    
    # Add baseline performance
    data.append({
        'model': 'Linear_Regression_Baseline',
        'train_r2': baseline_performance.get('train_r2', 0),
        'test_r2': baseline_performance.get('test_r2', 0),
        'inverter_r2': baseline_performance.get('inverter_r2', 0),
        'load_r2': baseline_performance.get('load_r2', 0),
        'slack_r2': baseline_performance.get('slack_r2', 0),
        'weighted_r2': baseline_performance.get('weighted_r2', 0),
        'train_r2_skill': 0.0,  # Baseline has 0 skill by definition
        'test_r2_skill': 0.0,
        'inverter_r2_skill': 0.0,
        'load_r2_skill': 0.0,
        'slack_r2_skill': 0.0,
        'weighted_r2_skill': 0.0
    })
    
    # Add GNN performance with skill scores
    data.append({
        'model': 'DBGNN',
        'train_r2': gnn_performance.get('train_r2', 0),
        'test_r2': gnn_performance.get('test_r2', 0),
        'inverter_r2': gnn_performance.get('inverter_r2', 0),
        'load_r2': gnn_performance.get('load_r2', 0),
        'slack_r2': gnn_performance.get('slack_r2', 0),
        'weighted_r2': gnn_performance.get('weighted_r2', 0),
        'train_r2_skill': skill_scores.get('train_r2_skill', 0),
        'test_r2_skill': skill_scores.get('test_r2_skill', 0),
        'inverter_r2_skill': skill_scores.get('inverter_r2_skill', 0),
        'load_r2_skill': skill_scores.get('load_r2_skill', 0),
        'slack_r2_skill': skill_scores.get('slack_r2_skill', 0),
        'weighted_r2_skill': skill_scores.get('weighted_r2_skill', 0)
    })
    
    return pd.DataFrame(data)

def create_duration_comparison(gnn_duration_seconds: float, 
                             baseline_duration_seconds: float,
                             final_metrics: Dict[str, Any]) -> pd.DataFrame:
    """Create a comparison of training durations and efficiency metrics."""
    data = []
    
    baseline_test_r2 = final_metrics.get('baseline_test_r2') or 0
    baseline_weighted_r2 = final_metrics.get('baseline_weighted_r2') or 0
    final_test_r2 = final_metrics.get('final_test_r2') or 0
    final_weighted_r2 = final_metrics.get('final_weighted_r2') or 0

    # Baseline row
    data.append({
        'model': 'Linear_Regression_Baseline',
        'training_duration_seconds': baseline_duration_seconds,
        'training_duration_human': format_duration(baseline_duration_seconds),
        'test_r2': baseline_test_r2,
        'weighted_r2': baseline_weighted_r2,
        'r2_per_second': baseline_test_r2 / baseline_duration_seconds if baseline_duration_seconds > 0 else 0,
        'weighted_r2_per_second': baseline_weighted_r2 / baseline_duration_seconds if baseline_duration_seconds > 0 else 0,
        'duration_ratio': 1.0,
        'performance_improvement': 0.0
    })

    # GNN row
    test_r2_improvement = final_test_r2 - baseline_test_r2
    weighted_r2_improvement = final_weighted_r2 - baseline_weighted_r2
    duration_ratio = gnn_duration_seconds / baseline_duration_seconds if baseline_duration_seconds > 0 else 0

    data.append({
        'model': 'DBGNN',
        'training_duration_seconds': gnn_duration_seconds,
        'training_duration_human': format_duration(gnn_duration_seconds),
        'test_r2': final_test_r2,
        'weighted_r2': final_weighted_r2,
        'r2_per_second': final_test_r2 / gnn_duration_seconds if gnn_duration_seconds > 0 else 0,
        'weighted_r2_per_second': final_weighted_r2 / gnn_duration_seconds if gnn_duration_seconds > 0 else 0,
        'duration_ratio': duration_ratio,
        'performance_improvement': test_r2_improvement,
        'weighted_performance_improvement': weighted_r2_improvement,
        'improvement_per_extra_second': test_r2_improvement / (gnn_duration_seconds - baseline_duration_seconds) if (gnn_duration_seconds - baseline_duration_seconds) > 0 else 0
    })
    
    return pd.DataFrame(data)

def create_final_metrics_summary(full_results: List[Dict[str, Any]],
                                skill_score_results: Optional[Dict[str, Any]],
                                training_metadata: Dict[str, Any],
                                training_duration: str) -> Dict[str, Any]:
    """Create final metrics summary with timing information."""
    if not full_results:
        return {}
    
    # Get best and final results
    best_result = max(full_results, key=lambda x: x.get('test_r2', 0))
    final_result = full_results[-1]
    best_epoch = full_results.index(best_result) + 1
    
    summary = {
        'experiment_id': training_metadata.get('experiment_id', 'unknown'),
        'model_name': training_metadata.get('config', {}).get('model_name', 'unknown'),
        'training_duration': training_duration,
        'training_duration_seconds': training_metadata.get('training_timing', {}).get('duration_seconds', 0),
        'total_epochs': len(full_results),
        'best_epoch': best_epoch,
        
        # Best performance
        'best_test_r2': best_result.get('test_r2', 0),
        'best_test_weighted_r2': best_result.get('test_weighted_r2', 0),
        'best_test_inverter_r2': best_result.get('test_inverter_r2', 0),
        'best_test_load_r2': best_result.get('test_load_r2', 0),
        
        # Final performance
        'final_test_r2': final_result.get('test_r2', 0),
        'final_train_r2': final_result.get('train_r2', 0),
        'final_valid_r2': final_result.get('valid_r2', 0),
        'final_weighted_r2': final_result.get('test_weighted_r2', 0),
        'final_inverter_r2': final_result.get('test_inverter_r2', 0),
        'final_load_r2': final_result.get('test_load_r2', 0),
        
        # Loss values
        'final_train_loss': final_result.get('train_loss', 0),
        'final_valid_loss': final_result.get('valid_loss', 0),
        'final_test_loss': final_result.get('test_loss', 0),
    }
    
    # Add skill scores if available
    if skill_score_results:
        skill_scores = skill_score_results.get('skill_scores', {})
        summary.update({
            'test_r2_skill_score': skill_scores.get('test_r2_skill', 0),
            'train_r2_skill_score': skill_scores.get('train_r2_skill', 0),
            'weighted_r2_skill_score': skill_scores.get('weighted_r2_skill', 0),
            'inverter_r2_skill_score': skill_scores.get('inverter_r2_skill', 0),
            'load_r2_skill_score': skill_scores.get('load_r2_skill', 0),
        })
        
        # Add baseline performance for reference
        baseline = skill_score_results.get('baseline_performance', {})
        summary.update({
            'baseline_test_r2': baseline.get('test_r2', 0),
            'baseline_train_r2': baseline.get('train_r2', 0),
            'baseline_weighted_r2': baseline.get('weighted_r2', 0),
        })
    
    return summary

def create_results_overview(overview_file: Path, final_metrics: Dict[str, Any], 
                          skill_score_results: Optional[Dict[str, Any]], 
                          training_duration: str) -> None:
    """Create a human-readable overview of the training results."""
    with open(overview_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TRAINING RESULTS OVERVIEW\n")
        f.write("="*70 + "\n\n")
        
        # Basic info
        f.write(f"Model: {final_metrics.get('model_name', 'Unknown')}\n")
        f.write(f"Training Duration: {training_duration}\n")
        if skill_score_results and 'baseline_training_duration' in skill_score_results:
            baseline_duration = skill_score_results['baseline_training_duration']
            baseline_duration_human = format_duration(baseline_duration)
            duration_ratio = (final_metrics.get('training_duration_seconds') or 0) / baseline_duration
            f.write(f"Baseline Duration: {baseline_duration_human}\n")
            f.write(f"Duration Ratio (DBGNN/Baseline): {duration_ratio:.1f}x\n")
        f.write(f"Total Epochs: {final_metrics.get('total_epochs', 0)}\n")
        f.write(f"Best Epoch: {final_metrics.get('best_epoch', 0)}\n\n")
        
        # Performance metrics
        f.write("FINAL PERFORMANCE:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Test R²:        {final_metrics.get('final_test_r2', 0):.4f}\n")
        f.write(f"Train R²:       {final_metrics.get('final_train_r2', 0):.4f}\n")
        f.write(f"Valid R²:       {final_metrics.get('final_valid_r2', 0):.4f}\n")
        f.write(f"Weighted R²:    {final_metrics.get('final_weighted_r2', 0):.4f}\n")
        f.write(f"Inverter R²:    {final_metrics.get('final_inverter_r2', 0):.4f}\n")
        f.write(f"Load R²:        {final_metrics.get('final_load_r2', 0):.4f}\n\n")
        
        # Best performance
        f.write("BEST PERFORMANCE:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Best Test R²:   {final_metrics.get('best_test_r2') or 0:.4f} (epoch {final_metrics.get('best_epoch') or 0})\n\n")
        
        # Skill scores if available
        if skill_score_results:
            f.write("SKILL SCORES (vs Linear Regression Baseline):\n")
            f.write("-" * 50 + "\n")
            f.write(f"Test R² Skill:     {final_metrics.get('test_r2_skill_score') or 0:.4f}\n")
            f.write(f"Train R² Skill:    {final_metrics.get('train_r2_skill_score') or 0:.4f}\n")
            f.write(f"Weighted R² Skill: {final_metrics.get('weighted_r2_skill_score') or 0:.4f}\n")
            f.write(f"Inverter R² Skill: {final_metrics.get('inverter_r2_skill_score') or 0:.4f}\n")
            f.write(f"Load R² Skill:     {final_metrics.get('load_r2_skill_score') or 0:.4f}\n\n")

            f.write("BASELINE COMPARISON:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Baseline Test R²:  {final_metrics.get('baseline_test_r2') or 0:.4f}\n")
            f.write(f"GNN Test R²:       {final_metrics.get('final_test_r2') or 0:.4f}\n")
            f.write(f"Improvement:       {(final_metrics.get('final_test_r2') or 0) - (final_metrics.get('baseline_test_r2') or 0):.4f}\n\n")
        
        f.write("="*70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n")
