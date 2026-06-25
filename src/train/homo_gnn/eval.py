import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score

def eval_model_regression(gnn, data_loader, gnn_task_type):
    """Evaluate regression performance of the GNN model."""
    gnn.model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data in data_loader:
            data = data.to(gnn.device)
            output = torch.squeeze(gnn.model(data.x, data.edge_index, data.edge_attr, data.batch))
            
            # Only support nodal tasks
            if gnn_task_type != "node":
                print(f"Warning: Task type '{gnn_task_type}' is not supported. Using nodal task.")
                gnn_task_type = "node"
            
            labels = data.y
            if hasattr(data, 'mask'):
                mask = data.mask
                output, labels = output[mask], labels[mask]
            temp_loss = gnn.criterion(output, labels.float())

            # Check for NaN in loss
            if torch.isnan(temp_loss) or torch.isinf(temp_loss):
                print(f"Warning: NaN or Inf loss detected in evaluation: {temp_loss.item()}")
                return float('nan'), 0.0, 0.0, 0.0
            
            total_loss += temp_loss.item()
            gnn.r2_score.update(output, labels)
            gnn.mae_score.update(output, labels)
            gnn.mse_score.update(output, labels)

    n = data.y.shape[0] if hasattr(data, "y") else 1
    return (
        total_loss / n,
        gnn.r2_score.compute(),
        gnn.mae_score.compute(),
        gnn.mse_score.compute(),
    )


def eval_model_regression_with_node_types(gnn, data_loader, gnn_task_type, verbose=True):
    """Evaluate regression performance with separate node type R² scores and loss metrics."""
    gnn.model.eval()
    total_loss = 0.0

    # Collect all predictions and targets with node type information
    all_predictions = []
    all_targets = []
    all_node_features = []

    with torch.no_grad():
        for data in data_loader:
            data = data.to(gnn.device)
            output = torch.squeeze(gnn.model(data.x, data.edge_index, data.edge_attr, data.batch))

            # Only support nodal tasks
            if gnn_task_type != "node":
                print(f"Warning: Task type '{gnn_task_type}' is not supported. Using nodal task.")
                gnn_task_type = "node"

            labels = data.y
            node_features = data.x

            if hasattr(data, 'mask'):
                mask = data.mask
                output, labels, node_features = output[mask], labels[mask], node_features[mask]

            temp_loss = gnn.criterion(output, labels.float())

            # Check for NaN in loss
            if torch.isnan(temp_loss) or torch.isinf(temp_loss):
                print(f"Warning: NaN or Inf loss detected in evaluation: {temp_loss.item()}")
                return {
                    'loss': float('nan'),
                    'overall_r2': 0.0,
                    'overall_mae': 0.0,
                    'overall_mse': 0.0,
                    'inverter_r2': 0.0,
                    'load_r2': 0.0,
                    'slack_r2': 0.0,
                    'weighted_r2': 0.0,
                    'loss_inverter': None,
                    'loss_load': None,
                    'loss_slack': None,
                    'loss_least_stable_load_node': None,
                    'loss_most_stable_inverter_node': None
                }

            total_loss += temp_loss.item()

            # Store predictions, targets, and node features
            all_predictions.extend(output.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_node_features.extend(node_features.cpu().numpy())
            
            # Update overall metrics
            gnn.r2_score.update(output, labels)
            gnn.mae_score.update(output, labels)
            gnn.mse_score.update(output, labels)

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_node_features = np.array(all_node_features)
    
    # Calculate overall metrics
    n = len(all_targets)
    overall_loss = total_loss / n if n > 0 else float('nan')
    overall_r2 = gnn.r2_score.compute()
    overall_mae = gnn.mae_score.compute()
    overall_mse = gnn.mse_score.compute()
    
    # Separate by node types using binary indicators (first 3 features)
    # Assuming node features structure: [Is_Inverter, Is_Load, Is_Slack, ...]
    inverter_mask = all_node_features[:, 0] == 1  # Is Inverter Node
    load_mask = all_node_features[:, 1] == 1      # Is Load Node  
    slack_mask = all_node_features[:, 2] == 1     # Is Slack Node
    
    # Calculate R² for each node type (need at least 2 samples for R²)
    inverter_r2 = None
    load_r2 = None
    slack_r2 = None

    inverter_count = int(np.sum(inverter_mask))
    load_count = int(np.sum(load_mask))
    slack_count = int(np.sum(slack_mask))

    if inverter_count > 1:
        inverter_r2 = r2_score(all_targets[inverter_mask], all_predictions[inverter_mask])

    if load_count > 1:
        load_r2 = r2_score(all_targets[load_mask], all_predictions[load_mask])

    if slack_count > 1:
        slack_r2 = r2_score(all_targets[slack_mask], all_predictions[slack_mask])

    # Calculate weighted R² (focusing on inverter and load nodes)
    # Only use valid (non-None) values
    if inverter_r2 is not None and load_r2 is not None:
        weighted_r2 = 0.5 * inverter_r2 + 0.5 * load_r2
    elif inverter_r2 is not None:
        weighted_r2 = inverter_r2
    elif load_r2 is not None:
        weighted_r2 = load_r2
    else:
        weighted_r2 = None

    # Calculate node-type specific loss metrics (MSE)
    loss_inverter = None
    loss_load = None
    loss_slack = None

    if inverter_count > 0:
        inverter_errors = all_predictions[inverter_mask] - all_targets[inverter_mask]
        loss_inverter = float(np.mean(inverter_errors ** 2))

    if load_count > 0:
        load_errors = all_predictions[load_mask] - all_targets[load_mask]
        loss_load = float(np.mean(load_errors ** 2))

    if slack_count > 0:
        slack_errors = all_predictions[slack_mask] - all_targets[slack_mask]
        loss_slack = float(np.mean(slack_errors ** 2))

    # Calculate loss for least stable load node (lowest target value, closest to 0)
    # and most stable inverter node (highest target value, closest to 1)
    loss_least_stable_load_node = None
    loss_most_stable_inverter_node = None

    if load_count > 0:
        load_targets = all_targets[load_mask]
        load_predictions = all_predictions[load_mask]
        # Least stable = minimum target value (closest to 0)
        least_stable_idx = np.argmin(load_targets)
        loss_least_stable_load_node = float((load_predictions[least_stable_idx] - load_targets[least_stable_idx]) ** 2)

    if inverter_count > 0:
        inverter_targets = all_targets[inverter_mask]
        inverter_predictions = all_predictions[inverter_mask]
        # Most stable = maximum target value (closest to 1)
        most_stable_idx = np.argmax(inverter_targets)
        loss_most_stable_inverter_node = float((inverter_predictions[most_stable_idx] - inverter_targets[most_stable_idx]) ** 2)

    # Print detailed results only if verbose
    if verbose:
        print(f"Node type distribution:")
        if inverter_count > 0:
            r2_str = f"{inverter_r2:.4f}" if inverter_r2 is not None else "N/A (need ≥2 samples)"
            loss_str = f"{loss_inverter:.6e}" if loss_inverter is not None else "N/A"
            print(f"  Inverter nodes: {inverter_count} (R² = {r2_str}, Loss = {loss_str})")
        if load_count > 0:
            r2_str = f"{load_r2:.4f}" if load_r2 is not None else "N/A (need ≥2 samples)"
            loss_str = f"{loss_load:.6e}" if loss_load is not None else "N/A"
            print(f"  Load nodes: {load_count} (R² = {r2_str}, Loss = {loss_str})")
        if slack_count > 0:
            r2_str = f"{slack_r2:.4f}" if slack_r2 is not None else "N/A (need ≥2 samples)"
            loss_str = f"{loss_slack:.6e}" if loss_slack is not None else "N/A"
            print(f"  Slack nodes: {slack_count} (R² = {r2_str}, Loss = {loss_str})")
        print(f"Overall R²: {overall_r2:.4f}")
        if weighted_r2 is not None:
            print(f"Weighted R² (0.5*Inv + 0.5*Load): {weighted_r2:.4f}")
        else:
            print(f"Weighted R²: N/A")

        # Print special node metrics
        if loss_least_stable_load_node is not None:
            print(f"Loss (Least Stable Load Node): {loss_least_stable_load_node:.6e}")
        if loss_most_stable_inverter_node is not None:
            print(f"Loss (Most Stable Inverter Node): {loss_most_stable_inverter_node:.6e}")

    return {
        'loss': overall_loss,
        'overall_r2': float(overall_r2),
        'overall_mae': float(overall_mae),
        'overall_mse': float(overall_mse),
        'inverter_r2': float(inverter_r2) if inverter_r2 is not None else None,
        'load_r2': float(load_r2) if load_r2 is not None else None,
        'slack_r2': float(slack_r2) if slack_r2 is not None else None,
        'weighted_r2': float(weighted_r2) if weighted_r2 is not None else None,
        'loss_inverter': loss_inverter,
        'loss_load': loss_load,
        'loss_slack': loss_slack,
        'loss_least_stable_load_node': loss_least_stable_load_node,
        'loss_most_stable_inverter_node': loss_most_stable_inverter_node,
        'node_counts': {
            'inverter': inverter_count,
            'load': load_count,
            'slack': slack_count
        }
    }