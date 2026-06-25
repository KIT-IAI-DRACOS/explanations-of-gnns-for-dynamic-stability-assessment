import torch

def train_epoch_regression(gnn, data_loader, gnn_task_type="node"):
    gnn.model.train()
    total_loss = 0.0
    skipped_batches = 0
    total_batches = 0
    for data in data_loader:
        data = data.to(gnn.device)
        gnn.optimizer.zero_grad()

        output = gnn.model(data.x, data.edge_index, data.edge_attr, data.batch).squeeze()

        # Only support nodal tasks
        if gnn_task_type != "node":
            print(f"Warning: Task type '{gnn_task_type}' is not supported. Using nodal task.")
            gnn_task_type = "node"
        
        labels = data.y
        if hasattr(data, 'mask'):
            
            mask = data.mask
            output = output[mask]
            labels = labels[mask]
            
        temp_loss = gnn.criterion(output, labels.float())

        # Check for NaN in loss before backward pass
        if torch.isnan(temp_loss) or torch.isinf(temp_loss):
            print(f"Warning: NaN or Inf loss detected: {temp_loss.item()}")
            return float('nan'), 0.0, 0.0, 0.0
        
        temp_loss.backward()
        
        # Check for NaN in gradients
        has_nan_grad = False
        for param in gnn.model.parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    has_nan_grad = True
                    break
        
        if has_nan_grad:
            print("Warning: NaN or Inf gradients detected, skipping batch")
            skipped_batches += 1
            continue
        
        # Gradient clipping
        if hasattr(gnn, 'config') and gnn.config.get("gradient_clipping::grad_norm", False):
            torch.nn.utils.clip_grad_norm_(gnn.model.parameters(), gnn.config["gradient_clipping::grad_norm::max_norm"])
        if hasattr(gnn, 'config') and gnn.config.get("gradient_clipping::grad_value", False):
            torch.nn.utils.clip_grad_value_(gnn.model.parameters(), gnn.config["gradient_clipping::grad_value::clip_value"])
        
        gnn.optimizer.step()
        
        total_loss += temp_loss.item()
        total_batches += 1
        
        # Update metrics
        gnn.r2_score.update(output, labels)
        gnn.mae_score.update(output, labels)
        gnn.mse_score.update(output, labels)

    if total_batches == 0:
        return float('nan'), 0.0, 0.0, 0.0
    
    return (
        total_loss / total_batches,
        gnn.r2_score.compute(),
        gnn.mae_score.compute(),
        gnn.mse_score.compute(),
    )
