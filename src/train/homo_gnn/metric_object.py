import torch
import torch.nn as nn
from torchmetrics import (
    R2Score,
    MeanAbsoluteError,
    MeanSquaredError,
)

class MetricObjectNan(nn.Module):
    """
    Metric object that always returns NaN. Used as a placeholder or for testing.
    """
    def __init__(self):
        super().__init__()

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return torch.tensor(float('nan'), device=outputs.device)

    def update(self, outputs: torch.Tensor, labels: torch.Tensor) -> None:
        pass

    def reset(self) -> None:
        pass

    def compute(self) -> torch.Tensor:
        return torch.tensor(float('nan'))



class MetricObject(nn.Module):
    """
    General-purpose metric object for computing a variety of metrics.
    """
    def __init__(
        self,
        name: str,
        task: str = None,
        num_classes: int = None,
        beta: float = None,
        average: str = None,
    ):
        super().__init__()
        self.metric = self._init_metric(name, task, num_classes, beta, average)

    def _init_metric(self, name, task, num_classes, beta, average):
        name = name.lower()
        if name == "r2":
            return R2Score()
        elif name == "mae":
            return MeanAbsoluteError()
        elif name == "mse":
            return MeanSquaredError()
        else:
            raise ValueError(f"Unknown metric name: {name}")

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.metric(outputs, labels)

    def update(self, outputs: torch.Tensor, labels: torch.Tensor) -> None:
        self.metric.update(outputs, labels)

    def reset(self) -> None:
        self.metric.reset()

    def compute(self) -> float:
        result = self.metric.compute()
        self.metric.reset()
        return result.item() if hasattr(result, "item") else result