import torch
import torch.nn as nn

"""
Why is gradient clipping done and used?

Gradient clipping is a technique used during the training of neural networks to prevent the problem of exploding gradients. 
Exploding gradients occur when large error gradients accumulate during backpropagation, resulting in very large updates to the model parameters.
This can cause the model to diverge or result in unstable training.

By clipping the gradients—either by value (capping each gradient component) or by norm (scaling the entire gradient vector if its norm exceeds a threshold),
we ensure that the gradients remain within a reasonable range. 
This stabilizes training, especially in deep networks or recurrent neural networks (RNNs), and helps the optimizer make steady progress toward convergence.
"""


class GradientClippingNorm(nn.Module):
    """
    Clips gradients by their norm.

    Args:
        max_norm (float): Maximum norm for gradient clipping.
    """
    def __init__(self, max_norm):
        super().__init__()
        self.max_norm = max_norm

    def forward(self, parameters):
        """
        Clips gradients by norm.

        Args:
            parameters (iterable or nn.Module): Parameters or module.
        Returns:
            float: Total norm of the parameters (before clipping).
        """
        params = parameters.parameters() if isinstance(parameters, nn.Module) else parameters
        return torch.nn.utils.clip_grad_norm_(params, self.max_norm)

class GradientClippingValue(nn.Module):
    """
    Clips gradients by their values.

    Args:
        clip_value (float): Maximum absolute value for gradient clipping.
    """
    def __init__(self, clip_value):
        super().__init__()
        self.clip_value = clip_value

    def forward(self, parameters):
        """
        Clips gradients by value.

        Args:
            parameters (iterable or nn.Module): Parameters or module.
        """
        params = parameters.parameters() if isinstance(parameters, nn.Module) else parameters
        torch.nn.utils.clip_grad_value_(params, self.clip_value)

class GradientClipping(nn.Module):
    """
    Manages gradient clipping by norm and/or value.

    Args:
        max_norm (float, optional): Maximum norm for gradient clipping.
        clip_value (float, optional): Maximum value for gradient clipping.

    Raises:
        ValueError: If neither max_norm nor clip_value is provided.
    """
    def __init__(self, max_norm=None, clip_value=None):
        super().__init__()
        if max_norm is None and clip_value is None:
            raise ValueError("At least one of max_norm or clip_value must be provided.")
        self.clipping_norm = GradientClippingNorm(max_norm) if max_norm is not None else None
        self.clipping_value = GradientClippingValue(clip_value) if clip_value is not None else None

    def forward(self, parameters):
        """
        Apply gradient clipping to the provided parameters.

        Args:
            parameters (iterable or nn.Module): Model parameters or module.

        Returns:
            float or None: The total norm before clipping if norm clipping is used, else None.
        """
        norm = None
        if self.clipping_norm:
            norm = self.clipping_norm(parameters)
        if self.clipping_value:
            self.clipping_value(parameters)
        return norm

    @staticmethod
    def clip_by_norm(parameters, max_norm):
        """Static utility for one-off norm clipping."""
        params = parameters.parameters() if isinstance(parameters, nn.Module) else parameters
        return torch.nn.utils.clip_grad_norm_(params, max_norm)

    @staticmethod
    def clip_by_value(parameters, clip_value):
        """Static utility for one-off value clipping."""
        params = parameters.parameters() if isinstance(parameters, nn.Module) else parameters
        torch.nn.utils.clip_grad_value_(params, clip_value)
