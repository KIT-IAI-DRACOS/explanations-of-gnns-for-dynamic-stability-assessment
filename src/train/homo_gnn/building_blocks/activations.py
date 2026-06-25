import torch.nn as nn

class Activations(nn.Module):
    """
    A wrapper for activation functions in PyTorch, allowing easy selection
    based on a string name.

    Supported activations: none, relu, leakyrelu, sigmoid, tanh, elu, gelu, softmax
    """

    _activation_map = {
        "none": nn.Identity,
        "relu": nn.ReLU,
        "leakyrelu": nn.LeakyReLU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "softmax": nn.Softmax,
    }

    def __init__(self, activation_name="None", **kwargs):
        super().__init__()
        name = activation_name.lower() 
        if name not in self._activation_map: 
            raise ValueError(f"Unsupported activation_name: {activation_name}. "
                             f"Supported: {list(self._activation_map.keys())}")
        # Softmax requires dim argument, handle as special case
        if name == "softmax" and "dim" not in kwargs:
            kwargs["dim"] = 1
        self.activation = self._activation_map[name](**kwargs)

    @classmethod
    def available_activations(cls):
        """Return a list of supported activation names."""
        return list(cls._activation_map.keys())

    def forward(self, x):
        return self.activation(x)
    
    
