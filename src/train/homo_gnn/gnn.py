import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .model_definitions.dbgnn import DBGNNModel
from .model_definitions.generic_gnn import GNNModelGeneric
from .building_blocks.gradient_clipping import GradientClipping
from .metric_object import MetricObject, MetricObjectNan


def get_device(cuda_flag):
    if cuda_flag and torch.cuda.is_available():
        print("cuda available:: send model to GPU")
        return torch.device("cuda:0")
    else:
        print("cuda unavailable:: train model on cpu")
        return torch.device("cpu")


def get_dropout(config, key, default=0.):
    return config[key] if key in config else default


def get_model(config, final_sigmoid_layer, dropout_final):
    model_name = config["model_name"]
    
    if model_name in ["GCN", "GAT", "TAG"]:
        # Use the generic GNN model for all PyTorch Geometric-based models
        layer_type = model_name.lower()
        
        # Common parameters
        in_channels = config["input_features_node_dim"]
        
        # Keep the final linear layer but disable sigmoid layer
        final_linear_layer = config["final_linear_layer"]
        final_sigmoid_layer = config["final_sigmoid_layer"]
            
        common_params = {
            "num_layers": config["num_layers"],
            "in_channels": in_channels,
            "hidden_channels": config["hidden_channels"],
            "layer_type": layer_type,
            "activation": config["activation_name_n"],
            "dropout": config["dropout_n"],
            "linear_layer_after_conv": config["linear_layer_after_conv"],
            "ll_after_conv_dim": config["ll_after_conv_dim"],
            "final_linear_layer": final_linear_layer,
            "final_sigmoid_layer": final_sigmoid_layer,
            "pool": config["pool"],
        }
        
        # Model-specific parameters
        if layer_type == "gat":
            common_params.update({
                "heads": config["heads"],
                "add_self_loops": config["add_self_loops"],
                "edge_dim": config["input_features_edge_dim"],
                "v2": config["GAT::v2"],
            })
        elif layer_type == "tag":
            common_params.update({
                "K": config["TAG::K"],
            })
        
        return GNNModelGeneric(**common_params)
    elif model_name == "DBGNN":
        dropout_n_in_lay = get_dropout(config, "dropout_n_in_lay", config.get("dropout_n", 0.))
        dropout_e_in_lay = get_dropout(config, "dropout_e_in_lay", config.get("dropout_e", 0.))
        dropout_n_after_lay = get_dropout(config, "dropout_n_after_lay", 0.)
        dropout_e_after_lay = get_dropout(config, "dropout_e_after_lay", 0.)
        return DBGNNModel(
            num_layers=config["num_layers"],
            in_channels_n=config["DBGNN::in_channels_n"],
            out_channels_n=config["DBGNN::out_channels_n"],
            hidden_channels_n=config["DBGNN::hidden_channels_n"],
            in_channels_e=config["DBGNN::in_channels_e"],
            hidden_channels_e=config["DBGNN::hidden_channels_e"],
            num_classes=config["num_classes"],
            num_steps=config["DBGNN::num_steps"],
            activation_name_n=config["activation_name_n"],
            activation_name_e=config["activation_name_e"],
            dropout_n_in_lay=dropout_n_in_lay,
            dropout_e_in_lay=dropout_e_in_lay,
            dropout_n_after_lay=dropout_n_after_lay,
            dropout_e_after_lay=dropout_e_after_lay,
            dropout_final=dropout_final,
            skip_connection_n=config["skip_connection_n"],
            skip_connection_e=config["skip_connection_e"],
            Δ=config["DBGNN::Δ"],
            dense_after_linDB=config["DBGNN::dense_after_linDB"],
            pool=config["pool"],
            final_linear_layer=config["final_linear_layer"],
            final_sigmoid_layer=final_sigmoid_layer,
            bias_zero=config["bias_zero"],
            scale_features=config["DBGNN::scale_features"],
        )
    else:
        raise ValueError(f"Unknown model type: {model_name}")


def get_criterion(config, device):
    crit = config["criterion"]
    if crit == "MSELoss":
        return nn.MSELoss().to(device)
    elif crit == "L1Loss":
        return nn.L1Loss().to(device)
    else:
        raise ValueError(f"Unknown criterion: {crit}")


def get_optimizer(config, model):
    opt = config["optim::optimizer"].lower()
    lr = config["optim::LR"]
    weight_decay = config["optim::weight_decay"]
    if opt == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=config["optim::momentum"],
            weight_decay=weight_decay,
        )
    elif opt == "adam":
        return optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    elif opt == "adamw":
        return optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt}")


def get_scheduler(config, optimizer, config_ray):
    scheduler_name = config["optim::scheduler"]
    if scheduler_name == "ReduceLROnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            "min",
            patience=config["optim::ReducePlat_patience"],
            factor=config["optim::LR_reduce_factor"],
        )
    elif scheduler_name in ["stepLR", "StepLR"]:  # Handle both cases
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get("optim::stepLR_step_size", 30),  # Default step size
            gamma=config.get("optim::LR_reduce_factor", 0.5),    # Default gamma
        )
    elif scheduler_name == "ExponentialLR":
        return optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=config["optim::ExponentialLR::gamma"], last_epoch=-1
        )
    elif scheduler_name == "OneCycleLR":
        # Handle case when config_ray is False (not using Ray)
        if config_ray and isinstance(config_ray, dict):
            steps_per_epoch = config_ray["len_trainloader"]
        else:
            # Default value when not using Ray
            steps_per_epoch = 100  # Default steps per epoch
        
        pct_start = config.get("optim::pct_start", 0.3)
        three_phase = config.get("optim::three_phase", False)
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["optim::max_LR"],
            steps_per_epoch=steps_per_epoch,
            epochs=config["epochs"],
            div_factor=config["optim::div_factor"],
            anneal_strategy=config["optim::anneal_strategy"],
            final_div_factor=config["optim::final_div_factor"],
            pct_start=pct_start,
            three_phase=three_phase,
        )
    elif scheduler_name in ("None", None):
        return None
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


class GNN(nn.Module):
    def __init__(self, config, config_ray=False):
        super(GNN, self).__init__()
        self.config = config
        self.cuda = config["cuda"]
        self.device = get_device(self.cuda)

        # Set seeds for reproducibility
        torch.manual_seed(config["manual_seed"])
        np.random.seed(config["manual_seed"])
        if self.cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self.dtype = config["dtype"]
        self.grid_type = config["grid_type"]
        dropout_final = config.get("dropout_final", False)

        # Model selection and instantiation
        model = get_model(config, config["final_sigmoid_layer"], dropout_final)

        if config["model_name"] != "GAT":
            print("did not precompile model")
            # model = torch.compile(model)  # Uncomment if needed

        if self.dtype == "float64":
            model.double()
        elif self.dtype == "float16":
            model.half()
        model.to(self.device)
        self.model = model

        # Loss function
        self.criterion = get_criterion(config, self.device)

        # Optimizer
        self.optimizer = get_optimizer(config, model)

        # Scheduler
        self.scheduler_name = config["optim::scheduler"]
        self.scheduler = get_scheduler(config, self.optimizer, config_ray)

        # Gradient clipping
        self.gradient_clipping = GradientClipping(
            config["gradient_clipping::grad_norm::max_norm"],
            config["gradient_clipping::grad_value::clip_value"],
        )

        # Metrics
        self.init_metrics(config)
    


    def init_metrics(self, config):
        list_metrics = config["list_metrics"]

        def metric_or_nan(metric_name, *args, **kwargs):
            return MetricObject(metric_name, *args, **kwargs).to(self.device) if metric_name in list_metrics else MetricObjectNan()

        self.r2_score = metric_or_nan("r2")
        self.mae_score = metric_or_nan("MAE")
        self.mse_score = metric_or_nan("MSE")

    def forward(self, x, edge_index=None, edge_attr=None, batch=None):
        # For typed models, pass the arguments directly to the model
        return self.model(x, edge_index, edge_attr, batch)

    def save_model(self, epoch, perf_dict, path=None):
        if path is not None:
            fname = path.joinpath(f"model_epoch_{epoch}.ptf")
            perf_dict["state_dict"] = self.model.state_dict()
            torch.save(perf_dict, fname)
        return None

    def scheduler_step(self, criterion):
        if self.scheduler_name == "ReduceLROnPlateau":
            self.scheduler.step(criterion)
        elif self.scheduler_name in ("stepLR", "ExponentialLR"):
            self.scheduler.step()
