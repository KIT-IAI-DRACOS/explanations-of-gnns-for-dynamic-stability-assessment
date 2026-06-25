from math import sqrt
from typing import Any, List, Optional, Dict
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm
import torch
from torch import Tensor

# Import PlotConfig for Okabe-Ito colors
try:
    from ..plot_config import PlotConfig
except ImportError:
    # Fallback if import fails
    class PlotConfig:
        OKABE_ITO = {
            'bluish_green': '#009E73',
            'vermillion': '#D55E00',
        }
        @classmethod
        def get_color(cls, name):
            return cls.OKABE_ITO[name]

# Optional imports (will be imported when needed)
try:
    import graphviz
except ImportError:
    graphviz = None

try:
    import networkx as nx
except ImportError:
    nx = None

BACKENDS = {'graphviz', 'networkx'}


def has_graphviz() -> bool:
    if graphviz is None:
        return False

    try:
        graphviz.Digraph().pipe()
    except graphviz.backend.ExecutableNotFound:
        return False

    return True

def plot_graph_with_edge_weights(
    edge_index: Tensor,
    edge_weight: Optional[Tensor] = None,
    path: Optional[str] = None,
    backend: Optional[str] = None,
    node_labels: Optional[List[str]] = None,
    node_frt: Optional[List[str]] = None,
    node_symbols: Optional[Dict[str, pd.Index]] = None,
    explainer_name: Optional[str] = None,
) -> Any:
    r"""Visualizes the graph given via :obj:`edge_index` and (optional)
    :obj:`edge_weight`.

    Args:
        edge_index (torch.Tensor): The edge indices.
        edge_weight (torch.Tensor, optional): The edge weights.
        path (str, optional): The path to where the plot is saved.
            If set to :obj:`None`, will visualize the plot on-the-fly.
            (default: :obj:`None`)
        backend (str, optional): The graph drawing backend to use for
            visualization (:obj:`"graphviz"`, :obj:`"networkx"`).
            If set to :obj:`None`, will use the most appropriate
            visualization backend based on available system packages.
            (default: :obj:`None`)
        node_labels (List[str], optional): The labels/IDs of nodes.
            (default: :obj:`None`)
    """
    if edge_weight is not None:  # Normalize edge weights.
        edge_weight = edge_weight - edge_weight.min()
        edge_weight = edge_weight / edge_weight.max()

    if edge_weight is not None:  # Discard any edges with zero edge weight:
        mask = edge_weight > 1e-7
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]

    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1))

    if backend is None:
        backend = 'graphviz' if has_graphviz() else 'networkx'

    if backend.lower() == 'networkx':
        return _visualize_graph_via_networkx(edge_index, edge_weight, path,
                                             node_labels)
    elif backend.lower() == 'graphviz': # currently we only use graphviz, so we don't extend other backends

        return _visualize_graph_via_graphviz(edge_index, edge_weight, path,
                                             node_labels=node_labels, node_symbols=node_symbols, node_frt=node_frt, explainer_name=explainer_name)

    raise ValueError(f"Expected graph drawing backend to be in "
                     f"{BACKENDS} (got '{backend}')")

def _visualize_graph_via_graphviz(
    edge_index: Tensor,
    edge_weight: Tensor,
    path: Optional[str] = None,
    node_labels: Optional[List[str]] = None,
    node_frt: Optional[List[float]] = None,  # These are the FRT probabilities
    node_symbols: Optional[Dict[str, pd.Index]] = None,
    explainer_name: Optional[str] = None,
) -> Any:

    def render_graph(path: Optional[str]):
        # Determine the format suffix from the path if provided.
        suffix = path.split('.')[-1] if path is not None else None
        g = graphviz.Digraph('graph', format=suffix, graph_attr={"rankdir": "TB"})

        # Extract edges and weights - preserve directed nature
        # edge_index is [2, num_edges] where first row is source, second row is target
        edge_list = []
        for i in range(edge_index.size(1)):
            src = edge_index[0, i].item()  # Source node
            dst = edge_index[1, i].item()  # Target node
            weight = edge_weight[i].item()  # Edge weight
            edge_list.append(((src, dst), weight))

        # Get all nodes in the graph
        all_nodes = set(range(edge_index.max().item() + 1))

        # Filter node indices for different bus types.
        # Handle both pandas Series and regular lists
        load_indices = [n for n in (node_symbols["load"].tolist() if hasattr(node_symbols["load"], 'tolist') else node_symbols["load"]) if n in all_nodes]
        inverter_indices = [n for n in (node_symbols["inverter"].tolist() if hasattr(node_symbols["inverter"], 'tolist') else node_symbols["inverter"]) if n in all_nodes]
        slack_indices = [n for n in (node_symbols["slack"].tolist() if hasattr(node_symbols["slack"], 'tolist') else node_symbols["slack"]) if n in all_nodes]

        # Define the custom colormap using Okabe-Ito colors
        # Bluish Green (positive/good) to Vermillion (negative/bad)
        # This is colorblind-friendly alternative to red-green
        bluish_green = PlotConfig.get_color('bluish_green')  # #009E73
        vermillion = PlotConfig.get_color('vermillion')      # #D55E00

        cmap = mcolors.LinearSegmentedColormap.from_list(
            'okabe_ito_importance',
            [vermillion, '#FFFFFF', bluish_green]  # Red-orange -> White -> Blue-green
        )

        # Apply the colormap to nodes
        colors = {node: mcolors.to_hex(cmap(node_frt[node])) for node in all_nodes}


        # Add nodes to Graphviz.
        for node in all_nodes:
            shape = 'circle'
            if node in load_indices:
                shape = 'circle'
            elif node in inverter_indices:
                shape = 'triangle'
            elif node in slack_indices:
                shape = 'diamond'

            main_label = str(node) if node_labels is None else node_labels[node]  # Main label (larger)
            sub_label = f"{node_frt[node]:.2f}"  # Sub-label (smaller)

            g.node(
                str(node),
                label=f'''<
                    <TABLE BORDER="0" CELLBORDER="0" CELLPADDING="0">
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="42">{main_label}</FONT></TD></TR>
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="26">{sub_label}</FONT></TD></TR>
                    </TABLE>
                >''',
                shape=shape,
                style='filled',
                fillcolor=colors.get(node, 'white'),
                fixedsize='true',
                width='2',
                height='2'
            )

        # Add edges to Graphviz - ensure directed nature is clear
        for (src, dst), w in edge_list:
            # Draw edges using grayscale color based on weight.
            hex_color = hex(255 - round(255 * w))[2:]
            hex_color = f'{hex_color}0' if len(hex_color) == 1 else hex_color
            
            # Add directed edge with arrowhead and weight label
            g.edge(
                str(src), str(dst), 
                color=f'#{hex_color}{hex_color}{hex_color}', 
                penwidth='10', 
                label=f'{w:.2f}', 
                fontsize='48pt',
                dir='forward',  # Ensure arrow direction
                arrowhead='normal'  # Add visible arrowhead
            )

        # Title and Graph Attributes.
        
        title = "Edge Importance (Directed)"
        if explainer_name is not None:
            title += f" with {explainer_name}"

        g.attr(label=title, fontsize="64pt", labelloc="t")

        if path is not None:
            # Remove the extension (Graphviz will add it automatically).
            base_path = '.'.join(path.split('.')[:-1])
            g.render(base_path, cleanup=True)  # Exports to the desired file format
        else:
            # For non-interactive mode, save to a default file
            default_path = f"graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            g.render(default_path.replace('.png', ''), cleanup=True)
            print(f"Graph saved as {default_path}")

        return g

    # Render the graph.
    return render_graph(path)

def plot_graph_with_node_features(
    edge_index,                           # A PyTorch tensor of shape [2, num_edges]
    node_features=None,                   # A tensor (or array) with feature values per node
    path: str = None,                     # If provided, the graph is rendered to file
    node_labels: list = None,             # Optional list of node labels
    node_frt: list = None,                # List of node importance values (e.g. for coloring)
    node_symbols: dict = None,            # Dictionary mapping bus types to indices (e.g., "load", "inverter", "slack")
    explainer_name: str = None,           # Optional name for the explainer (will appear in the title)
    algorithm_name: str = None,           # Optional name for the algorithm (will appear in the title)
) -> any:

    def render_graph(path: str = None):
        # Determine the file format (if saving) from the extension.
        suffix = path.split('.')[-1] if path is not None else None
        # Create undirected Graph (since edges are always bidirectional)
        g = graphviz.Graph('graph', format=suffix, graph_attr={"rankdir": "TB"})

        # Build the edge list - deduplicate bidirectional edges (keep only one)
        edge_set = set()
        for i in range(edge_index.size(1)):
            src = edge_index[0, i].item()
            dst = edge_index[1, i].item()
            # Normalize edge direction (smaller node first) to deduplicate
            edge_key = (min(src, dst), max(src, dst))
            edge_set.add(edge_key)
        edge_list = [(edge, 1.0) for edge in edge_set]
        
        # Get all nodes in the graph
        all_nodes = set(range(edge_index.max().item() + 1))
        
        # Filter node indices for bus types (if node_symbols provided)
        load_indices = []
        inverter_indices = []
        slack_indices = []
        if node_symbols is not None:
            load_indices = [n for n in node_symbols.get("load", []) if n in all_nodes]
            inverter_indices = [n for n in node_symbols.get("inverter", []) if n in all_nodes]
            slack_indices = [n for n in node_symbols.get("slack", []) if n in all_nodes]
        
        # ----- Features Colors -----
        # Use Okabe-Ito colorblind-friendly colors: Blue for positive, Pink for negative
        # Solid colors (no gradient) for better visibility in one-column papers
        okabe_blue = PlotConfig.get_color('blue')  # #0072B2 - positive
        okabe_pink = PlotConfig.get_color('reddish_purple')  # #CC79A7 - negative


        # Don't color nodes - they already display their values
        # Keep them white/neutral since the feature tables show the details
        colors = {node: "white" for node in all_nodes}
        
        # Add each node to the graph.
        for node in all_nodes:
            # Determine the node shape based on its type.
            shape = "circle"
            if node in load_indices:
                shape = "circle"
            elif node in inverter_indices:
                shape = "triangle"
            elif node in slack_indices:
                shape = "diamond"
            
            # Use the provided label (if any) or just the node id.
            label = str(node) if node_labels is None else node_labels[node]
            main_label = label
            sub_label = f"{node_frt[node]:.2f}" if node_frt is not None else ""
            
            # Build node attributes.
            node_attrs = {
                "label": f'''<
                    <TABLE BORDER="0" CELLBORDER="0" CELLPADDING="0">
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="42">{main_label}</FONT></TD></TR>
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="26">{sub_label}</FONT></TD></TR>
                    </TABLE>
                >''',
                "shape": shape,
                "style": "filled",
                "fillcolor": colors.get(node, "white"),
                "fixedsize": "true",
                "width": "2",
                "height": "2"
            }

            
            g.node(str(node), **node_attrs)
            
            # If node_features is provided, add an adjacent "feature" node showing the features.
            if node_features is not None:
                feature_values = node_features[node]
                # Initialize the html_label for the feature table.
                html_label = '<<TABLE BORDER="0" CELLBORDER="1" CELLPADDING="4">'

                for i in range(feature_values.shape[0]):
                    val = feature_values[i].item()
                    # Use solid colors: Blue for positive, Pink for negative, White for zero
                    # Text colors: white on blue, black on pink/white
                    if abs(val) < 0.0005:  # Effectively zero (rounds to .000)
                        cell_color = "white"
                        text_color = "black"
                        val_str = ".000"
                    elif val > 0:
                        cell_color = okabe_blue
                        text_color = "white"
                        val_str = f"{val:.3f}".lstrip('0')
                    else:
                        cell_color = okabe_pink
                        text_color = "black"
                        val_str = "-" + f"{abs(val):.3f}".lstrip('0')
                    html_label += f'<TR><TD BGCOLOR="{cell_color}"><FONT COLOR="{text_color}">{val_str}</FONT></TD></TR>'

                
                html_label += '</TABLE>>'
                feature_node_name = f"{node}_features"
                g.node(feature_node_name, label=html_label, shape="plaintext")
                g.edge(str(node), feature_node_name, style="invis", minlen="0")
        
        # Add edges (undirected - no arrows)
        for (src, dst), w in edge_list:
            hex_color = f'{hex(255 - round(255 * w))[2:]:0>2}'
            edge_color = f'#{hex_color}{hex_color}{hex_color}'
            g.edge(str(src), str(dst), color=edge_color)

        # Build the title string.
        title = "Node Feature Importance"
        if algorithm_name is not None:
            title = f"{algorithm_name} - {title}"
        if explainer_name is not None:
            title += f" with {explainer_name}"
        g.attr(label=title, fontsize="64pt", labelloc="t")
        
        # Either save to file (if path is provided) or display inline.
        if path is not None:
            base_path = '.'.join(path.split('.')[:-1])
            g.render(base_path, cleanup=True)
        else:
            # For non-interactive mode, save to a default file
            default_path = f"feature_graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            g.render(default_path.replace('.png', ''), cleanup=True)
            print(f"Feature graph saved as {default_path}")
        
        return g

    # Render the graph.
    return render_graph(path)

def plot_graph_with_edge_weights_undirected(
    edge_index: Tensor,
    edge_weight: Optional[Tensor] = None,
    path: Optional[str] = None,
    backend: Optional[str] = None,
    node_labels: Optional[List[str]] = None,
    node_frt: Optional[List[str]] = None,
    node_symbols: Optional[Dict[str, pd.Index]] = None,
    explainer_name: Optional[str] = None,
) -> Any:
    r"""Visualizes the graph given via :obj:`edge_index` and (optional)
    :obj:`edge_weight` as an undirected graph (for edge importance visualization).

    Args:
        edge_index (torch.Tensor): The edge indices.
        edge_weight (torch.Tensor, optional): The edge weights.
        path (str, optional): The path to where the plot is saved.
            If set to :obj:`None`, will visualize the plot on-the-fly.
            (default: :obj:`None`)
        backend (str, optional): The graph drawing backend to use for
            visualization (:obj:`"graphviz"`, :obj:`"networkx"`).
            If set to :obj:`None`, will use the most appropriate
            visualization backend based on available system packages.
            (default: :obj:`None`)
        node_labels (List[str], optional): The labels/IDs of nodes.
            (default: :obj:`None`)
    """
    if edge_weight is not None:  # Normalize edge weights.
        edge_weight = edge_weight - edge_weight.min()
        edge_weight = edge_weight / edge_weight.max()

    if edge_weight is not None:  # Discard any edges with zero edge weight:
        mask = edge_weight > 1e-7
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]

    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1))

    if backend is None:
        backend = 'graphviz' if has_graphviz() else 'networkx'

    if backend.lower() == 'networkx':
        return _visualize_graph_via_networkx(edge_index, edge_weight, path,
                                             node_labels)
    elif backend.lower() == 'graphviz': # currently we only use graphviz, so we don't extend other backends

        return _visualize_graph_via_graphviz_undirected(edge_index, edge_weight, path,
                                             node_labels=node_labels, node_symbols=node_symbols, node_frt=node_frt, explainer_name=explainer_name)

    raise ValueError(f"Expected graph drawing backend to be in "
                     f"{BACKENDS} (got '{backend}')")


def _visualize_graph_via_graphviz_undirected(
    edge_index: Tensor,
    edge_weight: Tensor,
    path: Optional[str] = None,
    node_labels: Optional[List[str]] = None,
    node_frt: Optional[List[float]] = None,  # These are the FRT probabilities
    node_symbols: Optional[Dict[str, pd.Index]] = None,
    explainer_name: Optional[str] = None,
) -> Any:

    def render_graph(path: Optional[str]):
        # Determine the format suffix from the path if provided.
        suffix = path.split('.')[-1] if path is not None else None
        g = graphviz.Graph('graph', format=suffix)  # Use Graph instead of Digraph for undirected

        # Extract edges and weights - for undirected graph, we need to deduplicate edges
        edge_dict = {}  # Use dict to deduplicate edges
        for i in range(edge_index.size(1)):
            src = edge_index[0, i].item()  # Source node
            dst = edge_index[1, i].item()  # Target node
            weight = edge_weight[i].item()  # Edge weight
            
            # For undirected graph, normalize edge direction (smaller node first)
            if src > dst:
                src, dst = dst, src
            
            # If edge already exists, take the maximum weight
            if (src, dst) in edge_dict:
                edge_dict[(src, dst)] = max(edge_dict[(src, dst)], weight)
            else:
                edge_dict[(src, dst)] = weight
        
        edge_list = list(edge_dict.items())

        # Get all nodes in the graph
        all_nodes = set(range(edge_index.max().item() + 1))

        # Filter node indices for different bus types.
        # Handle both pandas Series and regular lists
        load_indices = [n for n in (node_symbols["load"].tolist() if hasattr(node_symbols["load"], 'tolist') else node_symbols["load"]) if n in all_nodes]
        inverter_indices = [n for n in (node_symbols["inverter"].tolist() if hasattr(node_symbols["inverter"], 'tolist') else node_symbols["inverter"]) if n in all_nodes]
        slack_indices = [n for n in (node_symbols["slack"].tolist() if hasattr(node_symbols["slack"], 'tolist') else node_symbols["slack"]) if n in all_nodes]

        # Define the custom colormap using Okabe-Ito colors
        # Bluish Green (positive/good) to Vermillion (negative/bad)
        # This is colorblind-friendly alternative to red-green
        bluish_green = PlotConfig.get_color('bluish_green')  # #009E73
        vermillion = PlotConfig.get_color('vermillion')      # #D55E00

        cmap = mcolors.LinearSegmentedColormap.from_list(
            'okabe_ito_importance',
            [vermillion, '#FFFFFF', bluish_green]  # Red-orange -> White -> Blue-green
        )

        # Apply the colormap to nodes
        colors = {node: mcolors.to_hex(cmap(node_frt[node])) for node in all_nodes}


        # Add nodes to Graphviz.
        for node in all_nodes:
            shape = 'circle'
            if node in load_indices:
                shape = 'circle'
            elif node in inverter_indices:
                shape = 'triangle'
            elif node in slack_indices:
                shape = 'diamond'

            main_label = str(node) if node_labels is None else node_labels[node]  # Main label (larger)
            sub_label = f"{node_frt[node]:.2f}"  # Sub-label (smaller)

            g.node(
                str(node),
                label=f'''<
                    <TABLE BORDER="0" CELLBORDER="0" CELLPADDING="0">
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="42">{main_label}</FONT></TD></TR>
                        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="26">{sub_label}</FONT></TD></TR>
                    </TABLE>
                >''',
                shape=shape,
                style='filled',
                fillcolor=colors.get(node, 'white'),
                fixedsize='true',
                width='2',
                height='2'
            )

        # Add edges to Graphviz - undirected edges for edge importance
        for (src, dst), w in edge_list:
            # Draw edges using grayscale color based on weight.
            hex_color = hex(255 - round(255 * w))[2:]
            hex_color = f'{hex_color}0' if len(hex_color) == 1 else hex_color
            
            # Add undirected edge with weight label
            g.edge(
                str(src), str(dst), 
                color=f'#{hex_color}{hex_color}{hex_color}', 
                penwidth='10', 
                label=f'{w:.2f}', 
                fontsize='48pt'
            )

        # Title and Graph Attributes.
        
        title = "Edge Importance (Undirected)"
        if explainer_name is not None:
            title += f" with {explainer_name}"

        g.attr(label=title, fontsize="64pt", labelloc="t")

        if path is not None:
            # Remove the extension (Graphviz will add it automatically).
            base_path = '.'.join(path.split('.')[:-1])
            g.render(base_path, cleanup=True)  # Exports to the desired file format
        else:
            # For non-interactive mode, save to a default file
            default_path = f"graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            g.render(default_path.replace('.png', ''), cleanup=True)
            print(f"Graph saved as {default_path}")

        return g

    # Render the graph.
    return render_graph(path)

# NetworkX variant (fallback method - not recommended)
def _visualize_graph_via_networkx(
    edge_index: Tensor,
    edge_weight: Tensor,
    path: Optional[str] = None,
    node_labels: Optional[List[str]] = None,
) -> Any:

    g = nx.DiGraph()
    node_size = 800

    for node in edge_index.view(-1).unique().tolist():
        g.add_node(node if node_labels is None else node_labels[node])

    for (src, dst), w in zip(edge_index.t().tolist(), edge_weight.tolist()):
        if node_labels is not None:
            src = node_labels[src]
            dst = node_labels[dst]
        g.add_edge(src, dst, alpha=w)

    ax = plt.gca()
    pos = nx.spring_layout(g)
    for src, dst, data in g.edges(data=True):
        ax.annotate(
            '',
            xy=pos[src],
            xytext=pos[dst],
            arrowprops=dict(
                arrowstyle="<-",
                alpha=data['alpha'],
                shrinkA=sqrt(node_size) / 2.0,
                shrinkB=sqrt(node_size) / 2.0,
                connectionstyle="arc3,rad=0.1",
            ),
        )

    nx.draw_networkx_nodes(g, pos, node_size=node_size, node_color='white',
                           margins=0.1, edgecolors='black')
    nx.draw_networkx_labels(g, pos, font_size=10)

    if path is not None:
        plt.savefig(path)
    else:
        plt.show()

    plt.close()
