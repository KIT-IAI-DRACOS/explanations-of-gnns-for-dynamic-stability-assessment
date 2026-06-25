"""
Centralized plotting configuration for consistent publication-quality plots.

This module provides:
- LaTeX font configuration
- Okabe-Ito colorblind-friendly color palette
- Utility functions for applying plot styles
- Standard plot saving functions (PNG + SVG)
"""

from pathlib import Path
from typing import Optional, Union
import matplotlib.pyplot as plt


class PlotConfig:
    """Centralized plotting configuration for publication-quality figures."""

    # Okabe-Ito color palette (colorblind-friendly)
    OKABE_ITO = {
        'orange': '#E69F00',
        'sky_blue': '#56B4E9',
        'bluish_green': '#009E73',
        'yellow': '#F0E442',
        'blue': '#0072B2',
        'vermillion': '#D55E00',
        'reddish_purple': '#CC79A7',
        'black': '#000000',
        'gray': '#999999'
    }

    # Default matplotlib rcParams for LaTeX rendering
    DEFAULT_RC_PARAMS = {
        'text.usetex': True,
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman'],
        'font.size': 10,
    }

    @classmethod
    def apply(cls, rc_params: Optional[dict] = None):
        """
        Apply publication-quality plot settings to matplotlib.

        Args:
            rc_params: Optional dictionary to override default rcParams.
                      If None, uses DEFAULT_RC_PARAMS.
        """
        params = cls.DEFAULT_RC_PARAMS.copy()
        if rc_params:
            params.update(rc_params)

        for key, value in params.items():
            plt.rcParams[key] = value

    @classmethod
    def get_color(cls, color_name: str) -> str:
        """
        Get a color from the Okabe-Ito palette.

        Args:
            color_name: Name of the color (e.g., 'blue', 'orange', 'gray')

        Returns:
            Hex color code

        Raises:
            KeyError: If color_name is not in the palette
        """
        return cls.OKABE_ITO[color_name]

    @classmethod
    def get_palette(cls) -> dict:
        """
        Get the full Okabe-Ito color palette.

        Returns:
            Dictionary mapping color names to hex codes
        """
        return cls.OKABE_ITO.copy()

    @staticmethod
    def save_figure(
        output_path: Union[str, Path],
        dpi: int = 300,
        formats: tuple = ('png', 'svg'),
        bbox_inches: str = 'tight',
        verbose: bool = True
    ):
        """
        Save the current matplotlib figure in multiple formats.

        Args:
            output_path: Base output path (extension will be replaced)
            dpi: DPI for raster formats (default: 300)
            formats: Tuple of format strings (default: ('png', 'svg'))
            bbox_inches: Bounding box setting (default: 'tight')
            verbose: If True, print save confirmation (default: True)
        """
        output_path = Path(output_path)
        saved_files = []

        for fmt in formats:
            file_path = output_path.with_suffix(f'.{fmt}')

            if fmt in ('png', 'jpg', 'jpeg', 'tiff'):
                plt.savefig(file_path, dpi=dpi, bbox_inches=bbox_inches)
            else:
                plt.savefig(file_path, bbox_inches=bbox_inches)

            saved_files.append(str(file_path))

        if verbose:
            print(f"  Saved plots to: {', '.join(saved_files)}")

    @staticmethod
    def setup_latex_fonts(font_size: int = 10):
        """
        Quick setup for LaTeX fonts with specified font size.

        Args:
            font_size: Base font size (default: 10)
        """
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Computer Modern Roman']
        plt.rcParams['font.size'] = font_size


# Convenience function for quick access
def apply_plot_style(rc_params: Optional[dict] = None):
    """
    Convenience function to apply publication-quality plot settings.

    Args:
        rc_params: Optional dictionary to override default rcParams
    """
    PlotConfig.apply(rc_params)


def get_okabe_ito_color(color_name: str) -> str:
    """
    Convenience function to get Okabe-Ito color.

    Args:
        color_name: Name of the color

    Returns:
        Hex color code
    """
    return PlotConfig.get_color(color_name)


def save_plot(
    output_path: Union[str, Path],
    dpi: int = 300,
    formats: tuple = ('png', 'svg'),
    verbose: bool = True
):
    """
    Convenience function to save current figure in multiple formats.

    Args:
        output_path: Base output path
        dpi: DPI for raster formats
        formats: Tuple of format strings
        verbose: If True, print save confirmation
    """
    PlotConfig.save_figure(output_path, dpi=dpi, formats=formats, verbose=verbose)
