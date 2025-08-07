"""
Trade Tech Module - Technical Analysis for Trading

This module provides technical analysis capabilities including:
- Time series forecasting with PatchTST
- Technical indicators calculation
- Real-time prediction
- Backtesting framework
"""

from .models.patch_tst import PatchTST, PatchTSTForecaster
from .data.dataset import TechTimeSeriesDataset, MultiSymbolDataset
from .data.indicators import IndicatorCalculator
from .config import TechConfig, get_preset_config

__version__ = "0.1.0"

__all__ = [
    "PatchTST",
    "PatchTSTForecaster", 
    "TechTimeSeriesDataset",
    "MultiSymbolDataset",
    "IndicatorCalculator",
    "TechConfig",
    "get_preset_config"
]