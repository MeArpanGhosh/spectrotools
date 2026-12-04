"""
Low-Resolution Spectroscopy Reduction and Calibration Toolkit
"""

__version__ = "2.0.0"
__author__ = "Astronomy Data Analysis Pipeline"

# Expose modules for seamless structural packaging imports
from . import bias
from . import cosmic
from . import flat
from . import spectrum_extractor
from . import wavelength_calibrator
from . import output_saver
from . import flux_calibrator
from . import report_logger


__all__ = [
    "bias",
    "cosmic",
    "flat",
    "spectrum_extractor",
    "wavelength_calibrator",
    "output_saver",
    "flux_calibrator",
    "report_logger"
]
