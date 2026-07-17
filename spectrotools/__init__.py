"""
Low-Resolution Spectroscopy Reduction and Calibration Toolkit
"""

__version__ = "1.0.0"
__author__ = "Astronomy Data Analysis Pipeline"

# Expose modules for seamless structural packaging imports
from . import bias
from . import cosmic
from . import spectrum_extractor
from . import wavelength_calibrator
from . import output_saver

__all__ = [
    "bias",
    "cosmic",
    "spectrum_extractor",
    "wavelength_calibrator",
    "output_saver"
]
