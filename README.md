# HFOSC-spectrum_extractor
# SpectroTools

**Version:** 1.0.0
**Instrument:** HFOSC (Himalayan Faint Object Spectrograph and Camera)
**Telescope:** 2.0 m Himalayan Chandra Telescope (HCT)
**Author:** Arpan Ghosh et al.

---

## Overview

SpectroTools is a Python-based reduction and calibration toolkit developed for low-resolution long-slit spectroscopic observations obtained with the Himalayan Chandra Telescope (HCT) using HFOSC.

The package provides an end-to-end workflow for:

* Master bias creation
* Bias subtraction
* Cosmic ray removal
* Automatic spectral trace determination
* Sky background estimation
* Horne (1986) optimal extraction
* Arc spectrum extraction
* Wavelength calibration
* Production of wavelength-calibrated 1D FITS spectra

The toolkit was designed to provide a lightweight, transparent, and reproducible alternative to traditional IRAF-based workflows while remaining fully compatible with standard FITS data products.

---

## Features

### Image Calibration

* Median-combined master bias generation
* Automatic FITS header propagation
* Bias subtraction for science and calibration frames

### Cosmic Ray Rejection

* LA-Cosmic implementation through AstroScrappy
* Automatic identification and masking of cosmic-ray events
* Cosmic-cleaned FITS output generation

### Spectrum Extraction

* Automatic trace identification
* Polynomial trace fitting
* Sky background estimation using parallel sky windows
* Horne (1986) optimal extraction
* Error spectrum propagation
* Arc extraction using the science trace footprint

### Wavelength Calibration

* JSON-based wavelength reference solutions
* Automatic polynomial fitting
* Arc cross-correlation flexure correction
* Night-to-night wavelength shift tracking
* Dispersion diagnostics and RMS reporting

### Data Products

Final outputs include:

* Extracted science spectrum
* Error spectrum
* Sky background spectrum
* Extracted arc spectrum
* Wavelength-calibrated FITS binary table

---

## Installation

Clone the repository:

```bash
git clone https://github.com/MeArpanGhosh/spectrotools.git
cd spectrotools
```

Install dependencies:

```bash
pip install numpy scipy matplotlib astropy ccdproc astroscrappy
```

Optional:

```bash
pip install jupyter
```

---

## Package Structure

```text
spectrotools/
│
├── bias.py
├── cosmic.py
├── spectrum_extractor.py
├── wavelength_calibrator.py
├── output_saver.py
└── __init__.py
```

---

## Workflow

### 1. Create Master Bias

```python
from spectrotools import bias

master_bias = bias.make_master_bias(bias_files)
```

### 2. Bias Subtraction

```python
science = bias.subtract_bias(
    "science.fits",
    master_bias
)
```

### 3. Cosmic Ray Removal

```python
from spectrotools import cosmic

science_clean = cosmic.remove_cosmics(
    science,
    "science_bias_sub.fits"
)
```

### 4. Extract Spectrum

```python
from spectrotools import spectrum_extractor

result = spectrum_extractor.extract_spectrum(
    science_clean,
    arc_image,
    aperture=8
)
```

Returned dictionary:

```python
{
    "flux",
    "error",
    "sky",
    "arc",
    "trace"
}
```

### 5. Wavelength Calibration

Prepare a JSON wavelength reference:

```json
{
    "pixels": [100.2, 250.8, 502.3],
    "wavelength": [6506.5, 7067.2, 7723.8]
}
```

Then:

```python
from spectrotools import wavelength_calibrator

calibrated = wavelength_calibrator.run_wavelength_calibration(
    result,
    "reference_solution.json",
    ref_arc_flux_path="master_arc.npy"
)
```

### 6. Save Final Spectrum

```python
from spectrotools import output_saver

output_saver.save_calibrated_spectrum(
    calibrated,
    "science.fits"
)
```

---

## Output FITS Format

Extension 1 contains:

| Column     | Description              |
| ---------- | ------------------------ |
| WAVELENGTH | Wavelength array (Å)     |
| FLUX       | Extracted source flux    |
| FLUX_ERROR | Propagated uncertainty   |
| SKY        | Extracted sky background |

---

## Scientific Methods

### Spectral Trace Determination

The extraction pipeline automatically locates the target spectrum and models its curvature using a polynomial trace fit across the detector.

### Sky Subtraction

Sky background is estimated from regions adjacent to the extraction aperture and removed prior to optimal extraction.

### Optimal Extraction

SpectroTools implements a Horne (1986) optimal extraction framework that:

* Constructs an empirical spatial profile
* Estimates variance from detector characteristics
* Produces maximum-S/N 1D spectra
* Propagates extraction uncertainties

### Wavelength Calibration

A polynomial wavelength solution is fitted from user-supplied arc-line identifications. Instrument flexure is corrected using cross-correlation of nightly arc spectra against a reference arc template.

---

## Recommended HFOSC Detector Parameters

Current defaults are:

| Parameter        | Value      |
| ---------------- | ---------- |
| Gain             | 1.8 e⁻/ADU |
| Read Noise       | 6.3 e⁻     |
| Saturation Level | 65535 ADU  |

Users should verify these values against the detector configuration corresponding to their observing run.

---

## Citation

If you use SpectroTools in published work, please cite:

> Ghosh, A. et al. SpectroTools: A Python Toolkit for HFOSC Spectroscopic Reduction and Calibration (Version 1.0).

In addition, please cite:

> Horne, K. 1986, PASP, 98, 609

for the optimal extraction methodology.

---

## Contributing

Bug reports, feature requests, and pull requests are welcome.

Suggested future developments:

* Flat-field correction
* Flux calibration
* Batch reduction mode
* GUI interface

---

## License

MIT License

Copyright (c) 2026 Arpan Ghosh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files to deal in the Software without restriction.
