# HFOSC-spectrum_extractor
# SpectroTools

[![Documentation](https://img.shields.io/badge/docs-Quarto%20Handbook-0d6efd.svg)](https://mearpanghosh.github.io/spectrotools/)

**Version:** 2.0.0
**Instrument:** HFOSC (Himalayan Faint Object Spectrograph and Camera)
**Telescope:** 2.0 m Himalayan Chandra Telescope (HCT)
**Author:** Arpan Ghosh et al.
**Handbook:** [https://mearpanghosh.github.io/spectrotools/](https://mearpanghosh.github.io/spectrotools/)

---

## Overview

SpectroTools is a Python-based reduction and calibration toolkit developed for low-resolution long-slit spectroscopic observations obtained with the Himalayan Chandra Telescope (HCT) using HFOSC.

The package provides an end-to-end workflow for:

* Master bias creation and bias subtraction
* Cosmic ray removal
* Optional halogen flat-fielding with dispersion and illumination normalization
* Automatic spectral trace determination and sky background estimation
* Horne (1986) optimal extraction and associated arc spectrum extraction
* Nightly wavelength calibration with cross-correlation flexure correction
* Atmospheric extinction and CALSPEC instrument response modeling
* Photometric flux calibration (Bessell, Gaia, and ZTF bands) or relative `counts/s` output
* Live reduction logging (`report.txt`) and non-overwriting, grism-tagged diagnostic PNG plots
* Production of wavelength- and flux-calibrated 1D FITS binary tables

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

### Optional Halogen Flat-Fielding (`flat.py`)

* Placed after cosmic-ray rejection (`bias -> cosmic -> flat -> extraction`) so raw ADU noise models remain valid for LA-Cosmic and Horne optimal extraction
* Saturation and non-linearity masking prior to combining (`sat_fraction * saturation`)
* Iterative sigma-clipped polynomial or cubic-spline dispersion continuum normalization (`fit_method="poly"` or `"spline"`)
* Optional slit-illumination gradient removal (`normalize_illumination=True`) so lamp gradients are not imprinted onto sky windows
* Two-sided clamping (`min_flat_val`, `max_flat_val`) with a `BADMASK` FITS extension
* FITS header compatibility checks (`GRISM`, `SLIT`, `CCDSUM`, `BINNING`) and safe no-op pass-through when no flat frames are supplied

### Spectrum Extraction

* Automatic trace identification and polynomial trace fitting
* Sky background estimation using parallel sky windows
* Horne (1986) optimal extraction with error spectrum propagation
* Arc extraction using the science trace footprint

### Wavelength Calibration

* Built-in HFOSC Grism 7 (`FeAr`) and Grism 8 (`FeNe`) arc reference tables and templates (plus custom overrides)
* Automatic polynomial fitting and arc cross-correlation flexure correction
* Night-to-night wavelength shift tracking, dispersion diagnostics, and RMS reporting

### Atmospheric Extinction Correction

* Bundled IAO Hanle atmospheric extinction curve (`calspec/iao_extinction.dat`)
* Automatic airmass resolution from FITS headers (`AIRMASS`, `AIRMASS0`, `SECZ`, `AMASS`)
* Fallback Pickering (2002) / Stetson exposure-averaged airmass estimation from RA/Dec, `DATE-OBS` + UT start time, and `EXPTIME` for IAO Hanle (or user-supplied site / interactive prompt)

### Instrument Response Modeling

* Bundled CALSPEC standard-star spectra (`feige34_stis_006.fits`, `feige110_stisnic_008.fits`) degraded to HFOSC resolving power ($R \sim 1200$)
* Telluric- and edge-masked median-filtered polynomial response fit per grism
* Explicit `NaN` masking and `QUALITY` flagging (`0 = good`, `1 = bad/uncalibrated`) outside the fitted wavelength range

### Photometric Flux Calibration

* Vega zero-points for Bessell (`U`, `B`, `V`, `R`, `I`) and Gaia (`GAIA-G`, `GAIA-BP`, `GAIA-RP`), plus AB pivot-wavelength zero-points for ZTF (`ZTF-g`, `ZTF-r`, `ZTF-i`)
* Log-space weighted-mean constant scaling (default, ideal for $V$ and/or ZTF-$r$) with optional `mode="linear"` tilt fitting across multi-band photometry
* Automatic fallback to relative `counts/s` (`CALMODE = "RELATIVE"`) when no usable photometry is provided

### Reduction Logging & Diagnostic Plots

* `report_logger.py` (`start_report`, `stop_report`, `log_report`) mirrors terminal and Jupyter Notebook output live to `report.txt` with UTC timestamps
* Diagnostic plots across `flat.py`, `spectrum_extractor.py`, `wavelength_calibrator.py`, and `flux_calibrator.py` automatically save PNG figures (`dpi=150`, `bbox_inches="tight"`) to `plots/` (configurable via `plot_dir`)
* Filenames are automatically tagged by grism or `plot_prefix` (e.g., `gr7_master_flat.png`, `gr8_arc_xcorr.png`, `gr8_wavecal_spectrum.png`, `gr7_instrument_response.png`, `gr8_response_corrected.png`, `gr8_flux_calibrated.png`) so combined Grism 7 and Grism 8 reductions in the same directory never overwrite earlier plots

---

## Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/MeArpanGhosh/spectrotools.git
cd spectrotools
pip install -e .
```

Or install the core dependencies directly:

```bash
pip install numpy scipy matplotlib astropy ccdproc astroscrappy
```

Optional (for running the example notebook):

```bash
pip install jupyter
```

---

## Package Structure

```text
spectrotools_repo/
│
├── spectrotools/
│   ├── __init__.py
│   ├── bias.py
│   ├── cosmic.py
│   ├── flat.py
│   ├── spectrum_extractor.py
│   ├── wavelength_calibrator.py
│   ├── flux_calibrator.py
│   ├── output_saver.py
│   └── report_logger.py
├── calibration/
│   ├── fearlamp_reference.json
│   ├── fenelamp_reference.json
│   ├── master_FeAr_reference_arc_profile.npy
│   └── master_FeNe_reference_arc_profile.npy
├── calspec/
│   ├── feige34_stis_006.fits
│   ├── feige110_stisnic_008.fits
│   └── iao_extinction.dat
├── Example/
│   ├── Example-WorkBook_spectrotools.ipynb
│   └── example-notebook-v2.ipynb
├── scripts/
│   └── verify_flux_calibrator.py
├── pyproject.toml
├── setup.py
└── README.md
```

---

## Workflow

See [Example/example-notebook-v2.ipynb](Example/example-notebook-v2.ipynb) for a complete working pipeline reducing both Grism 7 and Grism 8 target and standard-star observations.

### 0. Start Reduction Logging (Optional)

```python
from spectrotools import report_logger as rlog

rlog.start_report("report.txt", overwrite=True, title="HFOSC Reduction Report")
```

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

### 4. Optional Halogen Flat-Fielding

```python
from spectrotools import flat

master_flat = flat.make_master_flat(
    flat_files=flat_files,   # Pass None or [] to skip
    master_bias=master_bias,
    poly_deg=9,
    plot=True,
)

science_flat = flat.apply_flat(
    science_clean,
    master_flat,
    output_file="science_flat_corr.fits",
)
```

### 5. Extract Spectrum

```python
from spectrotools import spectrum_extractor

result = spectrum_extractor.extract_spectrum(
    science_flat,
    arc_image,
    aperture=10
)
spectrum_extractor.plot_extracted_arrays(result)
```

Returned dictionary keys include:

```python
{
    "flux",
    "error",
    "sky",
    "arc",
    "trace"
}
```

### 6. Wavelength Calibration

Grism 7 (`FeAr`) and Grism 8 (`FeNe`) reference solutions are resolved automatically:

```python
from spectrotools import wavelength_calibrator

calibrated = wavelength_calibrator.run_wavelength_calibration(
    night_flux_dict=result,
    grism=7,   # or grism=8
    plot=True
)
```

Custom arc references can still be passed explicitly via `json_ref_path` and `ref_arc_flux_path`.

### 7. Save Wavelength-Calibrated 1D Spectrum

```python
from spectrotools import output_saver

output_saver.save_calibrated_spectrum(
    calibrated,
    "science.fits"
)
```

### 8. Instrument Response & Flux Calibration

```python
from spectrotools import flux_calibrator as fc

# 1. Build instrument response from a standard star (e.g. Feige 34)
resp = fc.build_instrument_response(
    std_input="std_wavecalibrated.fits",
    grism=None,          # Auto-detects Grism 7 or 8 from FITS header
    plot=True,
    interactive=False,
)

# 2. Apply atmospheric extinction and instrument response correction
respc = fc.apply_response_correction(
    sci_input="science_wavecalibrated.fits",
    resp_dict=resp,
    plot=True,
    interactive=False,
)

# 3. Scale to absolute flux with photometry, or pass None for relative counts/s
final = fc.finalize_flux_calibration(
    respc_result=respc,
    photometry={"V": (15.82, 0.03), "ZTF-r": (15.10, 0.02)},
    mode="constant",     # "constant" (default) or "linear"
    plot=True,
    interactive=False,
)

# 4. Save final flux-calibrated (or response-corrected) FITS spectrum
suffix = "_fluxcal" if final["absolute_calibration"] else "_respc"
fc.save_flux_calibrated_spectrum(final, output_file=f"science{suffix}.fits")
```

### 9. Stop Reduction Logging

```python
rlog.stop_report()
```

---

## Output FITS Format

Extension 1 (`SPECTRUM`) contains:

| Column     | Description                                                |
| ---------- | ---------------------------------------------------------- |
| WAVELENGTH | Wavelength array (Å)                                       |
| FLUX       | Extracted or flux-calibrated source flux                   |
| FLUX_ERROR | Propagated uncertainty                                     |
| SKY        | Extracted sky background                                   |
| INST_RESP  | Fitted instrument response curve (flux-calibrated products) |
| QUALITY    | Pixel quality flag (`0 = good`, `1 = NaN/uncalibrated`)    |

Calibration provenance keywords recorded in the Primary FITS header:

| Keyword    | Description                                                     |
| ---------- | --------------------------------------------------------------- |
| `FLATCOR`  | `T` if halogen flat-fielding was applied                        |
| `CALMODE`  | Calibration mode (`ABSOLUTE` or `RELATIVE`)                     |
| `AIRMUSED` | Airmass used for atmospheric extinction correction              |
| `AMSOURCE` | Origin of airmass (`HEADER`, `ESTIMATED`, or `USER`)            |
| `PHOTBAND` | Comma-separated photometric band(s) used for absolute scaling   |
| `PHOTMAGS` | Comma-separated magnitudes used for scaling                     |
| `PHOTSCAL` | Applied photometric scaling mode (`constant` or `linear`)       |
| `PHOTERR`  | Fractional photometric zero-point uncertainty (constant mode)   |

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

A polynomial wavelength solution is fitted from user-supplied or built-in arc-line identifications. Instrument flexure is corrected using cross-correlation of nightly arc spectra against a reference arc template.

### Atmospheric Extinction & Flux Calibration

Spectra are corrected for atmospheric extinction using the IAO Hanle extinction curve and either header airmasses or Pickering (2002) exposure-averaged estimates. Standard-star spectra are divided by a resolution-matched CALSPEC model (`R = 1200`), smoothed outside telluric bands, and scaled optionally to broadband photometry using Vega (Bessell/Gaia) or AB (ZTF) zero-points.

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

> Ghosh, A. et al. SpectroTools: A Python Toolkit for HFOSC Spectroscopic Reduction and Calibration (Version 2.0).

In addition, please cite:

> Horne, K. 1986, PASP, 98, 609

for the optimal extraction methodology.

---

## Contributing

Bug reports, feature requests, and pull requests are welcome.

Suggested future developments:

* Batch reduction mode
* GUI interface

---

## License

MIT License

Copyright (c) 2026 Arpan Ghosh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files to deal in the Software without restriction.
