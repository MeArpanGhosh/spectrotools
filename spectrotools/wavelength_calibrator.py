from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags

from .report_logger import resolve_plot_prefix, save_diagnostic_plot


# =============================================================================
# DEFAULT ARC CALIBRATION REFERENCES (HFOSC)
# =============================================================================
CALDIR = Path(__file__).resolve().parent.parent / "calibration"

DEFAULT_ARC_CALIBRATION = {
    7: {
        "json_file": CALDIR / "fearlamp_reference.json",
        "arc_file":  CALDIR / "master_FeAr_reference_arc_profile.npy",
    },
    8: {
        "json_file": CALDIR / "fenelamp_reference.json",
        "arc_file":  CALDIR / "master_FeNe_reference_arc_profile.npy",
    },
}


def get_arc_calibration_files(grism=8, json_ref_path=None, ref_arc_flux_path=None):
    """Resolve (json_ref_path, ref_arc_flux_path) for a grism, with optional overrides."""
    if json_ref_path is not None and ref_arc_flux_path is not None:
        return Path(json_ref_path), Path(ref_arc_flux_path)

    grism = int(grism)
    if grism not in DEFAULT_ARC_CALIBRATION:
        raise ValueError(
            f"No default arc calibration for grism {grism}. "
            f"Supported: {list(DEFAULT_ARC_CALIBRATION.keys())}, "
            "or pass json_ref_path and ref_arc_flux_path explicitly."
        )

    defaults = DEFAULT_ARC_CALIBRATION[grism]
    resolved_json = Path(json_ref_path) if json_ref_path is not None else defaults["json_file"]
    resolved_arc = Path(ref_arc_flux_path) if ref_arc_flux_path is not None else defaults["arc_file"]
    return resolved_json, resolved_arc


def calculate_nightly_shift(ref_arc_flux, night_arc_flux, plot=False,
                            grism=None, plot_dir="plots", plot_prefix=None):
    """
    Cross-correlates tonight's arc with the reference arc to find the pixel shift.
    A positive shift means the night arc is shifted to the right of the reference.
    """
    ref_norm = (ref_arc_flux - np.mean(ref_arc_flux)) / np.std(ref_arc_flux)
    night_norm = (night_arc_flux - np.mean(night_arc_flux)) / np.std(night_arc_flux)

    correlation = correlate(night_norm, ref_norm, mode="same")
    lags = correlation_lags(len(night_norm), len(ref_norm), mode="same")

    best_lag_idx = np.argmax(correlation)
    pixel_shift = lags[best_lag_idx]

    if plot:
        fig = plt.figure(figsize=(10, 4))
        plt.plot(lags, correlation, color="black", label="Cross-correlation")
        plt.axvline(pixel_shift, color="red", ls="--", label=f"Peak Shift: {pixel_shift} pix")
        plt.title("Arc Lamp Cross-Correlation")
        plt.xlabel("Pixel Lag")
        plt.ylabel("Correlation Strength")
        plt.legend()
        prefix = resolve_plot_prefix(grism=grism, plot_prefix=plot_prefix)
        save_diagnostic_plot(fig, "arc_xcorr", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    return pixel_shift


def load_wavelength_reference(file_path, order=3):
    """
    Loads pixel-to-wavelength pairs from a JSON map and fits a polynomial reference solution.
    """
    with open(file_path, "r") as f:
        ref_data = json.load(f)

    pixels = np.array(ref_data["pixels"])
    wavelengths = np.array(ref_data["wavelength"])

    print(f"Successfully loaded {len(pixels)} calibration lines.")

    coeffs = np.polyfit(pixels, wavelengths, order)
    poly = np.poly1d(coeffs)
    residual = wavelengths - poly(pixels)
    rms = np.sqrt(np.mean(residual**2))
    print(f"Wavelength RMS residual: {rms:.4f} Å")

    return coeffs


def calibrate_wavelengths(pixel_array, ref_trace_poly, pixel_shift):
    """
    Generates the updated wavelength array accounting for the nightly flexure shift.
    """
    if isinstance(ref_trace_poly, np.ndarray):
        ref_trace_poly = np.poly1d(ref_trace_poly)

    corrected_pixels = pixel_array - pixel_shift
    wave_solution = ref_trace_poly(corrected_pixels)
    dispersion = np.gradient(wave_solution, pixel_array)

    print("\nWavelength Calibration Solution")
    print("-" * 50)
    print(f"Pixel range       : {pixel_array[0]} - {pixel_array[-1]}")
    print(f"Wavelength range  : {wave_solution[0]:.2f} - {wave_solution[-1]:.2f} Angstrom")
    print(f"Mean dispersion   : {np.mean(dispersion):.4f} Angstrom/pixel")
    print(f"Minimum dispersion: {np.min(dispersion):.4f} Angstrom/pixel")
    print(f"Maximum dispersion: {np.max(dispersion):.4f} Angstrom/pixel")
    print("-" * 50)

    return wave_solution


def run_wavelength_calibration(
    night_flux_dict,
    grism=8,
    json_ref_path=None,
    ref_arc_flux_path=None,
    plot=True,
    plot_dir="plots",
    plot_prefix=None,
):
    """
    Master workflow function. Resolves Grism 7 (FeAr) or Grism 8 (FeNe) reference
    files automatically unless custom paths are passed explicitly.
    """
    print("--- Running Nightly Wavelength Calibration ---")

    json_path, arc_path = get_arc_calibration_files(
        grism=grism,
        json_ref_path=json_ref_path,
        ref_arc_flux_path=ref_arc_flux_path,
    )
    print(f"Using Grism {grism} reference JSON: {json_path.name}")
    print(f"Using Grism {grism} reference arc : {arc_path.name}")

    # 1. Load reference solution
    ref_poly = load_wavelength_reference(json_path)

    # 2. Load template reference 1D arc spectrum
    if arc_path is not None and arc_path.exists():
        ref_arc_flux = np.load(arc_path)
    else:
        print("Warning: Reference arc profile not found. Assuming zero initial shift.")
        ref_arc_flux = night_flux_dict["arc"]

    # 3. Extract the 1D night arrays
    night_arc_flux = night_flux_dict["arc"]
    science_flux = night_flux_dict["flux"]
    science_err = night_flux_dict["error"]
    sky = night_flux_dict["sky"]

    eff_prefix = plot_prefix if plot_prefix is not None else night_flux_dict.get("plot_prefix")
    prefix = resolve_plot_prefix(grism=grism, plot_prefix=eff_prefix)

    # 4. Calculate the flexure/instrumental shift
    pixel_shift = calculate_nightly_shift(
        ref_arc_flux, night_arc_flux, plot=plot,
        grism=grism, plot_dir=plot_dir, plot_prefix=prefix,
    )
    print(f"Calculated instrumental flexure shift: {pixel_shift:+.2f} pixels")

    # 5. Generate wavelength vector
    pixels = np.arange(len(science_flux))
    wavelengths = calibrate_wavelengths(pixels, ref_poly, pixel_shift)

    print(f"Wavelength solution generated. Range: {wavelengths[0]:.2f}Å to {wavelengths[-1]:.2f}Å")

    # 6. Plot the calibrated science spectrum
    if plot:
        fig = plt.figure(figsize=(12, 5))
        plt.plot(wavelengths, science_flux, color="navy", lw=1.5, label="Calibrated Science")
        plt.fill_between(
            wavelengths,
            science_flux - science_err,
            science_flux + science_err,
            color="gray",
            alpha=0.3,
        )
        plt.xlabel(r"Wavelength ($\AA$)")
        plt.ylabel("Flux (Counts)")
        plt.title("Final Wavelength Calibrated Spectrum")
        plt.legend()
        save_diagnostic_plot(fig, "wavecal_spectrum", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    return {
        "wavelength": wavelengths,
        "flux": science_flux,
        "error": science_err,
        "sky": sky,
    }
