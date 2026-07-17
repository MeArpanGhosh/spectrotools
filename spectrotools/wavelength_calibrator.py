from scipy.signal import correlate, correlation_lags
import json
import numpy as np
import matplotlib.pyplot as plt

def calculate_nightly_shift(ref_arc_flux, night_arc_flux, plot=False):
    """
    Cross-correlates tonight's arc with the reference arc to find the pixel shift.
    A positive shift means the night arc is shifted to the right of the reference.
    """
    # Normalize profiles to prevent extreme values during correlation
    ref_norm = (ref_arc_flux - np.mean(ref_arc_flux)) / np.std(ref_arc_flux)
    night_norm = (night_arc_flux - np.mean(night_arc_flux)) / np.std(night_arc_flux)
    
    # Compute cross-correlation
    correlation = correlate(night_norm, ref_norm, mode='same')
    lags = correlation_lags(len(night_norm), len(ref_norm), mode='same')
    
    # Find the peak index
    best_lag_idx = np.argmax(correlation)
    pixel_shift = lags[best_lag_idx]
    
    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(lags, correlation, color='black', label='Cross-correlation')
        plt.axvline(pixel_shift, color='red', ls='--', label=f'Peak Shift: {pixel_shift} pix')
        plt.title("Arc Lamp Cross-Correlation")
        plt.xlabel("Pixel Lag")
        plt.ylabel("Correlation Strength")
        plt.legend()
        plt.show()
        
    return pixel_shift
    
    
def load_wavelength_reference(file_path, order=3):
    """
    Loads pixel-to-wavelength pairs from either a JSON map, 
    and fits an on-the-fly polynomial reference solution.
    
    Parameters:
    -----------
    file_path : str
        Path to your JSON map.
    order : int
        The polynomial order for the mapping (default is 3, a standard cubic fit).
    """
    with open(file_path, 'r') as f:
         ref_data = json.load(f)

    # Expects structure: {"pixels": [362.31, 559.97, ...], "wavelength": [8780.19, 8495.35, ...]}
    pixels = ref_data["pixels"]
    wavelengths = ref_data["wavelength"]
        
    # Convert lists to arrays
    pixels = np.array(pixels)
    wavelengths = np.array(wavelengths)
    
    print(f"Successfully loaded {len(pixels)} calibration lines.")
    
    # Perform a dynamic polynomial fit across the reference lines

    coeffs = np.polyfit(pixels, wavelengths, order)

    poly = np.poly1d(coeffs)
    fit_wave = poly(pixels)
    residual = wavelengths - fit_wave
    rms = np.sqrt(np.mean(residual**2))
    print(f"Wavelength RMS residual: {rms:.4f} Å")
    
    return coeffs
    
def calibrate_wavelengths(pixel_array, ref_trace_poly, pixel_shift):
    """
    Generates the updated wavelength array.
    
    Because the night arc shifted by `pixel_shift` relative to the reference,
    a feature at pixel X tonight corresponds to the physical feature that used 
    to be at (X - pixel_shift) on the reference frame.
    """
    if isinstance(ref_trace_poly, np.ndarray):
        ref_trace_poly = np.poly1d(ref_trace_poly)
    corrected_pixels = pixel_array - pixel_shift
    wave_solution = ref_trace_poly(corrected_pixels)

    # -----------------------------------------
    # Estimate dispersion solution
    # -----------------------------------------

    dispersion = np.gradient(wave_solution,pixel_array)


    print("\nWavelength Calibration Solution")
    print("-"*50)

    print(f"Pixel range       : {pixel_array[0]} - {pixel_array[-1]}")

    print(f"Wavelength range  : " f"{wave_solution[0]:.2f} - {wave_solution[-1]:.2f} Angstrom")

    print(f"Mean dispersion   : " f"{np.mean(dispersion):.4f} Angstrom/pixel" )

    print(f"Minimum dispersion: " f"{np.min(dispersion):.4f} Angstrom/pixel")

    print(f"Maximum dispersion: " f"{np.max(dispersion):.4f} Angstrom/pixel")

    print("-"*50)
    
    return wave_solution
    
    
def run_wavelength_calibration(night_flux_dict, json_ref_path, ref_arc_flux_path=None, plot=True):
    """
    Master workflow function.
    """
    print("--- Running Nightly Wavelength Calibration ---")
    
    # 1. Load reference solution
    ref_poly = load_wavelength_reference(json_ref_path)
    
    # 2. Load or generate the template reference 1D arc spectrum
    # (For a true production pipeline, save a 1D numpy array of your master arc profile)
    if ref_arc_flux_path:
        ref_arc_flux = np.load(ref_arc_flux_path)
        
        
    else:
        # Mocking a zero-shift template for demonstration if no file provided
        print("Warning: No reference arc profile provided. Assuming zero initial shift.")
        ref_arc_flux = night_flux_dict["arc"] 
        
    # 3. Extract the 1D night arc array from your previous step
    night_arc_flux = night_flux_dict["arc"]
    science_flux = night_flux_dict["flux"]
    science_err = night_flux_dict["error"]
    sky = night_flux_dict["sky"]
    
    # 4. Calculate the flexure/instrumental shift
    pixel_shift = calculate_nightly_shift(ref_arc_flux, night_arc_flux, plot=plot)
    print(f"Calculated instrumental flexure shift: {pixel_shift:+.2f} pixels")
    
    # 5. Generate wavelength vector matching the column/pixel length
    npix = len(science_flux)
    pixels = np.arange(npix)
    wavelengths = calibrate_wavelengths(pixels, ref_poly, pixel_shift)
    
    print(f"Wavelength solution generated. Range: {wavelengths[0]:.2f}Å to {wavelengths[-1]:.2f}Å")
    
    # 6. Plot the calibrated science spectrum
    if plot:
        plt.figure(figsize=(12, 5))
        plt.plot(wavelengths, science_flux, color='navy', lw=1.5, label='Calibrated Science')
        plt.fill_between(wavelengths, science_flux - science_err, science_flux + science_err, color='gray', alpha=0.3)
        plt.xlabel("Wavelength ($\AA$)")
        plt.ylabel("Flux (Counts)")
        plt.title("Final Calibrated Spectrum")
        plt.legend()
        plt.show()
        
    return {
        "wavelength": wavelengths,
        "flux": science_flux,
        "error": science_err,
        "sky": sky       
    }            
