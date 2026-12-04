import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from astropy.io import fits
from scipy.ndimage import median_filter, gaussian_filter1d

from .report_logger import extract_grism_number, resolve_plot_prefix, save_diagnostic_plot


def _extract_header(image):
    """Return FITS header/meta from a CCDData-like object, if available."""
    hdr = getattr(image, "header", None)
    if hdr is None:
        hdr = getattr(image, "meta", None)
    return hdr


def _unwrap_data_and_header(image):
    """Extract (array, FITS header/meta) from CCDData-like objects or raw ndarrays."""
    hdr = _extract_header(image)
    if not isinstance(image, np.ndarray) and hasattr(image, "data"):
        image = image.data
    return np.asarray(image), hdr


def find_trace(image, order=3, plot=True, plot_dir="plots", plot_prefix=None, grism=None):
    """
    Determine spectrum curvature by tracking peak centroids along the dispersion axis.
    Fits: row = polynomial(column)
    """
    image, img_hdr = _unwrap_data_and_header(image)
    nrow, ncol = image.shape

    # 1. Locate the true stellar target footprint globally across the frame
    profile = np.ma.median(image, axis=1)
    global_center = np.argmax(profile)
    
    # Establish a search boundary window to insulate from noise / edge artifacts
    search_window = 20
    
    x = []
    y = []

    # FIX: Step size should be calculated relative to the DISPERSION axis (ncol)
    step = max(20, ncol // 20)

    for col in range(0, ncol, step):
        row_start = max(0, global_center - search_window)
        row_end = min(nrow, global_center + search_window)
        
        cut = image[row_start:row_end, col]
        if len(cut) == 0:
            continue
            
        peak = np.argmax(cut)
        absolute_peak = row_start + peak

        x.append(col)
        y.append(absolute_peak)

    x = np.asarray(x)
    y = np.asarray(y)

    # Clean outlier sampling tracking spikes
    y_med = median_filter(y, size=13)
    good = np.abs(y - y_med) < 5

    if np.sum(good) < (order + 1):
        raise RuntimeError("Could not find enough clean tracking points to fit trace curve.")

    coeff = np.polyfit(x[good], y[good], order)
    trace = np.poly1d(coeff)
    
    
    if plot:
        fig = plt.figure(figsize=(10, 12))
        plt.imshow(image, cmap="gray", aspect="auto", origin="upper")
        x_fit = np.linspace(0, ncol - 1, ncol)
        plt.plot(x_fit, trace(x_fit), color="cyan", lw=2, label=f"Polynomial Trace Fit (Order {order})")
        plt.scatter(x,y,color="red",zorder=3,label="All Sampled Peaks",marker="+")
        plt.scatter(x[good], y[good], color="lime", marker="o", label="Valid Centroids")
        plt.scatter(x[~good], y[~good], color="pink", zorder=3, label="Rejected Centroids", marker="x")
        plt.title("Spectrum Trace Map")
        plt.xlabel("Dispersion Axis (Columns / Pixels)")
        plt.ylabel("Spatial Axis (Rows / Pixels)")
        plt.legend(loc="upper right")
        prefix = resolve_plot_prefix(grism=grism, header=img_hdr, plot_prefix=plot_prefix)
        save_diagnostic_plot(fig, "trace_map", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    return trace

def estimate_variance(data_sub, sky_level, gain, read_noise, dark_current=0.0, exptime=1.0):
    """Calculates physical noise variance (ADU^2) with proper sky noise propagation."""
    raw_counts = np.maximum(data_sub + sky_level, 0.0)
    
    variance = (raw_counts * gain + read_noise**2 + (dark_current * exptime)) / (gain**2)
    return variance 

def build_spatial_profile(image_sub, trace, sky_per_pixel, aperture=8, gain=1.8, 
                          read_noise=6.3, dark_current=0.0, exptime=1.0, sample_step=30):
    """
    Builds a robust, empirical 1D master spatial profile template using the 
    pre-subtracted 2D frame on a unified relative grid.
    """
    nrow, ncol = image_sub.shape
    sampled_profiles = []
    sampled_cols = []
    
    relative_grid = np.linspace(-aperture, aperture, 2 * aperture + 1)
    
    print("--- Building empirical Horne spatial profile template ---")
    for col in range(0, ncol, sample_step):
        center = trace(col)
        y1 = max(0, int(np.floor(center - aperture)))
        y2 = min(nrow, int(np.ceil(center + aperture + 1)))
        
        data_slice = image_sub[y1:y2, col]
        if len(data_slice) < 5:
            continue
            
        variance = estimate_variance(
            data_sub=data_slice, sky_level=sky_per_pixel[col], 
            gain=gain, read_noise=read_noise, dark_current=dark_current, exptime=exptime
        )
        
        snr = np.sum(data_slice) / np.sqrt(np.sum(variance))
        if snr < 7.0: 
            continue
            
        data_clean = np.maximum(data_slice, 0.0)
        if np.sum(data_clean) == 0:
            continue
            
        pixel_indices = np.arange(y1, y2)
        fractional_offsets = pixel_indices - center
        
        aligned_profile = np.interp(relative_grid, fractional_offsets, data_clean, left=0.0, right=0.0)
        
        if np.sum(aligned_profile) > 0:
            aligned_profile /= np.sum(aligned_profile)
            sampled_profiles.append(aligned_profile)
            sampled_cols.append(col)

    if len(sampled_profiles) < 3:
        print("WARNING: Low S/N continuum. Generating flat boxcar profile fallback.")
        mean_profile = np.ones_like(relative_grid) / len(relative_grid)
    else:
        profile_matrix = np.array(sampled_profiles)
        mean_profile = np.median(profile_matrix, axis=0)
        mean_profile = gaussian_filter1d(mean_profile, sigma=0.5)
        mean_profile /= np.sum(mean_profile)
        
    return mean_profile, relative_grid

def extract_sky_background(image, trace, aperture=8, sky_gap=15, sky_width=8):
    """Measures 1D per-pixel background level parallel to the spatial trace curve."""
    nrow, ncol = image.shape
    sky_per_pixel = np.zeros(ncol)
    
    for col in range(ncol):
        center = trace(col)
        
        l1 = max(0, int(np.floor(center - aperture - sky_gap - sky_width)))
        l2 = max(0, int(np.ceil(center - aperture - sky_gap)))
        r1 = min(nrow, int(np.floor(center + aperture + sky_gap)))
        r2 = min(nrow, int(np.ceil(center + aperture + sky_gap + sky_width)))
        
        sky_pixels = list(image[l1:l2, col]) + list(image[r1:r2, col])
        
        if len(sky_pixels) > 0:
            sky_per_pixel[col] = np.median(sky_pixels)
        else:
            sky_per_pixel[col] = 0.0
            
    return sky_per_pixel

def plot_spatial_profile(image, trace, width=40, aperture=8, sky_gap=20, sky_width=8,
                         plot_dir="plots", plot_prefix=None, grism=None):
    """Plots the empirical cross-dispersion spatial profile with background window indicators."""
    image, img_hdr = _unwrap_data_and_header(image)
    nrow, ncol = image.shape
    profiles = []
    
    # Define relative alignment grid for diagnostics
    relative_x = np.linspace(-width, width, 2 * width + 1)

    for col in range(ncol):
        center = trace(col)
        y1 = int(np.floor(center - width))
        y2 = int(np.ceil(center + width + 1))
        
        # FIX: Protect bounds using max/min clipping instead of throwing out columns entirely
        y1_clip = max(0, y1)
        y2_clip = min(nrow, y2)
        
        cut = image[y1_clip:y2_clip, col]
        if len(cut) < 5:
            continue
            
        pixel_offsets = np.arange(y1_clip, y2_clip) - center
        aligned = np.interp(relative_x, pixel_offsets, cut, left=0.0, right=0.0)
        profiles.append(aligned)

    if len(profiles) == 0:
        raise RuntimeError("No valid spatial profiles found. Check trace tracking parameters.")
        
    mean_profile = np.mean(profiles, axis=0)
    
    fig = plt.figure(figsize=(10, 6))
    plt.plot(relative_x, mean_profile, color='magenta', lw=2, label='Spatial Profile')
    
    # Draw tracking boundaries
    plt.axvspan(-aperture, aperture, alpha=0.15, color='beige', label='Science Aperture')
    plt.axvspan(-aperture - sky_gap - sky_width, -aperture - sky_gap, alpha=0.15, color='orange', label='Sky Windows')
    plt.axvspan(aperture + sky_gap, aperture + sky_gap + sky_width, alpha=0.15, color='orange')
    
    plt.axvline(-aperture, color='cyan', ls='--')
    plt.axvline(aperture, color='cyan', ls='--')
    
    plt.xlabel("Offset from Trace Center (Pixels)")
    plt.ylabel("Average Intensity (Counts)")
    plt.title("Spatial Light Distribution Profile Blueprint")
    plt.legend()
    prefix = resolve_plot_prefix(grism=grism, header=img_hdr, plot_prefix=plot_prefix)
    save_diagnostic_plot(fig, "spatial_profile", plot_dir=plot_dir, prefix=prefix)
    plt.show(block=False)
    plt.pause(3)

def optimal_extract(image, trace, aperture=8, gain=1.8, read_noise=6.3, 
                    dark_current=0.0, exptime=1.0, sky_per_pixel=None,
                    precomputed_profile=None):
    """Genuine Horne 1986 optimal extraction module engine."""
    nrow, ncol = image.shape
    flux = np.zeros(ncol)
    error = np.zeros(ncol)
    
    if sky_per_pixel is None:
        sky_per_pixel = np.zeros(ncol)
        
    image_subtracted = image.copy()
    image_subtracted = image - sky_per_pixel[np.newaxis,:]
        
    if precomputed_profile is not None:
        master_profile, relative_grid = precomputed_profile
    else:
        master_profile, relative_grid = build_spatial_profile(
            image_subtracted, trace, sky_per_pixel, aperture, gain, read_noise, dark_current, exptime
        )
        
    for col in range(ncol):
        center = trace(col)
        y1 = max(0, int(np.floor(center - aperture)))
        y2 = min(nrow, int(np.ceil(center + aperture + 1)))
        
        data_slice = image_subtracted[y1:y2, col]
        if len(data_slice) == 0:
            continue
            
        variance = estimate_variance(data_slice, sky_per_pixel[col], gain, read_noise, dark_current, exptime)
        
        pixel_indices = np.arange(y1, y2)
        fractional_offsets = pixel_indices - center
        P = np.interp(fractional_offsets, relative_grid, master_profile, left=0.0, right=0.0)
        
        p_sum = np.sum(P)
        if p_sum > 0:
            P /= p_sum
        else:
            P = np.ones_like(data_slice) / len(data_slice)
            
        denom = np.sum(P**2 / variance)
        if denom > 0:
            flux[col] = np.sum(P * data_slice / variance) / denom
            error[col] = np.sqrt(1.0 / denom)
        else:
            flux[col] = 0.0
            error[col] = 0.0
            
    return {
        "flux": flux, 
        "error": error, 
        "profile": master_profile, 
        "relative_grid": relative_grid
    }

def extract_spectrum(image, arc_image, aperture=8, gain=1.8, read_noise=6.3,
                     plot=True, plot_dir="plots", plot_prefix=None, grism=None):
    """Master high-level execution endpoint packaging routine."""
    image, img_hdr = _unwrap_data_and_header(image)
    arc_image, arc_hdr = _unwrap_data_and_header(arc_image)

    resolved_grism = grism
    if resolved_grism is None:
        resolved_grism = extract_grism_number(img_hdr) or extract_grism_number(arc_hdr)
    prefix = resolve_plot_prefix(
        grism=resolved_grism, header=img_hdr, plot_prefix=plot_prefix, extra_headers=[arc_hdr]
    )

    print("Tracing science spectrum...")
    trace = find_trace(
        image, order=3, plot=plot, plot_dir=plot_dir,
        plot_prefix=prefix, grism=resolved_grism,
    )
    
    # Structural diagnostic evaluation plot call
    if plot:
        plot_spatial_profile(
            image, trace, width=40, aperture=aperture, sky_gap=15, sky_width=8,
            plot_dir=plot_dir, plot_prefix=prefix, grism=resolved_grism,
        )

    print("Extracting sky...")
    sky = extract_sky_background(image, trace, aperture=aperture, sky_gap=15, sky_width=8)
    
    print("Executing optimal extraction on target...")
    sci_results = optimal_extract(
        image, trace, aperture=aperture, gain=gain, read_noise=read_noise, sky_per_pixel=sky
    )
    
    print("Extracting arc lamp using shared spatial footprint (IRAF mode)...")
    arc_results = optimal_extract(
        arc_image, trace, aperture=aperture, gain=gain, read_noise=read_noise,
        sky_per_pixel=None, precomputed_profile=(sci_results["profile"], sci_results["relative_grid"])
    )
    
    return {
        "flux": sci_results["flux"],
        "error": sci_results["error"],
        "sky": sky,
        "arc": arc_results["flux"],
        "trace": trace,
        "grism": resolved_grism,
        "header": img_hdr,
        "plot_prefix": plot_prefix,
    }

def plot_extracted_arrays(extract_dict, plot_dir="plots", plot_prefix=None, grism=None):
    """Plots extracted elements for processing diagnostics verification."""
    flux = extract_dict["flux"]
    sky = extract_dict["sky"]
    error = extract_dict["error"]
    arc = extract_dict["arc"]

    pixel = np.arange(len(flux))
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    ax[0].plot(pixel, flux, color='navy', label='Science Flux')
    ax[0].set_ylabel("Flux")
    ax[0].set_title("Sky-subtracted Extracted Science Spectrum")
    ax[0].legend(loc='upper right')

    ax[1].plot(pixel, sky, color='orange', label='Sky Background')
    ax[1].set_ylabel("Sky")
    ax[1].legend(loc='upper right')

    ax[2].plot(pixel, error, color='red', label='Flux Error')
    ax[2].set_ylabel("Error")
    ax[2].legend(loc='upper right')

    ax[3].plot(pixel, arc, color='darkgreen', label='Arc Lamp Flux')
    ax[3].set_ylabel("Arc Intensity")
    ax[3].set_xlabel("Pixel Coordinate (Dispersion Axis)")
    ax[3].legend(loc='upper right')

    plt.tight_layout()
    eff_grism = grism if grism is not None else extract_dict.get("grism")
    eff_prefix = plot_prefix if plot_prefix is not None else extract_dict.get("plot_prefix")
    prefix = resolve_plot_prefix(
        grism=eff_grism, header=extract_dict.get("header"), plot_prefix=eff_prefix
    )
    save_diagnostic_plot(fig, "extracted_spectrum", plot_dir=plot_dir, prefix=prefix)
    plt.show(block=False)
    plt.pause(3)
