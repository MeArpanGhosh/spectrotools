"""
Optional spectroscopic flat-fielding module (halogen lamp response normalization).

Recommended pipeline order
--------------------------
    bias -> cosmic-ray rejection -> flat-fielding -> spectrum extraction

Running flat-fielding *after* LA-Cosmic preserves the raw bias-subtracted ADU
gain/read-noise variance model assumed by cosmic-ray rejection. Because the
normalized flat is centered around 1.0, Horne's (1986) optimal extraction
variance model remains accurate afterward.

Conventions
-----------
- Dispersion is assumed to run along **columns (axis 1)** and the spatial slit
  direction along **rows (axis 0)**, matching ``spectrotools.spectrum_extractor``.
- By default, ``normalize_illumination=True`` removes the smooth spatial
  illumination gradient of the internal halogen lamp along the slit so it is
  not imprinted onto sky-subtraction windows.
- If ``flat_files`` or ``master_flat`` is ``None``/empty, both functions act as
  safe no-ops so flat-fielding remains completely optional.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import LSQUnivariateSpline
from astropy.io import fits
from astropy.nddata import CCDData
import astropy.units as u

from .report_logger import resolve_plot_prefix, save_diagnostic_plot


# Header keywords checked for compatibility between science frame and master flat
_COMPAT_HEADER_KEYS = ("GRISM", "SLIT", "CCDSUM", "BINNING")


def _to_array_and_header(frame, label="frame"):
    """Extract (2D float64 array, header, is_ccddata, unit) with strict 2D validation."""
    if isinstance(frame, (str, Path)):
        with fits.open(frame) as hdul:
            raw = hdul[0].data
            hdr = hdul[0].header.copy()
        if raw is None:
            raise ValueError(f"{label} ({frame}) has no image data in Primary HDU (data is None).")
        arr = np.asarray(raw, dtype=float)
        is_ccd, unit = False, None
    elif isinstance(frame, CCDData):
        if frame.data is None:
            raise ValueError(f"{label} CCDData has data=None.")
        arr = np.asarray(frame.data, dtype=float)
        hdr = frame.header.copy()
        is_ccd, unit = True, frame.unit
    else:
        arr = np.asarray(frame, dtype=float)
        hdr = fits.Header()
        is_ccd, unit = False, None

    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 2D image, got shape {arr.shape} ({arr.ndim}D).")
    return arr, hdr, is_ccd, unit


def _fit_dispersion_profile(cols, profile, valid_mask, fit_method="poly",
                            poly_deg=9, spline_knots=None, sigma_clip=3.0, max_iter=5):
    """Iteratively sigma-clipped polynomial or cubic-spline fit to the 1D lamp profile."""
    if fit_method not in ("poly", "spline"):
        raise ValueError(f"fit_method must be 'poly' or 'spline', got {fit_method!r}.")

    fit_mask = valid_mask.copy()
    smooth = np.full_like(profile, np.nan, dtype=float)

    for _ in range(max(1, int(max_iter))):
        n_pts = int(np.sum(fit_mask))
        if fit_method == "poly":
            if n_pts <= poly_deg:
                raise ValueError(
                    f"Insufficient valid dispersion columns ({n_pts}) for poly_deg={poly_deg}."
                )
            model = np.polynomial.Polynomial.fit(cols[fit_mask], profile[fit_mask], deg=poly_deg)
            smooth = model(cols)
        else:
            if n_pts < 6:
                raise ValueError(f"Insufficient valid dispersion columns ({n_pts}) for spline fit.")
            x_fit, y_fit = cols[fit_mask], profile[fit_mask]
            if spline_knots is None:
                # Default: ~10 interior knots evenly spaced across the valid range
                n_knots = max(3, min(12, n_pts // 150))
                knots = np.linspace(x_fit[0], x_fit[-1], n_knots + 2)[1:-1]
            else:
                knots = np.asarray(spline_knots, dtype=float)
                knots = knots[(knots > x_fit[0]) & (knots < x_fit[-1])]
            spl = LSQUnivariateSpline(x_fit, y_fit, t=knots, k=3)
            smooth = spl(cols)

        resid = profile[fit_mask] - smooth[fit_mask]
        mad = np.nanmedian(np.abs(resid - np.nanmedian(resid)))
        sigma = 1.4826 * mad
        if not np.isfinite(sigma) or sigma <= 0:
            break

        new_mask = fit_mask & (np.abs(profile - smooth) <= sigma_clip * sigma)
        if np.array_equal(new_mask, fit_mask) or np.sum(new_mask) <= max(poly_deg, 6):
            break
        fit_mask = new_mask

    return smooth, fit_mask


def make_master_flat(
    flat_files,
    master_bias=None,
    fit_method="poly",
    poly_deg=9,
    spline_knots=None,
    sigma_clip=3.0,
    max_iter=5,
    spatial_slice=None,
    normalize_illumination=True,
    min_profile_frac=0.05,
    min_flat_val=0.2,
    max_flat_val=2.0,
    saturation=65535.0,
    sat_fraction=0.9,
    output_file=None,
    plot=False,
    grism=None,
    plot_dir="plots",
    plot_prefix=None,
):
    """
    Build a response-normalized 2D spectroscopic master flat from halogen frames.

    Parameters
    ----------
    flat_files : list of str/Path/CCDData/ndarray or None
        Halogen flat frames. If None or empty, returns None (skips flat-fielding).
    master_bias : CCDData, ndarray, or str/Path, optional
        Master bias frame to subtract from each flat before combining.
    fit_method : {"poly", "spline"}, default "poly"
        1D dispersion continuum model along columns.
    poly_deg : int, default 9
        Polynomial degree when ``fit_method="poly"``.
    spline_knots : array-like, optional
        Interior knot column positions when ``fit_method="spline"``.
    sigma_clip : float, default 3.0
        Sigma-clipping threshold for iterative 1D continuum fitting.
    max_iter : int, default 5
        Maximum sigma-clipping iterations.
    spatial_slice : tuple (row_start, row_end), optional
        Row range used for frame scaling and 1D dispersion collapse. Defaults
        to the central 80% of rows.
    normalize_illumination : bool, default True
        If True, divides out the smooth spatial illumination gradient of the
        internal halogen lamp along the slit (rows) so it is not imprinted
        onto science sky-subtraction windows.
    min_profile_frac : float, default 0.05
        Columns where the 1D lamp profile falls below this fraction of its peak
        are excluded from the fit and clamped to 1.0 in the final flat.
    min_flat_val, max_flat_val : float, default (0.2, 2.0)
        Lower and upper clamping bounds for the normalized flat. Pixels outside
        this range are set to 1.0 and flagged in the bad-pixel mask.
    saturation : float, default 65535.0
        Detector full-well / saturation level in raw ADU (matching HFOSC).
    sat_fraction : float, default 0.9
        Raw pixels >= ``sat_fraction * saturation`` are masked as non-linear/
        saturated prior to bias subtraction and combining.
    output_file : str or Path, optional
        If provided, saves a 2-extension FITS file: Primary HDU = normalized
        flat (float32), Extension 1 (``BADMASK``) = boolean mask (uint8).
    plot : bool, default False
        If True, displays a 3-panel diagnostic figure (1D profile + fit,
        fractional residuals, and 2D normalized flat) and saves it as a PNG.
    grism : int or str, optional
        Grism identifier used to tag saved diagnostic plots (auto-detected from
        the ``GRISM`` FITS header keyword if omitted).
    plot_dir : str or Path or None, default "plots"
        Directory where diagnostic PNGs are saved when ``plot=True``. Set to
        ``None`` to display plots without saving.
    plot_prefix : str, optional
        Custom filename prefix overriding the auto-detected grism tag.

    Returns
    -------
    master_flat : astropy.nddata.CCDData or None
        Dimensionless 2D normalized master flat with ``header`` and boolean
        ``mask`` (True = clamped/bad pixel), or None if skipped.
    """
    if not flat_files:
        print("[Flat] No flat frames provided; skipping master flat creation.")
        return None

    if len(flat_files) < 3:
        print(
            f"[Flat] WARNING: Only {len(flat_files)} flat frame(s) provided. "
            "Median combining requires >= 3 frames for reliable cosmic-ray rejection."
        )

    bias_data = None
    if master_bias is not None:
        bias_data, _, _, _ = _to_array_and_header(master_bias, label="master_bias")

    sat_limit = float(sat_fraction) * float(saturation)
    stack = []
    ref_header = None
    ref_shape = None

    for idx, f in enumerate(flat_files):
        data, hdr, _, _ = _to_array_and_header(f, label=f"flat[{idx}]")

        if ref_shape is None:
            ref_shape = data.shape
            ref_header = hdr
            if bias_data is not None and bias_data.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch: master_bias {bias_data.shape} vs flat[0] {ref_shape}."
                )
        elif data.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch: flat[{idx}] has shape {data.shape}, expected {ref_shape}."
            )

        # 1. Check raw ADU saturation / non-linearity before bias subtraction
        sat_mask = data >= sat_limit
        n_sat = int(np.sum(sat_mask))
        if n_sat > 0:
            sat_pct = 100.0 * n_sat / data.size
            if sat_pct > 1.0:
                print(
                    f"[Flat] WARNING: flat[{idx}] has {n_sat} ({sat_pct:.2f}%) pixels "
                    f">= {sat_limit:.0f} ADU (non-linear/saturated); masking them."
                )
            data = np.where(sat_mask, np.nan, data)

        # 2. Bias subtraction
        if bias_data is not None:
            data = data - bias_data

        # 3. Determine spatial slice and scale frame by its slice median
        nrow, ncol = ref_shape
        if spatial_slice is None:
            margin = max(1, int(0.1 * nrow))
            r1, r2 = margin, nrow - margin
        else:
            r1, r2 = int(spatial_slice[0]), int(spatial_slice[1])
            if not (0 <= r1 < r2 <= nrow):
                raise ValueError(f"Invalid spatial_slice={spatial_slice} for {nrow} rows.")

        slice_med = np.nanmedian(data[r1:r2, :])
        if not np.isfinite(slice_med) or slice_med <= 0:
            raise ValueError(
                f"flat[{idx}] has non-positive or non-finite median ({slice_med}) "
                f"in spatial_slice [{r1}:{r2}]. Check exposure or bias subtraction."
            )
        stack.append(data / slice_med)

    # 4. Median-combine scaled frames
    combined = np.nanmedian(np.stack(stack, axis=0), axis=0)
    nrow, ncol = combined.shape

    # 5. Collapse along spatial axis (rows) to obtain 1D dispersion profile
    disp_profile = np.nanmedian(combined[r1:r2, :], axis=0)
    cols = np.arange(ncol, dtype=float)
    peak_val = np.nanmax(disp_profile)
    if not np.isfinite(peak_val) or peak_val <= 0:
        raise ValueError("Combined flat has no positive signal along the dispersion axis.")

    valid_cols = np.isfinite(disp_profile) & (disp_profile >= min_profile_frac * peak_val)
    if np.sum(valid_cols) < max(poly_deg + 1, 10):
        raise ValueError(
            f"Too few columns ({int(np.sum(valid_cols))}) above {min_profile_frac*100:.1f}% "
            "of peak lamp flux."
        )

    # 6. Fit smooth 1D dispersion continuum with iterative sigma-clipping
    smooth_disp, fit_mask = _fit_dispersion_profile(
        cols, disp_profile, valid_cols,
        fit_method=fit_method, poly_deg=poly_deg,
        spline_knots=spline_knots, sigma_clip=sigma_clip, max_iter=max_iter,
    )

    safe_disp = np.where(np.isfinite(smooth_disp) & (smooth_disp > 0), smooth_disp, np.nan)
    norm_flat = combined / safe_disp[np.newaxis, :]

    # 7. Optional slit-illumination normalization (removes internal lamp spatial gradient)
    if normalize_illumination:
        illum_profile = np.nanmedian(norm_flat[:, valid_cols], axis=1)
        safe_illum = np.where(np.isfinite(illum_profile) & (illum_profile > 0), illum_profile, np.nan)
        norm_flat = norm_flat / safe_illum[:, np.newaxis]

    # 8. Two-sided clamping + low-signal column masking
    bad_mask = (
        (~np.isfinite(norm_flat))
        | (norm_flat < min_flat_val)
        | (norm_flat > max_flat_val)
        | (~valid_cols[np.newaxis, :])
    )
    n_bad = int(np.sum(bad_mask))
    bad_pct = 100.0 * n_bad / norm_flat.size
    norm_flat = np.where(bad_mask, 1.0, norm_flat)

    print(
        f"[Flat] Built normalized master flat from {len(stack)} frame(s) "
        f"(method={fit_method}, illum_norm={normalize_illumination}, "
        f"median={np.median(norm_flat):.4f}, std={np.std(norm_flat[~bad_mask]):.4f}, "
        f"clamped={n_bad} px / {bad_pct:.2f}%)."
    )
    if bad_pct > 5.0:
        print(
            f"[Flat] WARNING: {bad_pct:.2f}% of pixels were clamped to 1.0. "
            "Inspect the flat diagnostic plot or adjust min_profile_frac/min_flat_val."
        )

    # 9. Diagnostic 3-panel plot (profile + fit, fractional residuals, 2D flat)
    if plot:
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [2, 1, 2]})

        axes[0].plot(cols, disp_profile, color="navy", lw=1.0, label="1D Halogen Profile")
        axes[0].plot(cols[valid_cols], smooth_disp[valid_cols], color="darkorange", lw=2.0,
                     label=f"{fit_method.capitalize()} Fit" + (f" (deg={poly_deg})" if fit_method == "poly" else ""))
        excluded = ~valid_cols
        if np.any(excluded):
            axes[0].fill_between(
                cols, 0, peak_val * 1.05, where=excluded,
                color="grey", alpha=0.25, label=f"Excluded (<{min_profile_frac*100:.0f}% peak)"
            )
        axes[0].set_ylabel("Relative Counts")
        axes[0].set_title("Spectroscopic Flat Dispersion Normalization")
        axes[0].legend(loc="upper right")

        frac_resid = np.where(valid_cols, (disp_profile / safe_disp - 1.0) * 100.0, np.nan)
        axes[1].plot(cols, frac_resid, color="teal", lw=0.8)
        axes[1].axhline(0.0, color="black", ls="--", lw=0.8)
        axes[1].set_ylabel("Residual (%)")
        axes[1].set_xlabel("Dispersion Axis (Column)")
        axes[1].set_ylim(-5, 5)

        vmin, vmax = np.percentile(norm_flat[~bad_mask], [1, 99]) if np.any(~bad_mask) else (0.8, 1.2)
        im = axes[2].imshow(norm_flat, cmap="gray", aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axes[2].set_title("Normalized 2D Master Flat (Pixel-to-Pixel + Fringing)")
        axes[2].set_xlabel("Dispersion Axis (Column)")
        axes[2].set_ylabel("Spatial Axis (Row)")
        fig.colorbar(im, ax=axes[2], fraction=0.02, pad=0.02)

        plt.tight_layout()
        prefix = resolve_plot_prefix(grism=grism, header=ref_header, plot_prefix=plot_prefix)
        save_diagnostic_plot(fig, "master_flat", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    # 10. Package header & optional FITS output
    hdr_out = ref_header.copy() if ref_header is not None else fits.Header()
    hdr_out["HISTORY"] = (
        f"Normalized master flat from {len(stack)} frames "
        f"(method={fit_method}, deg={poly_deg}, illum_norm={normalize_illumination})"
    )
    hdr_out["FLTMETH"] = (fit_method, "Flat dispersion fit method: poly or spline")
    hdr_out["FLTILUM"] = (bool(normalize_illumination), "Slit illumination gradient removed")
    hdr_out["FLTBAD"]  = (round(bad_pct, 2), "Percent of flat pixels clamped to 1.0")

    if output_file is not None:
        primary = fits.PrimaryHDU(data=norm_flat.astype(np.float32), header=hdr_out)
        mask_hdu = fits.ImageHDU(data=bad_mask.astype(np.uint8), name="BADMASK")
        fits.HDUList([primary, mask_hdu]).writeto(output_file, overwrite=True)
        print(f"[Flat] Saved master flat (+ BADMASK extension) to: {output_file}")

    return CCDData(norm_flat, header=hdr_out, mask=bad_mask, unit=u.dimensionless_unscaled)


def apply_flat(image, master_flat=None, output_file=None):
    """
    Divide a 2D bias-subtracted, cosmic-cleaned frame by a normalized master flat.
    If ``master_flat`` is None, returns ``image`` unchanged (optional step).
    """
    if master_flat is None:
        print("[Flat] No master flat supplied; skipping flat-field correction.")
        return image

    data, hdr, is_ccd, unit = _to_array_and_header(image, label="science image")
    flat_arr, flat_hdr, _, _ = _to_array_and_header(master_flat, label="master_flat")

    if data.shape != flat_arr.shape:
        raise ValueError(f"Shape mismatch: image {data.shape} vs master_flat {flat_arr.shape}.")

    # Warn if instrument configuration keywords differ between image and flat
    for key in _COMPAT_HEADER_KEYS:
        v_img = str(hdr.get(key, "")).strip()
        v_flt = str(flat_hdr.get(key, "")).strip()
        if v_img and v_flt and v_img != v_flt:
            print(
                f"[Flat] WARNING: Header mismatch for {key}: "
                f"image={v_img!r} vs master_flat={v_flt!r}."
            )

    # Guard against division by zero or non-finite values in user-supplied flats
    invalid_flat = ~np.isfinite(flat_arr) | (flat_arr <= 0)
    if np.any(invalid_flat):
        print(
            f"[Flat] WARNING: {int(np.sum(invalid_flat))} non-positive/NaN pixels in "
            "master_flat; replacing with 1.0 before division."
        )
        flat_arr = np.where(invalid_flat, 1.0, flat_arr)

    corrected = data / flat_arr
    hdr["HISTORY"] = "Applied response-normalized spectroscopic flat field"
    hdr["FLATCOR"] = (True, "Spectroscopic flat-field applied")

    if output_file is not None:
        fits.PrimaryHDU(data=corrected.astype(np.float32), header=hdr).writeto(
            output_file, overwrite=True
        )
        print(f"[Flat] Saved flat-fielded frame to: {output_file}")

    if is_ccd:
        return CCDData(corrected, header=hdr, unit=unit)
    return corrected
