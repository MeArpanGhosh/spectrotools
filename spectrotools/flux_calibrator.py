"""
Atmospheric extinction, instrument response and photometric flux calibration.

Typical use (all inputs are wavelength-calibrated 1D spectra produced by
``spectrotools.wavelength_calibrator`` / ``output_saver``)::

    resp  = build_instrument_response(std_fits, calspec_fits, ext_file=ext)
    respc = apply_response_correction(sci_fits, resp)
    final = finalize_flux_calibration(respc, photometry={"ZTF-r": (15.1, 0.03)})
    save_flux_calibrated_spectrum(final, "target_fluxcal.fits")

Conventions
-----------
- Pixels that cannot be calibrated (outside the fitted response range, bad
  response, bad input) are returned as NaN and flagged in ``quality`` (0 = good,
  1 = bad); they are never silently set to zero.
- Library functions never prompt unless ``interactive=True`` is passed.
- ZTF zero points are AB-system; Bessell (U B V R I) and Gaia are Vega-system,
  matching the system in which those magnitudes are published.
"""

import os
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy.ndimage as ndm
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

from .report_logger import extract_grism_number, resolve_plot_prefix, save_diagnostic_plot

# =============================================================================
# 1. PHOTOMETRIC ZERO-POINTS
#    Units of ZP_FLUX_DICT: 1e-11 erg cm^-2 s^-1 A^-1
#    Bessell (1998) UBVRI and Gaia: Vega system.
#    ZTF g/r/i: AB system (SVO Filter Profile Service, Palomar/ZTF.*/AB).
# =============================================================================
_C_ANGSTROM_S = 2.99792458e18          # speed of light [A/s]
_AB_FNU = 3.631e-20                    # AB zero point [erg/s/cm2/Hz]

# =============================================================================
# Flux calibrator standard stars
# =============================================================================
CALSPEC_DIR = Path(__file__).resolve().parent.parent / "calspec"
CALSPEC_ARCHIVE_URL = (
    "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/"
)
AVAILABLE_CALSPEC_STANDARDS = {
    "feige34":  CALSPEC_DIR / "feige34_stis_006.fits",
    "feige66":  CALSPEC_DIR / "feige66_002.fits",
    "feige110": CALSPEC_DIR / "feige110_stisnic_008.fits",
}
DEFAULT_CALSPEC_FITS = AVAILABLE_CALSPEC_STANDARDS["feige34"]
DEFAULT_EXT_FILE     = CALSPEC_DIR / "iao_extinction.dat"


def _normalize_calspec_key(name):
    """Normalize a standard-star alias by stripping spaces, hyphens, and underscores."""
    return re.sub(r"[\s_-]+", "", str(name).strip().lower())


_CALSPEC_ALIAS_MAP = {
    _normalize_calspec_key(alias): path
    for alias, path in AVAILABLE_CALSPEC_STANDARDS.items()
}


def list_calspec_standards():
    """Return a sorted list of ``*.fits`` filenames currently in ``CALSPEC_DIR``."""
    if not CALSPEC_DIR.is_dir():
        return []
    return sorted(
        p.name for p in CALSPEC_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".fits"
    )


def resolve_calspec_fits(standard=None):
    """Resolve a CALSPEC alias, filename in ``calspec/``, or local FITS path.

    Parameters
    ----------
    standard : str, os.PathLike, or None, optional
        ``None`` defaults to ``DEFAULT_CALSPEC_FITS`` (Feige 34). Strings may be
        case/space/hyphen/underscore-insensitive built-in aliases (e.g.
        ``"Feige 34"``, ``"feige66"``, ``"feige110"``), a filename located in
        ``CALSPEC_DIR``, or any valid local file path.

    Returns
    -------
    pathlib.Path
        Path to an existing CALSPEC FITS file.

    Raises
    ------
    FileNotFoundError
        If the requested standard cannot be resolved to an existing file,
        listing built-in aliases, files in ``CALSPEC_DIR``, and STScI archive
        download instructions.
    """
    if standard is None:
        if DEFAULT_CALSPEC_FITS.is_file():
            return DEFAULT_CALSPEC_FITS
    else:
        if not isinstance(standard, (str, os.PathLike)):
            raise TypeError(
                f"standard must be a string, path-like, or None; got {type(standard).__name__}."
            )
        text = str(standard).strip()
        if text:
            alias_path = _CALSPEC_ALIAS_MAP.get(_normalize_calspec_key(text))
            if alias_path is not None and alias_path.is_file():
                return alias_path

            direct_path = Path(text).expanduser()
            if direct_path.is_file():
                return direct_path.resolve()

            calspec_candidate = CALSPEC_DIR / text
            if calspec_candidate.is_file():
                return calspec_candidate

            text_lower = text.lower()
            for fname in list_calspec_standards():
                if fname.lower() == text_lower:
                    return CALSPEC_DIR / fname

    available_files = list_calspec_standards()
    aliases_str = ", ".join(AVAILABLE_CALSPEC_STANDARDS.keys())
    files_str = ", ".join(available_files) if available_files else "(none)"
    raise FileNotFoundError(
        f"CALSPEC standard {standard!r} could not be found.\n"
        f"  Built-in aliases : {aliases_str}\n"
        f"  Files in calspec/: {files_str}\n"
        f"  Directory        : {CALSPEC_DIR}\n"
        f"  To use any other CALSPEC standard, download its FITS file from:\n"
        f"    {CALSPEC_ARCHIVE_URL}\n"
        f"  place it inside {CALSPEC_DIR}, and re-run with the filename or file path."
    )


def select_calspec_standard():
    """Display available CALSPEC FITS files in ``CALSPEC_DIR`` and prompt the user to choose one."""
    available_files = list_calspec_standards()

    print("\n--- Available CALSPEC Standards ---")
    print(f"Directory: {CALSPEC_DIR}")
    if not available_files:
        raise FileNotFoundError(
            f"No CALSPEC FITS files found in {CALSPEC_DIR}.\n"
            f"Please download your standard star FITS file from:\n"
            f"  {CALSPEC_ARCHIVE_URL}\n"
            f"save it into {CALSPEC_DIR}, and re-run this task."
        )

    for idx, fname in enumerate(available_files, start=1):
        print(f"  [{idx}] {fname}")
    print("  [0] My standard star is not listed")

    while True:
        try:
            choice = input(
                f"Select standard star [1-{len(available_files)}] (or 0 if not listed, "
                "or type an alias/filename): "
            ).strip()
        except EOFError:
            raise FileNotFoundError(
                "No CALSPEC standard selected (non-interactive input). "
                "Pass calspec_fits=... explicitly."
            )

        if choice == "0" or choice.lower() in ("none", "other", "n", "no"):
            raise FileNotFoundError(
                f"Standard star not available in {CALSPEC_DIR}.\n"
                f"Please download the required CALSPEC FITS file from:\n"
                f"  {CALSPEC_ARCHIVE_URL}\n"
                f"place it in {CALSPEC_DIR}, and re-run this task."
            )

        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(available_files):
                return CALSPEC_DIR / available_files[idx - 1]
            print(f"  Please enter a number between 0 and {len(available_files)}.")
            continue

        if not choice:
            print("  Please enter a selection number, alias, or filename.")
            continue

        # Allow typing an alias (e.g. "Feige 34"), filename, or path directly;
        # if not found, resolve_calspec_fits raises FileNotFoundError with the download link.
        return resolve_calspec_fits(choice) 




def _ab_pivot_wavelength(zp_flam_1e11):
    """Wavelength (A) at which the AB zero point f_nu equals the given f_lambda,
    i.e. the filter's pivot wavelength."""
    return float(np.sqrt(_AB_FNU * _C_ANGSTROM_S / (zp_flam_1e11 * 1e-11)))


_ZTF_AB_ZP = {"ZTF-g": 475.724, "ZTF-r": 264.344, "ZTF-i": 175.867}

ZP_FLUX_DICT = {
    "U": 417.5, "B": 632.0, "V": 363.1, "R": 217.7, "I": 112.6,
    **_ZTF_AB_ZP,
    "GAIA-G": 250.386, "GAIA-BP": 407.852, "GAIA-RP": 126.902,
}

ZP_WAVE_DICT = {
    "U": 3660.0, "B": 4380.0, "V": 5450.0, "R": 6410.0, "I": 7980.0,
    # For AB zero points the flux density is defined at the pivot wavelength.
    **{band: round(_ab_pivot_wavelength(zp), 2) for band, zp in _ZTF_AB_ZP.items()},
    "GAIA-G": 5822.39, "GAIA-BP": 5035.75, "GAIA-RP": 7619.96,
}

# Wavelength ranges (A) excluded from the response fit: unusable ends of the
# grism plus the strong telluric bands (B-band, H2O 7160-7340, A-band, H2O).
DEFAULT_GRISM_MASKS = {
    7: [(0, 4000), (6830, 6950), (7160, 7340), (7590, 99999)],
    8: [(0, 5240), (6830, 6950), (7160, 7340), (7560, 7730),
        (8050, 8310), (9180, 99999)],
}

DEFAULT_MAG_ERR = 0.02
HFOSC_RESOLUTION = 1200.0   # resolving power R = lambda / FWHM


def mag2flux(mag, mag_err, band):
    """Convert a magnitude to flux density (1e-11 erg/cm2/s/A) and its error.

    Returns (flux, flux_err, wavelength_A).
    """
    if band not in ZP_FLUX_DICT:
        raise KeyError(f"Band '{band}' not found. Available: {list(ZP_FLUX_DICT.keys())}")

    flux_val = (10.0 ** (-0.4 * np.asarray(mag, dtype=float))) * ZP_FLUX_DICT[band]
    flux_err = np.abs(np.asarray(mag_err, dtype=float) * flux_val / 1.085736)
    return flux_val, flux_err, ZP_WAVE_DICT[band]


def _usable_range(mask_ranges):
    """(lo, hi) wavelength limits implied by a mask list: the upper edge of a
    range starting at <= 0 and the lower edge of a range reaching >= 99999."""
    lo, hi = -np.inf, np.inf
    for lower, upper in (mask_ranges or []):
        if lower <= 0:
            lo = max(lo, upper)
        if upper >= 99999:
            hi = min(hi, lower)
    return lo, hi


# =============================================================================
# 2. DATA LOADERS & EXTINCTION FILE
# =============================================================================
def load_extinction_file(filepath):
    """Load a 2-column .dat file: wavelength (A), extinction (mag/airmass)."""
    if filepath is None:
        raise ValueError("An extinction-file path is required.")
    data = np.loadtxt(filepath, ndmin=2)
    if data.shape[1] < 2:
        raise ValueError(
            f"Extinction file must contain at least two columns: {filepath}"
        )
    wave_ext = data[:, 0]
    mag_ext = data[:, 1]
    sort_idx = np.argsort(wave_ext)
    return wave_ext[sort_idx], mag_ext[sort_idx]


# =============================================================================
# 2a. AIRMASS: READ FROM HEADER, OTHERWISE ESTIMATE FROM RA/DEC + DATE/TIME
# =============================================================================
HCT_SITE = {"name": "IAO Hanle (HCT)", "lat": 32.7794, "lon": 78.9642, "height": 4500.0}

AIRMASS_HEADER_KEYS = ("AIRMASS", "AIRMASS0", "SECZ", "AMASS")


def _ask(prompt, interactive=False):
    """input() wrapper: returns None for empty answers, EOF, or non-interactive runs."""
    if not interactive:
        return None
    try:
        answer = input(prompt).strip()
    except EOFError:
        return None
    return answer or None


def _valid_airmass(value):
    """Return float airmass if it is a sensible number (1 <= X <= 10), else None."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and 1.0 <= x <= 10.0 else None


def _parse_ut_seconds(value, assume_seconds=False):
    """UT of day in seconds from 'hh:mm:ss', 'hh/mm/ss', or a bare number."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parts = [float(x) for x in text.replace("/", ":").split(":")]
    except ValueError:
        return None
    if len(parts) == 1:
        v = parts[0]
        sec = v if (assume_seconds or v >= 24) else v * 3600.0
    else:
        h, m, s_ = (parts + [0.0, 0.0])[:3]
        sec = h * 3600.0 + m * 60.0 + s_
    return sec if 0 <= sec <= 86400.0 else None


def _get_obs_start(header):
    """UTC start-of-exposure as an astropy Time, or None if the header lacks it."""
    date = header.get("DATE-OBS")
    if date is None or not str(date).strip():
        return None
    date = str(date).strip()
    try:
        if "T" in date:
            return Time(date, scale="utc")
        for key in ("TM_START", "UT", "UTSTART", "TIME-OBS"):
            sec = _parse_ut_seconds(header.get(key), assume_seconds=(key == "TM_START"))
            if sec is not None:
                return Time(date, scale="utc") + sec * u.s
    except Exception:
        return None
    return None


def _parse_radec(ra, dec):
    """(ra_deg, dec_deg) from sexagesimal strings or decimal degrees."""
    if ra is None or dec is None or not str(ra).strip() or not str(dec).strip():
        raise ValueError("RA/Dec missing")
    ra_s, dec_s = str(ra).strip(), str(dec).strip()

    def _convert(ra_txt, dec_txt):
        sexagesimal = any(c in ra_txt.lower() for c in (":", " ", "h"))
        ra_angle = (Angle(ra_txt, unit=u.hourangle) if sexagesimal
                    else Angle(float(ra_txt), unit=u.deg))
        return float(ra_angle.deg), float(Angle(dec_txt, unit=u.deg).deg)

    try:
        return _convert(ra_s, dec_s)
    except Exception:
        ra_fix, dec_fix = _repair_sexagesimal(ra_s), _repair_sexagesimal(dec_s)
        result = _convert(ra_fix, dec_fix)
        print(f"  [Airmass] Malformed header coordinates RA={ra_s!r}, DEC={dec_s!r}; "
              f"using RA={ra_fix!r}, DEC={dec_fix!r}.")
        return result


def _repair_sexagesimal(text):
    """Fix strings like '20:51:26.18.4' (two decimal points)."""
    if ":" not in text:
        return text
    parts = text.split(":")[:3]
    if len(parts) == 3 and parts[2].count(".") > 1:
        first = parts[2].index(".")
        second = parts[2].index(".", first + 1)
        parts[2] = parts[2][:second]
    return ":".join(parts)


def _altitude_deg(ra_deg, dec_deg, jd, site):
    """Geometric altitude (deg) for UT Julian date(s)."""
    jd = np.atleast_1d(np.asarray(jd, dtype=float))
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360.0
    ha = np.radians(gmst + site["lon"] - ra_deg)
    lat, dec = np.radians(site["lat"]), np.radians(dec_deg)
    sin_alt = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))


def _pickering_airmass(alt_deg):
    """Pickering (2002) airmass; accurate down to the horizon."""
    h = np.asarray(alt_deg, dtype=float)
    return 1.0 / np.sin(np.radians(h + 244.0 / (165.0 + 47.0 * h ** 1.1)))


def estimate_airmass(ra_deg, dec_deg, t_start, exptime=0.0, site=None):
    """Exposure-averaged airmass (Stetson weights: (X0 + 4 Xm + X1) / 6)."""
    site = site or HCT_SITE
    exptime = float(exptime) if np.isfinite(exptime) and exptime > 0 else 0.0
    jd = t_start.utc.jd + np.array([0.0, 0.5, 1.0]) * exptime / 86400.0
    alt = _altitude_deg(ra_deg, dec_deg, jd, site)
    if np.min(alt) < 5.0:
        raise ValueError(
            f"Target altitude is {np.min(alt):.1f} deg (< 5 deg) during the exposure; "
            "check RA/Dec, date/time and site."
        )
    x0, xm, x1 = _pickering_airmass(alt)
    return {
        "airmass": float((x0 + 4.0 * xm + x1) / 6.0),
        "x_start": float(x0), "x_mid": float(xm), "x_end": float(x1),
        "alt_mid": float(alt[1]),
    }


def resolve_airmass(header, interactive=False, site=None, label="spectrum"):
    """Two-way airmass strategy: header keyword, else estimate from RA/Dec + UT."""
    site = site or HCT_SITE

    for key in AIRMASS_HEADER_KEYS:
        x = _valid_airmass(header.get(key))
        if x is not None:
            print(f"  [Airmass] {label}: {x:.3f} (from header keyword {key})")
            return x, "HEADER"

    print(f"  [Airmass] {label}: not in header -> estimating from RA/Dec and UT date/time "
          f"for {site.get('name', 'site')}")

    ra_deg = dec_deg = None
    ra_raw, dec_raw = header.get("RA"), header.get("DEC")
    try:
        ra_deg, dec_deg = _parse_radec(ra_raw, dec_raw)
    except Exception:
        if ra_raw is not None or dec_raw is not None:
            print(f"  [Airmass] Could not parse header RA={ra_raw!r}, DEC={dec_raw!r}.")
        for _ in range(3):
            ra_in = _ask("  Enter target RA  (hh:mm:ss or degrees; Enter to give up): ", interactive)
            dec_in = _ask("  Enter target Dec (+dd:mm:ss or degrees): ", interactive) if ra_in else None
            if ra_in is None or dec_in is None:
                break
            try:
                ra_deg, dec_deg = _parse_radec(ra_in, dec_in)
                break
            except Exception:
                print("  Could not understand that RA/Dec, try again.")

    t_start = _get_obs_start(header)
    if t_start is None:
        print("  [Airmass] No usable DATE-OBS + TM_START/UT in header.")
        for _ in range(3):
            t_in = _ask("  Enter UT start of exposure (YYYY-MM-DD hh:mm:ss; Enter to give up): ", interactive)
            if t_in is None:
                break
            try:
                t_start = Time(t_in.replace(" ", "T"), scale="utc")
                break
            except Exception:
                print("  Could not understand that date/time, try again.")

    try:
        exptime = float(header.get("EXPTIME", 0.0))
    except (TypeError, ValueError):
        exptime = 0.0

    if ra_deg is not None and t_start is not None:
        try:
            est = estimate_airmass(ra_deg, dec_deg, t_start, exptime, site)
            print(f"  [Airmass] {label}: ESTIMATED {est['airmass']:.3f}  "
                  f"(start {est['x_start']:.3f}, mid {est['x_mid']:.3f}, end {est['x_end']:.3f}; "
                  f"alt_mid {est['alt_mid']:.1f} deg; UT start {t_start.iso})")
            return est["airmass"], "ESTIMATED"
        except Exception as exc:
            print(f"  [Airmass] Estimation failed: {exc}")

    for _ in range(3):
        a_in = _ask("  Enter airmass directly (Enter to skip extinction correction): ", interactive)
        if a_in is None:
            break
        x = _valid_airmass(a_in)
        if x is not None:
            return x, "USER"
        print("  Airmass must be a number between 1 and 10.")
    return None, "UNAVAILABLE"


def _extinction_correct(wavelength, flux, error, sky, header, ext_file,
                        airmass=None, interactive=False, site=None,
                        require=False, label="spectrum"):
    """Core extinction routine; returns (flux, error, sky, airmass, source)."""
    if ext_file is None:
        print("  [Extinction] No ext_file given. Skipping extinction correction.")
        return flux, error, sky, None, "NONE"

    if airmass is not None:
        airmass, source = float(airmass), "USER"
        if _valid_airmass(airmass) is None:
            raise ValueError(f"airmass must be between 1 and 10, got {airmass}")
    else:
        airmass, source = resolve_airmass(header, interactive=interactive,
                                          site=site, label=label)
    if airmass is None:
        if require:
            raise RuntimeError(
                f"No airmass available for {label}, so extinction cannot be applied "
                "consistently. Provide the airmass explicitly (airmass=...), add "
                "RA/DEC + DATE-OBS + TM_START to the header, or use interactive=True."
            )
        print("  [Extinction] No airmass available. Skipping extinction correction.")
        return flux, error, sky, None, "UNAVAILABLE"

    if isinstance(header, fits.Header):
        header["AIRMUSED"] = (round(float(airmass), 4), "Airmass used for extinction")
        header["AMSOURCE"] = (source, "Origin of airmass: HEADER/ESTIMATED/USER")

    ext_wave, ext_mag = load_extinction_file(ext_file)
    k_lambda = np.interp(wavelength, ext_wave, ext_mag)
    ext_factor = 10.0 ** (0.4 * k_lambda * airmass)

    print(f"  [Extinction] Applied atmospheric correction (AIRMASS = {airmass:.3f}, {source})")
    return flux * ext_factor, error * ext_factor, sky * ext_factor, float(airmass), source


def apply_atmospheric_extinction(wavelength, flux, error, sky, header, ext_file,
                                 airmass=None, interactive=False, site=None):
    """Correct 1D arrays to the top of the atmosphere (X = 0)."""
    f, e, s, _, _ = _extinction_correct(
        wavelength, flux, error, sky, header, ext_file,
        airmass=airmass, interactive=interactive, site=site,
    )
    return f, e, s


def _load_spectrum_input(spec_input):
    """Parse a pipeline dict or a FITS file into (wave, flux, err, sky, header)."""
    if isinstance(spec_input, dict):
        flux = np.asarray(spec_input["flux"], dtype=float)
        hdr = spec_input.get("header")
        hdr = hdr.copy() if hdr is not None else fits.Header()
        return (
            np.asarray(spec_input["wavelength"], dtype=float),
            flux,
            np.asarray(spec_input.get("error", np.zeros_like(flux)), dtype=float),
            np.asarray(spec_input.get("sky", np.zeros_like(flux)), dtype=float),
            hdr,
        )

    with fits.open(spec_input) as hdul:
        hdr = hdul[0].header.copy()
        if len(hdul) > 1 and isinstance(hdul[1], fits.BinTableHDU):
            d = hdul[1].data
            names = {name.upper(): name for name in d.names}
            wave = np.asarray(d[names["WAVELENGTH"]], dtype=float)
            flux = np.asarray(d[names["FLUX"]], dtype=float)
            err = (
                np.asarray(d[names["FLUX_ERROR"]], dtype=float)
                if "FLUX_ERROR" in names else np.zeros_like(flux)
            )
            sky = (
                np.asarray(d[names["SKY"]], dtype=float)
                if "SKY" in names else np.zeros_like(flux)
            )
            return wave, flux, err, sky, hdr
        d = hdul[0].data
        return (np.asarray(d[0]), np.asarray(d[1]),
                np.asarray(d[5] if d.shape[0] > 5 else d[1] * 0),
                np.asarray(d[4] if d.shape[0] > 4 else d[1] * 0), hdr)


def _detect_grism(header):
    """Grism number from the GRISM keyword ('Gr7', 'Grism 8', 'Gr14' ...), or None."""
    return extract_grism_number(header)


def _get_exptime(header, override=None, label="spectrum"):
    """Positive exposure time (s) from ``override`` or the header; raises if absent."""
    value = override if override is not None else header.get("EXPTIME")
    try:
        t = float(value)
    except (TypeError, ValueError):
        t = float("nan")
    if not np.isfinite(t) or t <= 0:
        raise ValueError(
            f"{label}: EXPTIME missing or invalid ({value!r}); pass exptime=... explicitly."
        )
    return t


def _degrade_to_resolution(c_wave, c_flux, resolution):
    """Convolve a reference spectrum to constant resolving power R (FWHM = lambda/R)."""
    good = np.isfinite(c_wave) & np.isfinite(c_flux) & (c_wave > 0)
    w, f = c_wave[good], c_flux[good]
    sigma_ln = 1.0 / (float(resolution) * 2.354820045)
    step = sigma_ln / 6.0
    ln_w = np.log(w)
    grid = np.arange(ln_w[0], ln_w[-1], step)
    f_grid = np.interp(grid, ln_w, f)
    smooth = gaussian_filter1d(f_grid, sigma=sigma_ln / step, mode="nearest")
    return np.exp(grid), smooth


# =============================================================================
# 3. INSTRUMENT RESPONSE BUILDER & CORRECTOR
# =============================================================================
def build_instrument_response(
    std_input, 
    calspec_fits_path=None, ext_file=DEFAULT_EXT_FILE,
    grism=None, mask_ranges=None,
    poly_deg=10, filter_size=350, resolution=HFOSC_RESOLUTION,
    normalize_response=True, plot=True, airmass=None, exptime=None,
    interactive=False, site=None, plot_dir="plots", plot_prefix=None,
    calspec_fits=None,
):
    """Derive a smooth instrument-response curve from a standard star.

    ``calspec_fits_path`` (or its keyword alias ``calspec_fits``) may be
    ``None`` (defaults to Feige 34), a built-in standard alias such as
    ``"Feige 34"`` / ``"feige66"`` / ``"feige110"``, a filename in ``calspec/``,
    or any local CALSPEC FITS path.
    """
    print("--- Building Instrument Response Curve ---")
    if not isinstance(poly_deg, (int, np.integer)) or poly_deg < 0:
        raise ValueError("poly_deg must be a non-negative integer.")
    if filter_size < 3:
        raise ValueError("filter_size must be at least 3 pixels.")
    if calspec_fits is not None and calspec_fits_path is not None:
        raise ValueError("Pass either 'calspec_fits' or 'calspec_fits_path', not both.")

    calspec_spec = calspec_fits if calspec_fits is not None else calspec_fits_path
    calspec_path = (
        select_calspec_standard()
        if calspec_spec is None and interactive
        else resolve_calspec_fits(calspec_spec)
    )
    print(f"  Using CALSPEC standard: {calspec_path.name}")

    cal_wav, std_flux, std_err, std_sky, std_hdr = _load_spectrum_input(std_input)
    if cal_wav.ndim != 1 or std_flux.ndim != 1 or cal_wav.size != std_flux.size:
        raise ValueError("Standard-star wavelength and flux must be equal-length 1D arrays.")

    std_flux, _, _, std_airmass, _ = _extinction_correct(
        cal_wav, std_flux, std_err, std_sky, std_hdr, ext_file,
        airmass=airmass, interactive=interactive, site=site,
        require=True, label="standard star",
    )

    with fits.open(calspec_path) as hdul_cal:
        if len(hdul_cal) < 2 or not isinstance(hdul_cal[1], fits.BinTableHDU):
            raise ValueError("CALSPEC FITS must contain a binary-table extension at HDU 1.")
        cal_data = hdul_cal[1].data
        cal_names = {name.upper(): name for name in cal_data.names}
        if "WAVELENGTH" not in cal_names or "FLUX" not in cal_names:
            raise KeyError("CALSPEC table must contain WAVELENGTH and FLUX columns.")
        c_wave = np.asarray(cal_data[cal_names["WAVELENGTH"]], dtype=float)
        c_flux = np.asarray(cal_data[cal_names["FLUX"]], dtype=float)

    order = np.argsort(c_wave)
    c_wave, c_flux = c_wave[order], c_flux[order]

    if resolution is not None:
        w_lo, w_hi = np.nanmin(cal_wav) * 0.97, np.nanmax(cal_wav) * 1.03
        sel = (c_wave >= w_lo) & (c_wave <= w_hi)
        if sel.sum() < 3:
            raise ValueError("CALSPEC spectrum does not overlap the standard-star wavelengths.")
        c_wave, c_flux = _degrade_to_resolution(c_wave[sel], c_flux[sel], resolution)
        print(f"  CALSPEC degraded to R = {resolution:.0f} (FWHM = lambda/R).")
    calspec_interp = np.interp(cal_wav, c_wave, c_flux, left=np.nan, right=np.nan)

    exp_std = _get_exptime(std_hdr, exptime, "standard star")

    count_rate = std_flux / exp_std
    inst_resp_raw = np.divide(
        count_rate, calspec_interp,
        out=np.full_like(count_rate, np.nan, dtype=float),
        where=np.isfinite(calspec_interp) & (calspec_interp > 0),
    )
    valid_raw = np.isfinite(inst_resp_raw) & (inst_resp_raw > 0)
    if not np.any(valid_raw):
        raise ValueError(
            "No valid response points. Check wavelength units/range, standard-star "
            "flux, and CALSPEC reference spectrum."
        )

    if normalize_response:
        response_norm = np.nanmedian(inst_resp_raw[valid_raw])
        if not np.isfinite(response_norm) or response_norm <= 0:
            raise ValueError("Could not determine a positive response normalization.")
        inst_resp_func = inst_resp_raw / response_norm
    else:
        response_norm = 1.0
        inst_resp_func = inst_resp_raw.copy()

    # ---- grism / telluric masks ---------------------------------------------
    grism = int(grism) if grism is not None else _detect_grism(std_hdr)
    if mask_ranges is None:
        if grism is None:
            print("  [Warning] Grism not given and not found in header; assuming Grism 8 masks.")
            grism = 8
        if grism not in DEFAULT_GRISM_MASKS:
            raise ValueError(
                f"No default wavelength masks for grism {grism}; pass mask_ranges=[(lo, hi), ...]."
            )
        mask_ranges = DEFAULT_GRISM_MASKS[grism]
    mask_ranges = [(float(lo), float(hi)) for lo, hi in mask_ranges]

    mask = (
        np.isfinite(cal_wav) & np.isfinite(inst_resp_func) & (inst_resp_func > 0)
    )
    for lower, upper in mask_ranges:
        mask &= ~((cal_wav >= lower) & (cal_wav <= upper))

    n_valid = int(mask.sum())
    if n_valid < 3:
        raise ValueError(f"Only {n_valid} valid response points remain after masking.")

    # FIX 1: Bridge across `mask` (excluding telluric troughs) before median filtering
    # so deep telluric bands do not pull down the smoothed response near mask edges.
    good = np.flatnonzero(mask)
    interpolated = np.interp(np.arange(len(inst_resp_func)), good, inst_resp_func[mask])
    width = min(int(filter_size), len(inst_resp_func))
    if width % 2 == 0:
        width = max(3, width - 1)
    smoothed = ndm.percentile_filter(
        interpolated, percentile=50, size=width, mode="nearest"
    )

    fit_degree = min(int(poly_deg), n_valid - 1)
    if fit_degree != poly_deg:
        print(f"  [Warning] Polynomial degree reduced to {fit_degree} ({n_valid} valid points).")
    response_poly = np.polynomial.Polynomial.fit(
        cal_wav[mask], smoothed[mask], deg=fit_degree
    )
    fit_range = (float(cal_wav[mask].min()), float(cal_wav[mask].max()))
    in_range = (cal_wav >= fit_range[0]) & (cal_wav <= fit_range[1])
    continuum_fit = np.where(in_range, response_poly(cal_wav), np.nan)

    if plot:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(cal_wav, std_flux, color="navy",
                     label="Extinction-corrected standard star"
                     if ext_file else "Standard star")
        axes[0].set_ylabel("Counts")
        axes[0].legend()
        axes[1].plot(cal_wav, inst_resp_func, color="teal", alpha=0.55,
                     label="Raw response")
        axes[1].plot(cal_wav, continuum_fit, color="darkorange", lw=2,
                     label=f"Polynomial fit (degree={fit_degree})")
        for lower, upper in mask_ranges:
            axes[1].axvspan(lower, upper, color="grey", alpha=0.25)
        axes[1].set_xlim(np.nanmin(cal_wav) - 30, np.nanmax(cal_wav) + 30)
        axes[1].set_xlabel("Wavelength (Å)")
        axes[1].set_ylabel("Relative response" if normalize_response else "Response")
        axes[1].legend()
        plt.tight_layout()
        prefix = resolve_plot_prefix(grism=grism, header=std_hdr, plot_prefix=plot_prefix)
        save_diagnostic_plot(fig, "instrument_response", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    return {
        "response_poly": response_poly,
        "response_curve": continuum_fit,
        "fit_range": fit_range,
        "grism": grism,
        "mask_ranges": mask_ranges,
        "ext_file": ext_file,
        "normalize_response": bool(normalize_response),
        "response_norm": response_norm,
        "poly_degree": fit_degree,
        "resolution": resolution,
        "interactive": interactive,
        "site": site,
        "std_airmass": std_airmass,
        "plot_prefix": plot_prefix,
    }


def apply_response_correction(
    sci_input, resp_dict, raw_sci_file=None, plot=True,
    airmass=None, exptime=None, interactive=None, site=None,
    plot_dir="plots", plot_prefix=None,
):
    """Apply extinction and the instrument response to a science spectrum."""
    print("--- Applying Instrument Response Correction ---")
    wave, flux, err, sky, hdr = _load_spectrum_input(sci_input)
    if (not hdr or len(hdr) == 0) and raw_sci_file:
        hdr = fits.getheader(raw_sci_file)

    if interactive is None:
        interactive = resp_dict.get("interactive", False)
    if site is None:
        site = resp_dict.get("site")
    flux, err, sky, _, _ = _extinction_correct(
        wave, flux, err, sky, hdr, resp_dict.get("ext_file"),
        airmass=airmass, interactive=interactive, site=site,
        require=True, label="science spectrum",
    )

    response_curve = np.asarray(resp_dict["response_poly"](wave), dtype=float)
    lo, hi = resp_dict["fit_range"]
    in_range = (wave >= lo) & (wave <= hi)
    response_curve = np.where(in_range, response_curve, np.nan)
    safe_response = np.where(
        np.isfinite(response_curve) & (response_curve > 1e-12),
        response_curve, np.nan
    )

    exp_sci = _get_exptime(hdr, exptime, "science spectrum")

    def _clean(x):
        x = (x / exp_sci) / safe_response
        return np.where(np.isfinite(x), x, np.nan)

    corrected_flux, corrected_err, corrected_sky = _clean(flux), _clean(err), _clean(sky)
    quality = np.where(np.isfinite(corrected_flux), 0, 1).astype(np.int16)
    n_bad = int(quality.sum())
    if n_bad:
        print(f"  {n_bad}/{quality.size} pixels set to NaN (outside response range or invalid).")

    eff_prefix = plot_prefix if plot_prefix is not None else resp_dict.get("plot_prefix")
    if plot:
        fig = plt.figure(figsize=(10, 4))
        plt.plot(wave, corrected_flux, "b-", lw=1)
        plt.title("Relative Response-Corrected Science Target")
        plt.xlabel("Wavelength (Å)")
        plt.ylabel("Counts s$^{-1}$ (shape corrected)")
        plt.tight_layout()
        prefix = resolve_plot_prefix(
            grism=resp_dict.get("grism"), header=hdr, plot_prefix=eff_prefix
        )
        save_diagnostic_plot(fig, "response_corrected", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    return {
        "wavelength": wave,
        "flux": corrected_flux,
        "error": corrected_err,
        "sky": corrected_sky,
        "quality": quality,
        "header": hdr,
        "grism": resp_dict.get("grism"),
        "mask_ranges": resp_dict.get("mask_ranges"),
        "response_curve": response_curve,
        "normalize_response": resp_dict.get("normalize_response", True),
        "airmass": hdr.get("AIRMUSED"),
        "interactive": interactive,
        "plot_prefix": eff_prefix,
    }


# =============================================================================
# 4. PHOTOMETRIC FLUX CALIBRATOR (CONSTANT OR LINEAR TILT)
# =============================================================================
def calibrate_flux_with_photometry(respc_dict, bands, mags, mag_errs=None,
                                   mode="constant", plot=True,
                                   continuum_window=350, linear_extrapolate=False,
                                   plot_dir="plots", plot_prefix=None):
    """Scale a response-corrected spectrum to 1e-15 erg/cm2/s/A using photometry."""
    print(f"--- Photometric Flux Calibration (Mode: {mode.upper()}) ---")
    if mode not in ("constant", "linear"):
        raise ValueError("Mode must be 'constant' or 'linear'.")
    wave, flux, err = respc_dict["wavelength"], respc_dict["flux"], respc_dict["error"]
    sky = respc_dict["sky"]
    if len(bands) == 0 or len(bands) != len(mags):
        raise ValueError("bands and mags must be non-empty and have equal lengths.")
    if mag_errs is None:
        mag_errs = np.full(len(bands), DEFAULT_MAG_ERR)
    if len(mag_errs) != len(bands):
        raise ValueError("mag_errs must have the same length as bands.")

    # 1. Photometry -> flux, ordered by wavelength
    rows = []
    for b, m, em in zip(bands, mags, mag_errs):
        f_val, f_err, w_eff = mag2flux(m, em, b)
        rows.append((w_eff, b, float(m), float(f_val), float(f_err)))
    rows.sort(key=lambda r: r[0])
    phot_waves = np.array([r[0] for r in rows])
    bands = [r[1] for r in rows]
    mags = np.array([r[2] for r in rows])
    phot_fluxes = np.array([r[3] for r in rows])
    phot_errs = np.array([r[4] for r in rows])
    for (w_eff, b, m, f_val, _) in rows:
        print(f"  {b:7s} ({w_eff:.0f} A): Mag {m:.2f} -> Flux {f_val:.3e} [10^-11 erg/s/cm2/A]")

    # 2. Continuum of the spectrum (NaN pixels are bridged only for filtering)
    finite = np.isfinite(wave) & np.isfinite(flux)
    if finite.sum() < 3:
        raise ValueError("Spectrum has fewer than 3 finite pixels.")
    idx = np.arange(flux.size)
    filled = np.interp(idx, idx[finite], flux[finite])
    width = min(int(continuum_window), flux.size)
    if width % 2 == 0:
        width = max(3, width - 1)
    smooth_flux = ndm.percentile_filter(filled, percentile=50, size=width, mode="nearest")
    order = np.argsort(wave[finite])
    w_sorted, s_sorted = wave[finite][order], smooth_flux[finite][order]
    spec_flux_at_bands = np.interp(phot_waves, w_sorted, s_sorted)
    outside = (phot_waves < w_sorted[0]) | (phot_waves > w_sorted[-1])
    spec_flux_at_bands[outside] = np.nan

    print(f"  Spectrum: {w_sorted[0]:.0f}-{w_sorted[-1]:.0f} A (finite pixels), "
          f"median flux {np.nanmedian(flux):.3e}, "
          f"{np.count_nonzero(flux[finite] <= 0)}/{finite.sum()} pixels <= 0")
    for b, w_b, f_b, out in zip(bands, phot_waves, spec_flux_at_bands, outside):
        if out:
            status = "OUTSIDE VALID WAVELENGTH RANGE -> unusable"
        else:
            status = "ok" if (np.isfinite(f_b) and f_b > 0) else "NOT POSITIVE -> unusable"
        print(f"  Spectrum continuum at {b} ({w_b:.0f} A): {f_b:.3e}  [{status}]")

    # 3. Scale factors S = spectrum / photometry
    scale_factors = spec_flux_at_bands / phot_fluxes
    scale_errs = np.abs(scale_factors) * (phot_errs / phot_fluxes)
    valid_scale = (
        np.isfinite(scale_factors) & np.isfinite(scale_errs)
        & (scale_factors > 0) & (scale_errs > 0)
    )
    if not np.any(valid_scale):
        raise ValueError(
            "No valid photometric scale factors. Check band coverage and positive spectrum flux."
        )
    dropped = [b for b, keep in zip(bands, valid_scale) if not keep]
    if dropped:
        print(f"  [Warning] Dropping unusable band(s): {', '.join(dropped)}")
    phot_waves, phot_fluxes, phot_errs = (phot_waves[valid_scale], phot_fluxes[valid_scale],
                                          phot_errs[valid_scale])
    scale_factors, scale_errs = scale_factors[valid_scale], scale_errs[valid_scale]
    mags = mags[valid_scale]
    bands = [b for b, keep in zip(bands, valid_scale) if keep]

    # 4. Wavelength-dependent scale array (FIX 3: track actual_mode on fallback)
    if mode == "linear" and len(bands) < 2:
        print("  [Warning] Fewer than 2 usable bands; falling back to constant scaling.")
    actual_mode = "constant" if (mode == "constant" or len(bands) < 2) else "linear"

    if actual_mode == "constant":
        rel_err = phot_errs / phot_fluxes
        if len(bands) > 1:
            weights = 1.0 / rel_err ** 2
            master_scale = float(np.exp(np.average(np.log(scale_factors), weights=weights)))
            phot_rel_err = float(1.0 / np.sqrt(np.sum(weights)))
            print(f"  Weighted (log-space) Mean Scale Factor: {master_scale:.4e} "
                  f"(±{phot_rel_err * 100:.2f}% zero-point)")
            print(f"  Color consistency check (S_blue / S_red): "
                  f"{scale_factors[0] / scale_factors[-1]:.3f}")
        else:
            master_scale = float(scale_factors[0])
            phot_rel_err = float(rel_err[0])
            print(f"  Constant Scale Factor: {master_scale:.4e} "
                  f"(±{phot_rel_err * 100:.2f}% zero-point)")
        sfactor_array = np.full_like(wave, master_scale, dtype=float)

    else:
        phot_rel_err = None

        def _line(x, a, b):
            return a * x + b

        if len(bands) == 2:
            slope = (scale_factors[1] - scale_factors[0]) / (phot_waves[1] - phot_waves[0])
            intercept = scale_factors[0] - slope * phot_waves[0]
        else:
            prm, _ = curve_fit(_line, phot_waves, scale_factors,
                               sigma=scale_errs, absolute_sigma=True)
            slope, intercept = prm[0], prm[1]

        sfactor_array = _line(wave, slope, intercept)
        if not linear_extrapolate:
            w_lo_a, w_hi_a = phot_waves.min(), phot_waves.max()
            sfactor_array = np.where(wave < w_lo_a, _line(w_lo_a, slope, intercept),
                                     np.where(wave > w_hi_a, _line(w_hi_a, slope, intercept),
                                              sfactor_array))
        if (phot_waves.max() - phot_waves.min()) < 0.5 * (w_sorted[-1] - w_sorted[0]):
            print("  [Warning] Photometric anchors span less than half of the spectrum; "
                  "the tilt is poorly constrained.")
        sfactor_array = np.maximum(sfactor_array, np.min(scale_factors) * 0.1)
        print(f"  Linear Tilt Fit: Slope {slope:.3e}, Intercept {intercept:.3e}"
              f" ({'extrapolated' if linear_extrapolate else 'held flat beyond anchors'})")

    # 5. Apply (x1e4 converts 1e-11 -> 1e-15 erg/cm2/s/A)
    flc_flux = (flux / sfactor_array) * 1e4
    flc_err = (err / sfactor_array) * 1e4
    flc_sky = (sky / sfactor_array) * 1e4

    if plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(wave, flc_flux, "navy", lw=0.9, label="Flux Calibrated")
        ax.fill_between(wave, flc_flux - flc_err, flc_flux + flc_err, color="gray", alpha=0.3)
        ax.scatter(phot_waves, phot_fluxes * 1e4, c="crimson", zorder=5, s=60,
                   label="Photometry Anchors")
        lo, hi = _usable_range(respc_dict.get("mask_ranges"))
        x1, x2 = max(lo, w_sorted[0]), min(hi, w_sorted[-1])
        ax.set_xlim(x1, x2)
        in_view = flc_flux[(wave > x1) & (wave < x2) & np.isfinite(flc_flux)]
        if in_view.size:
            finite_flux = in_view[np.isfinite(in_view)]
            if finite_flux.size:
               upper = np.nanmax(finite_flux) * 1.08

               if np.isfinite(upper) and upper > 0:
                  ax.set_ylim(0, upper)
            #upper = np.nanpercentile(in_view, 99) * 1.2
            #if np.isfinite(upper) and upper > 0:
            #    ax.set_ylim(0, upper)
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel(r"Flux ($10^{-15}\ \mathrm{erg\ cm^{-2}\ s^{-1}\ \AA^{-1}}$)")
        ax.set_title(f"Absolute Flux Calibration ({actual_mode.capitalize()} Scaling)")
        ax.legend()
        plt.tight_layout()
        eff_prefix = plot_prefix if plot_prefix is not None else respc_dict.get("plot_prefix")
        hdr = respc_dict.get("header") if isinstance(respc_dict.get("header"), fits.Header) else None
        prefix = resolve_plot_prefix(
            grism=respc_dict.get("grism"), header=hdr, plot_prefix=eff_prefix
        )
        save_diagnostic_plot(fig, "flux_calibrated", plot_dir=plot_dir, prefix=prefix)
        plt.show()

    # FIX 2: Copy header so callers' respc_dict["header"] is never mutated in place
    out_hdr = (
        respc_dict["header"].copy()
        if isinstance(respc_dict.get("header"), fits.Header)
        else respc_dict.get("header")
    )

    result = {
        "wavelength": wave, "flux": flc_flux, "error": flc_err, "sky": flc_sky,
        "header": out_hdr, "scale_array": sfactor_array,
        "bands_used": bands, "mags_used": [float(m) for m in mags],
        "scale_mode": actual_mode,
        "phot_rel_err": phot_rel_err,
    }
    if "quality" in respc_dict:
        result["quality"] = respc_dict["quality"]
    return result


# =============================================================================
# 4a. OPTIONAL ABSOLUTE CALIBRATION: ASK FOR V / ZTF-r, ELSE STAY ON COUNT SCALE
# =============================================================================
_BAND_ALIASES = {"ztfr": "ZTF-r", "ztfg": "ZTF-g", "ztfi": "ZTF-i",
                 "zr": "ZTF-r", "zg": "ZTF-g", "zi": "ZTF-i"}


def _normalize_band(text):
    key = str(text).strip().lower().replace(" ", "").replace("_", "-")
    lookup = {k.lower(): k for k in ZP_FLUX_DICT}
    lookup.update(_BAND_ALIASES)
    return lookup.get(key)


def _coerce_photometry(preset):
    """Accept {"V": 15.3}, {"V": (15.3, 0.03)} or [("ZTF-r", 15.1, 0.03), ...]."""
    items = (list(preset.items()) if isinstance(preset, dict)
             else [(p[0], p[1:]) for p in preset])
    bands, mags, errs = [], [], []
    for band, val in items:
        name = _normalize_band(band)
        vals = np.atleast_1d(np.asarray(val, dtype=object)).tolist()
        try:
            mag = float(vals[0])
            err = float(vals[1]) if len(vals) > 1 and vals[1] is not None else DEFAULT_MAG_ERR
        except (TypeError, ValueError, IndexError):
            name = None
        if name is None or not np.isfinite(mag):
            print(f"  [Photometry] Ignoring unusable entry for band {band!r}.")
            continue
        bands.append(name)
        mags.append(mag)
        errs.append(err if err > 0 else DEFAULT_MAG_ERR)
    return (bands, mags, errs) if bands else None


def get_photometry(photometry=None, interactive=False):
    """Return (bands, mags, mag_errs) or None."""
    if photometry:
        return _coerce_photometry(photometry)
    if not interactive:
        return None

    print("\n[Photometry] Absolute flux calibration needs a magnitude of the science "
          "target taken close in time to the spectrum.")
    print("  Enter the band: V or ZTF-r (other keys of ZP_FLUX_DICT also work).")
    print("  ZTF magnitudes are taken as AB; Bessell and Gaia as Vega.")
    print("  Press Enter at the band prompt to skip and stay on the count scale.")
    bands, mags, errs = [], [], []
    while True:
        ans = _ask("  Band" + (" (Enter to finish): " if bands else " (Enter to skip): "), True)
        if ans is None:
            break
        band = _normalize_band(ans)
        if band is None:
            print(f"  Unknown band '{ans}'. Options: {', '.join(ZP_FLUX_DICT)}")
            continue
        if band in bands:
            print(f"  {band} already entered.")
            continue
        try:
            mag = float(_ask(f"  {band} magnitude: ", True))
            if not np.isfinite(mag):
                raise ValueError
        except (TypeError, ValueError):
            print("  That is not a valid magnitude.")
            continue
        err_txt = _ask(f"  {band} uncertainty [{DEFAULT_MAG_ERR}]: ", True)
        try:
            err = float(err_txt) if err_txt else DEFAULT_MAG_ERR
        except ValueError:
            print(f"  Invalid uncertainty, using {DEFAULT_MAG_ERR}.")
            err = DEFAULT_MAG_ERR
        bands.append(band)
        mags.append(mag)
        errs.append(err if err > 0 else DEFAULT_MAG_ERR)
    return (bands, mags, errs) if bands else None


def _stay_relative(respc_result):
    """Result dict for a spectrum that stays on the relative count scale."""
    # FIX 2: Copy header instead of mutating respc_result["header"] in place
    hdr = (
        respc_result["header"].copy()
        if isinstance(respc_result.get("header"), fits.Header)
        else respc_result.get("header")
    )
    if isinstance(hdr, fits.Header):
        hdr["CALMODE"] = ("RELATIVE", "Counts/s, shape-corrected; not absolute")
    out = dict(respc_result)
    out["header"] = hdr
    out.update(absolute_calibration=False, flux_unit="relative counts/s")
    return out


def finalize_flux_calibration(respc_result, photometry=None, interactive=False,
                              mode="constant", plot=True,
                              continuum_window=350, linear_extrapolate=False,
                              plot_dir="plots", plot_prefix=None):
    """Absolute calibration if a usable magnitude exists, else keep the count scale."""
    phot = get_photometry(photometry, interactive=interactive)

    if phot is not None:
        bands, mags, errs = phot
        lo, hi = _usable_range(respc_result.get("mask_ranges"))
        keep = [lo <= ZP_WAVE_DICT[b] <= hi for b in bands]
        for b, k in zip(bands, keep):
            if not k:
                print(f"  [Photometry] {b} ({ZP_WAVE_DICT[b]:.0f} A) is outside the usable "
                      f"range {lo}-{hi} A of this setup; ignoring it.")
        bands = [b for b, k in zip(bands, keep) if k]
        mags = [m for m, k in zip(mags, keep) if k]
        errs = [e for e, k in zip(errs, keep) if k]
        phot = (bands, mags, errs) if bands else None

    if phot is None:
        print("\n[Photometry] No usable magnitude -> output stays on the RELATIVE "
              "(response-corrected counts/s) scale; no absolute flux scaling applied.")
        return _stay_relative(respc_result)

    bands, mags, errs = phot
    try:
        result = calibrate_flux_with_photometry(
            respc_result, bands, mags, errs, mode=mode, plot=plot,
            continuum_window=continuum_window, linear_extrapolate=linear_extrapolate,
            plot_dir=plot_dir, plot_prefix=plot_prefix,
        )
    except ValueError as exc:
        print(f"\n[Photometry] Absolute calibration failed: {exc}")
        print("  -> output stays on the RELATIVE count scale. See the continuum "
              "values printed above for the cause.")
        return _stay_relative(respc_result)

    result.update(
        grism=respc_result.get("grism"),
        mask_ranges=respc_result.get("mask_ranges"),
        response_curve=respc_result.get("response_curve"),
        absolute_calibration=True,
        flux_unit="1e-15 erg/(cm2 s Angstrom)",
    )
    if result["response_curve"] is None:
        del result["response_curve"]

    # FIX 2 & 3: Write to copied result["header"] and record actual scale_mode
    out_hdr = result["header"]
    if isinstance(out_hdr, fits.Header):
        out_hdr["CALMODE"] = ("ABSOLUTE", "Scaled to photometry, 1e-15 erg/s/cm2/A")
        out_hdr["PHOTBAND"] = (",".join(result["bands_used"]), "Bands used for flux scaling")
        out_hdr["PHOTMAGS"] = (",".join(f"{m:.3f}" for m in result["mags_used"]), "Magnitudes used")
        out_hdr["PHOTSCAL"] = (result["scale_mode"], "Scaling mode: constant or linear")
        if result.get("phot_rel_err") is not None:
            out_hdr["PHOTERR"] = (
                round(float(result["phot_rel_err"]), 4),
                "Fractional photometric zero-point uncertainty",
            )
    return result


# =============================================================================
# 5. OUTPUT
# =============================================================================
def save_flux_calibrated_spectrum(result, output_file, reduced_by="spectrotools"):
    """Save a response-corrected or flux-calibrated 1D spectrum as a FITS table."""
    primary_header = result["header"].copy()
    primary_header["HISTORY"] = "Instrument response / flux calibration applied"
    primary_header["REDUCEBY"] = (reduced_by, "Pipeline reduction author")
    primary_header["DATE-FCL"] = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "UTC output creation date"
    )
    for key in ("NAXIS1", "NAXIS2", "NAXIS3", "NAXIS4", "BZERO", "BSCALE"):
        if key in primary_header:
            del primary_header[key]

    primary_hdu = fits.PrimaryHDU(header=primary_header)
    flux_unit = result.get("flux_unit") or (
        "relative counts/s" if result.get("normalize_response", True)
        else "erg/(cm2 s Angstrom)"
    )
    columns = [
        fits.Column(name="WAVELENGTH", format="D", unit="Angstrom",
                    array=np.asarray(result["wavelength"], dtype=float)),
        fits.Column(name="FLUX", format="D", unit=flux_unit,
                    array=np.asarray(result["flux"], dtype=float)),
        fits.Column(name="FLUX_ERROR", format="D", unit=flux_unit,
                    array=np.asarray(result["error"], dtype=float)),
        fits.Column(name="SKY", format="D", unit=flux_unit,
                    array=np.asarray(result["sky"], dtype=float)),
    ]
    if "response_curve" in result:
        columns.append(
            fits.Column(name="INST_RESP", format="D", unit="response",
                        array=np.asarray(result["response_curve"], dtype=float))
        )
    if "quality" in result:
        columns.append(
            fits.Column(name="QUALITY", format="I",
                        array=np.asarray(result["quality"], dtype=np.int16))
        )
    table_hdu = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    fits.HDUList([primary_hdu, table_hdu]).writeto(output_file, overwrite=True)
    print(f"Saved spectrum to: {output_file}")
    return output_file
