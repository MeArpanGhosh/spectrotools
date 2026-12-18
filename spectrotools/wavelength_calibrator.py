from pathlib import Path
import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import chebyshev as _cheb
from numpy.polynomial import legendre as _leg
from scipy.interpolate import InterpolatedUnivariateSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.signal import correlate, correlation_lags

from .report_logger import resolve_plot_prefix, save_diagnostic_plot

try:
    from skimage.registration import phase_cross_correlation as _skimage_phase_xcorr
except ImportError:
    _skimage_phase_xcorr = None

_C_KMS = 299792.458  # speed of light in km/s
_LEGENDRE_METHOD_RE = re.compile(r"^l([pvw]+)(\d+)$")
_POLY_METHOD_RE = re.compile(r"^([pc])(\d+)$")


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


# =============================================================================
# NON-INTERACTIVE DISPERSION RE-CALIBRATION HELPERS
# =============================================================================
def scale_interval_m1top1(x, a, b, inverse_scale=False):
    """Linearly map values between ``[a, b]`` and ``[-1, 1]``."""
    x_arr = np.asarray(x, dtype=float)
    a_val = float(a)
    b_val = float(b)
    if b_val == a_val:
        raise ValueError("Interval bounds a and b must be distinct.")
    if inverse_scale:
        res = 0.5 * (x_arr + 1.0) * (b_val - a_val) + a_val
    else:
        res = 2.0 * (x_arr - a_val) / (b_val - a_val) - 1.0
    return float(res) if np.isscalar(x) else res


def _mulx_legendre_col(col):
    """Multiply a fixed-length Legendre coefficient vector by ``x`` without trimming."""
    out = np.zeros_like(col, dtype=float)
    m = np.arange(len(col) - 1, dtype=float)
    out[1:] += col[:-1] * (m + 1.0) / (2.0 * m + 1.0)
    m_pos = np.arange(1, len(col), dtype=float)
    out[:-1] += col[1:] * m_pos / (2.0 * m_pos + 1.0)
    return out


def LCTransformMatrixP(p, deg=6):
    """Build the ``(deg+1, deg+1)`` Legendre shift matrix for ``x -> x + p``."""
    deg = int(deg)
    if deg < 0:
        raise ValueError("deg must be a non-negative integer.")
    p_val = float(p)
    if p_val == 0.0:
        return np.eye(deg + 1, dtype=float)

    mat = np.zeros((deg + 1, deg + 1), dtype=float)
    mat[0, 0] = 1.0
    if deg >= 1:
        mat[0, 1] = p_val
        mat[1, 1] = 1.0
    for n in range(1, deg):
        xp = _mulx_legendre_col(mat[:, n]) + p_val * mat[:, n]
        mat[:, n + 1] = ((2.0 * n + 1.0) * xp - n * mat[:, n - 1]) / (n + 1.0)
    return mat


def _legendre_scale_matrix(scale, deg):
    """Build the ``(deg+1, deg+1)`` Legendre stretch matrix for ``x -> scale * x``."""
    s_val = float(scale)
    if s_val == 1.0:
        return np.eye(deg + 1, dtype=float)

    mat = np.zeros((deg + 1, deg + 1), dtype=float)
    mat[0, 0] = 1.0
    if deg >= 1:
        mat[1, 1] = s_val
    for n in range(1, deg):
        xm = _mulx_legendre_col(mat[:, n])
        mat[:, n + 1] = ((2.0 * n + 1.0) * s_val * xm - n * mat[:, n - 1]) / (n + 1.0)
    return mat


def update_coeffs_with_defaults(coeffs, defaultParamDic=None):
    """Merge ``coeffs`` onto a shallow copy of ``defaultParamDic`` without mutating inputs."""
    base = dict(defaultParamDic) if defaultParamDic is not None else {}
    merged = {}
    for k, v in base.items():
        merged[k] = np.array(v, dtype=float, copy=True) if isinstance(v, np.ndarray) else v
    if "p" not in merged:
        merged["p"] = 0.0
    if "v" not in merged:
        merged["v"] = 0.0
    if "w" not in merged:
        merged["w"] = 0.0

    if coeffs is None:
        return merged
    if isinstance(coeffs, dict):
        for k, v in coeffs.items():
            merged[k] = np.array(v, dtype=float, copy=True) if isinstance(v, np.ndarray) else v
        return merged

    raise TypeError("coeffs must be a dict mapping parameter names to values, or None.")


def TransformLegendreCoeffs(LC, PVWdic, normP=False):
    """Transform Legendre coefficients ``LC`` using ``{'p', 'v', 'w'}`` parameters."""
    lc = np.asarray(LC, dtype=float).copy()
    if lc.ndim != 1 or lc.size == 0:
        raise ValueError("LC must be a non-empty 1D sequence of Legendre coefficients.")
    deg = lc.size - 1
    pvw = update_coeffs_with_defaults(PVWdic)

    p_val = float(pvw.get("p", 0.0))
    v_val = float(pvw.get("v", 0.0))
    w_val = pvw.get("w", 0.0)

    # Apply additive dispersion warp w before coordinate shift/stretch
    if w_val is not None:
        w_arr = np.asarray(w_val, dtype=float)
        if w_arr.ndim == 0:
            lc[0] += float(w_arr)
        elif w_arr.shape == lc.shape:
            lc = lc + w_arr
        else:
            raise ValueError(
                f"w shape {w_arr.shape} is incompatible with LC shape {lc.shape}."
            )

    if p_val != 0.0:
        lc = LCTransformMatrixP(p_val, deg=deg) @ lc
    if v_val != 0.0:
        lc = _legendre_scale_matrix(1.0 + v_val / _C_KMS, deg=deg) @ lc

    if normP:
        norm = float(np.linalg.norm(lc))
        if norm > 0.0:
            lc = lc / norm
    return lc


def _unpack_params(params):
    """Allow callers to pass parameters either unpacked or as a single sequence."""
    if len(params) == 1 and isinstance(params[0], (list, tuple, np.ndarray)):
        return np.asarray(params[0], dtype=float).ravel()
    return np.asarray(params, dtype=float).ravel()


def _eval_transformed_coords(n_pixels, param_arr, method="p", scalepixel=True):
    """Evaluate transformed pixel sampling coordinates for ``'p'``, ``'c'``, ``'v'``, ``'x'``."""
    x = np.arange(n_pixels, dtype=float)
    if method == "p":
        if scalepixel:
            u = scale_interval_m1top1(x, 0.0, float(n_pixels - 1))
            u_new = np.polyval(param_arr, u)
            return scale_interval_m1top1(u_new, 0.0, float(n_pixels - 1), inverse_scale=True)
        return np.polyval(param_arr, x)
    if method == "c":
        if scalepixel:
            u = scale_interval_m1top1(x, 0.0, float(n_pixels - 1))
            u_new = _cheb.chebval(u, param_arr)
            return scale_interval_m1top1(u_new, 0.0, float(n_pixels - 1), inverse_scale=True)
        return _cheb.chebval(x, param_arr)
    if method == "v":
        if param_arr.size < 1:
            raise ValueError("Method 'v' requires 1 velocity parameter (km/s).")
        return x * (1.0 + float(param_arr[0]) / _C_KMS)
    if method == "x":
        if param_arr.size < 2:
            raise ValueError("Method 'x' requires 2 parameters: (velocity_kms, pixel_shift).")
        return x * (1.0 + float(param_arr[0]) / _C_KMS) + float(param_arr[1])
    raise ValueError(f"Unsupported method {method!r}. Expected 'p', 'c', 'v', or 'x'.")


def transformed_spectrum(FluxSpec, *params, **kwargs):
    """Resample ``FluxSpec`` under coordinate transform ``method`` ('p', 'c', 'v', or 'x')."""
    flux = np.asarray(FluxSpec, dtype=float)
    if flux.ndim != 1 or flux.size < 2:
        raise ValueError("FluxSpec must be a 1D array with at least 2 elements.")

    method = str(kwargs.get("method", "p")).lower()
    scalepixel = bool(kwargs.get("scalepixel", True))
    spline = kwargs.get("_spline")

    param_arr = _unpack_params(params)
    x_new = _eval_transformed_coords(flux.size, param_arr, method=method, scalepixel=scalepixel)

    if spline is None:
        x = np.arange(flux.size, dtype=float)
        spline = InterpolatedUnivariateSpline(x, flux, k=min(3, flux.size - 1), ext=3)
    return spline(x_new)


def _legendre_w_indices(flags, ldeg):
    """Return non-redundant Legendre coefficient indices fitted for 'w' given active flags."""
    if "w" not in flags:
        return []
    if "p" not in flags and "v" not in flags:
        return list(range(0, ldeg + 1))
    if "p" in flags and "v" not in flags:
        return list(range(1, ldeg + 1))
    if "v" in flags and "p" not in flags:
        return [0] + list(range(2, ldeg + 1)) if ldeg >= 1 else [0]
    return list(range(2, ldeg + 1))


def _unpack_legendre_params(params, flags, ldeg, default_dic):
    """Map flat optimizer vector into a PVW parameter dict without mutating defaults."""
    base_dic = dict(default_dic) if default_dic is not None else {}
    w_default = np.asarray(base_dic.get("w", np.zeros(ldeg + 1, dtype=float)), dtype=float)
    if w_default.ndim == 0:
        w_vec = np.zeros(ldeg + 1, dtype=float)
        w_vec[0] = float(w_default)
    elif w_default.size == ldeg + 1:
        w_vec = w_default.copy()
    else:
        raise ValueError(f"defaultParamDic['w'] length {w_default.size} != ldeg + 1 ({ldeg + 1}).")

    coeffs = {}
    idx = 0
    if "p" in flags:
        coeffs["p"] = float(params[idx])
        idx += 1
    if "v" in flags:
        coeffs["v"] = float(params[idx])
        idx += 1
    if "w" in flags:
        w_indices = _legendre_w_indices(flags, ldeg)
        for wi in w_indices:
            w_vec[wi] = float(params[idx])
            idx += 1
        coeffs["w"] = w_vec

    return update_coeffs_with_defaults(coeffs, base_dic)


def errorfunc_tominimise(
    params,
    SpectrumY,
    RefSpectrum,
    sigma=None,
    Reg=0.0,
    defaultParamDic=None,
    **kwargs,
):
    """Residual vector for regularized Legendre dispersion transform fitting."""
    ldeg = int(kwargs["ldeg"])
    flags = kwargs.get("flags", "pw")
    scalepixel = bool(kwargs.get("scalepixel", True))
    normP = bool(kwargs.get("normP", False))

    default_copy = dict(defaultParamDic) if defaultParamDic is not None else {}
    pvw = _unpack_legendre_params(params, flags, ldeg, default_copy)

    base_lc = kwargs.get("base_lc")
    if base_lc is None:
        if "LC" in default_copy:
            base_lc = np.asarray(default_copy["LC"], dtype=float)
        else:
            base_lc = np.zeros(ldeg + 1, dtype=float)
            if ldeg >= 1:
                base_lc[1] = 1.0

    lc_transformed = TransformLegendreCoeffs(base_lc, pvw, normP=normP)

    ref_arr = np.asarray(RefSpectrum, dtype=float)
    n_pix = ref_arr.size
    u = kwargs.get("u")
    if u is None:
        x_grid = np.arange(n_pix, dtype=float)
        u = scale_interval_m1top1(x_grid, 0.0, float(n_pix - 1)) if scalepixel else x_grid

    u_new = _leg.legval(u, lc_transformed)
    x_new = (
        scale_interval_m1top1(u_new, 0.0, float(n_pix - 1), inverse_scale=True)
        if scalepixel
        else u_new
    )

    spline = kwargs.get("_spline")
    if spline is None:
        y_arr = np.asarray(SpectrumY, dtype=float)
        spline = InterpolatedUnivariateSpline(
            np.arange(y_arr.size, dtype=float), y_arr, k=min(3, y_arr.size - 1), ext=3
        )
    model = spline(x_new)

    sigma_arr = 1.0 if sigma is None else np.asarray(sigma, dtype=float)
    residuals = (ref_arr - model) / sigma_arr

    reg_val = float(Reg)
    if reg_val > 0.0:
        x0_ref = kwargs.get("reg_ref")
        if x0_ref is None:
            x0_ref = np.zeros_like(params, dtype=float)
        penalty = np.sqrt(reg_val) * (np.asarray(params, dtype=float) - x0_ref)
        residuals = np.concatenate([residuals, penalty])

    return residuals


def _calculate_cov_matrix_from_scipy_lsq(fitoutput):
    """Estimate parameter covariance matrix from ``scipy.optimize.least_squares`` output."""
    jac = np.asarray(fitoutput.jac, dtype=float)
    fun = np.asarray(fitoutput.fun, dtype=float)
    n_res, n_par = jac.shape
    dof = max(1, n_res - n_par)
    residual_var = float(np.sum(fun ** 2)) / dof

    _, svals, vt = np.linalg.svd(jac, full_matrices=False)
    if svals.size == 0 or svals[0] <= 0.0:
        return np.full((n_par, n_par), np.nan, dtype=float)
    thresh = np.finfo(float).eps * max(jac.shape) * svals[0]
    keep = svals > thresh
    if not np.any(keep):
        return np.full((n_par, n_par), np.nan, dtype=float)
    svals = svals[keep]
    vt = vt[keep]
    return np.dot(vt.T / (svals ** 2), vt) * residual_var


def _parse_recal_method(method):
    """Parse dispersion method string into (kind, flags, degree)."""
    text = str(method).strip().lower()
    if text in ("v", "x"):
        return text, text, None
    poly_match = _POLY_METHOD_RE.match(text)
    if poly_match:
        return poly_match.group(1), poly_match.group(1), int(poly_match.group(2))
    leg_match = _LEGENDRE_METHOD_RE.match(text)
    if leg_match:
        flags = leg_match.group(1)
        if len(set(flags)) != len(flags):
            raise ValueError(f"Duplicate flags in Legendre method {method!r}.")
        ldeg = int(leg_match.group(2))
        if ldeg < 1:
            raise ValueError(f"Legendre degree must be >= 1, got {ldeg}.")
        if "p" in flags and "v" in flags and "w" in flags and ldeg < 2:
            raise ValueError(f"Method {method!r} requires degree >= 2.")
        return "l", flags, ldeg
    raise ValueError(
        f"Unsupported recalibration method {method!r}. Expected 'pN', 'cN', 'v', 'x', "
        "or 'l[p][v][w]N' (e.g. 'p3', 'c3', 'lpw3')."
    )


def _normalized_xcorr_lags(shifted_spec, reference_spec):
    """Return ``(correlation, lags)`` for z-score normalized 1D cross-correlation."""
    s = np.asarray(shifted_spec, dtype=float)
    r = np.asarray(reference_spec, dtype=float)
    s_std = float(np.std(s))
    r_std = float(np.std(r))
    if s_std <= 0.0 or r_std <= 0.0:
        return None, None
    s_norm = (s - np.mean(s)) / s_std
    r_norm = (r - np.mean(r)) / r_std
    return correlate(s_norm, r_norm, mode="same"), correlation_lags(s_norm.size, r_norm.size, mode="same")


def _estimate_coarse_shift(shifted_spec, reference_spec):
    """Fast cross-correlation integer lag (positive = shifted_spec moved right)."""
    corr, lags = _normalized_xcorr_lags(shifted_spec, reference_spec)
    if corr is None:
        return 0.0
    return float(lags[int(np.argmax(corr))])


def _default_guess_for_method(kind, flags, deg, n_pixels, pix_shift=0.0, scalepixel=True, default_dic=None):
    """Construct an identity or coarse-shift-seeded initial parameter vector."""
    if kind == "p":
        guess = np.zeros(deg + 1, dtype=float)
        if deg >= 1:
            guess[-2] = 1.0
        guess[-1] = (2.0 * pix_shift / float(n_pixels - 1)) if scalepixel else pix_shift
        return guess
    if kind == "c":
        guess = np.zeros(deg + 1, dtype=float)
        if deg >= 1:
            guess[1] = 1.0
        guess[0] = (2.0 * pix_shift / float(n_pixels - 1)) if scalepixel else pix_shift
        return guess
    if kind == "v":
        return np.array([0.0], dtype=float)
    if kind == "x":
        return np.array([0.0, float(pix_shift)], dtype=float)

    base_dic = dict(default_dic) if default_dic is not None else {}
    vals = []
    if "p" in flags:
        p_init = base_dic.get("p")
        if p_init is None:
            p_init = (2.0 * pix_shift / float(n_pixels - 1)) if scalepixel else pix_shift
        vals.append(float(p_init))
    if "v" in flags:
        vals.append(float(base_dic.get("v", 0.0)))
    if "w" in flags:
        w_indices = _legendre_w_indices(flags, deg)
        w_def = np.asarray(base_dic.get("w", np.zeros(deg + 1, dtype=float)), dtype=float)
        if w_def.ndim == 0:
            w_arr = np.zeros(deg + 1, dtype=float)
            w_arr[0] = float(w_def)
        else:
            w_arr = w_def.copy()
        if "p" not in flags and 0 in w_indices and "w" not in base_dic:
            w_arr[0] = (2.0 * pix_shift / float(n_pixels - 1)) if scalepixel else pix_shift
        for wi in w_indices:
            vals.append(float(w_arr[wi]))
    return np.asarray(vals, dtype=float)


def _evaluate_dispersion_mapping(pixels, params, method="p3", defaultParamDic=None, scalepixel=True):
    """Evaluate the fitted dispersion coordinate transformation on pixel indices."""
    pix = np.asarray(pixels, dtype=float)
    n_pix = pix.size
    kind, flags, deg = _parse_recal_method(method)
    param_arr = np.asarray(params, dtype=float).ravel()

    if kind in ("p", "c", "v", "x"):
        return _eval_transformed_coords(n_pix, param_arr, method=kind, scalepixel=scalepixel)

    default_copy = dict(defaultParamDic) if defaultParamDic is not None else {}
    pvw = _unpack_legendre_params(param_arr, flags, deg, default_copy)
    base_lc = default_copy.get("LC")
    if base_lc is None:
        base_lc = np.zeros(deg + 1, dtype=float)
        base_lc[1] = 1.0
    lc_tr = TransformLegendreCoeffs(base_lc, pvw)
    u = scale_interval_m1top1(pix, 0.0, float(n_pix - 1)) if scalepixel else pix
    u_new = _leg.legval(u, lc_tr)
    return scale_interval_m1top1(u_new, 0.0, float(n_pix - 1), inverse_scale=True) if scalepixel else u_new


def ReCalibrateDispersionSolution(
    SpectrumY,
    RefSpectrum,
    method="p3",
    initial_guess=None,
    sigma=None,
    cov=False,
    Reg=0,
    defaultParamDic=None,
    scalepixel=True,
):
    """Fit a dispersion transformation aligning ``SpectrumY`` onto ``RefSpectrum``."""
    y_arr = np.asarray(SpectrumY, dtype=float)
    ref_arr = np.asarray(RefSpectrum, dtype=float)
    if y_arr.ndim != 1 or ref_arr.ndim != 1 or y_arr.size != ref_arr.size:
        raise ValueError("SpectrumY and RefSpectrum must be equal-length 1D arrays.")
    if y_arr.size < 2:
        raise ValueError("Spectra must contain at least 2 pixels.")

    n_pix = y_arr.size
    if sigma is not None:
        sigma_arr = np.asarray(sigma, dtype=float)
        if sigma_arr.shape != y_arr.shape or np.any(~np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0):
            raise ValueError("sigma must be a finite positive 1D array matching SpectrumY.")
    else:
        sigma_arr = None

    kind, flags, deg = _parse_recal_method(method)
    x_grid = np.arange(n_pix, dtype=float)
    spline_y = InterpolatedUnivariateSpline(x_grid, y_arr, k=min(3, n_pix - 1), ext=3)
    default_copy = dict(defaultParamDic) if defaultParamDic is not None else None

    if kind == "l":
        u = scale_interval_m1top1(x_grid, 0.0, float(n_pix - 1)) if scalepixel else x_grid
        base_lc = (
            np.asarray(default_copy["LC"], dtype=float)
            if (default_copy is not None and "LC" in default_copy)
            else np.eye(1, deg + 1, k=1, dtype=float).ravel()
        )
        lsq_kwargs = {
            "ldeg": deg,
            "flags": flags,
            "scalepixel": scalepixel,
            "u": u,
            "base_lc": base_lc,
            "_spline": spline_y,
        }

        def _obj(prm):
            return errorfunc_tominimise(
                prm, y_arr, ref_arr, sigma=sigma_arr, Reg=Reg,
                defaultParamDic=default_copy, **lsq_kwargs
            )
    else:
        def _obj(prm):
            model = transformed_spectrum(
                y_arr, *prm, method=kind, scalepixel=scalepixel, _spline=spline_y
            )
            res = ref_arr - model
            return res / sigma_arr if sigma_arr is not None else res

    if initial_guess is not None:
        x0 = np.asarray(initial_guess, dtype=float).ravel()
    else:
        zero_guess = _default_guess_for_method(
            kind, flags, deg, n_pix, pix_shift=0.0, scalepixel=scalepixel, default_dic=default_copy
        )
        coarse_shift = _estimate_coarse_shift(y_arr, ref_arr)
        if coarse_shift != 0.0 and kind != "v":
            shifted_guess = _default_guess_for_method(
                kind, flags, deg, n_pix, pix_shift=coarse_shift,
                scalepixel=scalepixel, default_dic=default_copy,
            )
            cost_zero = float(np.sum(_obj(zero_guess) ** 2))
            cost_shifted = float(np.sum(_obj(shifted_guess) ** 2))
            x0 = shifted_guess if cost_shifted < cost_zero else zero_guess
        else:
            x0 = zero_guess

    if kind == "l":
        reg_ref = _default_guess_for_method(
            kind, flags, deg, n_pix, pix_shift=0.0, scalepixel=scalepixel, default_dic=default_copy
        )
        lsq_kwargs["reg_ref"] = reg_ref
        fitoutput = least_squares(
            errorfunc_tominimise,
            x0,
            args=(y_arr, ref_arr, sigma_arr, Reg, default_copy),
            kwargs=lsq_kwargs,
            x_scale="jac",
        )
    else:
        fitoutput = least_squares(_obj, x0, x_scale="jac")

    if cov:
        return fitoutput.x, _calculate_cov_matrix_from_scipy_lsq(fitoutput)
    return fitoutput.x


def calculate_pixshift_with_phase_cross_correlation(
    shifted_spec, reference_spec, upsample_factor=10
):
    """Sub-pixel shift of ``shifted_spec`` relative to ``reference_spec`` (positive = shifted right)."""
    shifted = np.asarray(shifted_spec, dtype=float)
    reference = np.asarray(reference_spec, dtype=float)
    if shifted.ndim != 1 or reference.ndim != 1:
        raise ValueError("shifted_spec and reference_spec must be 1D arrays.")
    if shifted.size != reference.size:
        raise ValueError("shifted_spec and reference_spec must have the same length.")

    s_std = float(np.std(shifted))
    r_std = float(np.std(reference))
    if s_std <= 0.0 or r_std <= 0.0:
        return 0.0

    if _skimage_phase_xcorr is None:
        warnings.warn(
            "scikit-image is not installed; falling back to parabolic integer cross-correlation "
            "for sub-pixel shift estimation. Install scikit-image for phase cross-correlation.",
            ImportWarning,
            stacklevel=2,
        )
        corr, lags = _normalized_xcorr_lags(shifted, reference)
        if corr is None:
            return 0.0
        idx = int(np.argmax(corr))
        delta = 0.0
        if 0 < idx < corr.size - 1:
            denom = 2.0 * (corr[idx - 1] - 2.0 * corr[idx] + corr[idx + 1])
            if denom != 0.0:
                delta = float(np.clip((corr[idx - 1] - corr[idx + 1]) / denom, -0.5, 0.5))
        return float(lags[idx]) + delta

    s_norm = (shifted - np.mean(shifted)) / s_std
    r_norm = (reference - np.mean(reference)) / r_std
    shift, _, _ = _skimage_phase_xcorr(s_norm, r_norm, upsample_factor=int(upsample_factor))
    return float(shift[0])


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


def _compute_recalibrated_pixel_shift(
    ref_arc_flux,
    night_arc_flux,
    prealign_shift,
    recal_method="p3",
    Reg=0,
):
    """Refine a rigid flexure shift into a pixel-dependent shift array using ``ReCalibrateDispersionSolution``."""
    ref_arr = np.asarray(ref_arc_flux, dtype=float)
    night_arr = np.asarray(night_arc_flux, dtype=float)
    pixels = np.arange(night_arr.size, dtype=float)

    if recal_method is None or ref_arr.size != night_arr.size:
        return prealign_shift

    ref_std = float(np.std(ref_arr))
    night_std = float(np.std(night_arr))
    if ref_std <= 0.0 or night_std <= 0.0:
        return prealign_shift

    ref_norm = (ref_arr - np.mean(ref_arr)) / ref_std
    night_norm = (night_arr - np.mean(night_arr)) / night_std

    kind, flags, deg = _parse_recal_method(recal_method)
    seed_guess = _default_guess_for_method(
        kind, flags, deg, night_arr.size, pix_shift=float(prealign_shift), scalepixel=True
    )
    recal_params = ReCalibrateDispersionSolution(
        night_norm,
        ref_norm,
        method=recal_method,
        initial_guess=seed_guess,
        Reg=Reg,
        scalepixel=True,
    )
    x_night_mapped = _evaluate_dispersion_mapping(
        pixels, recal_params, method=recal_method, scalepixel=True
    )

    if not np.all(np.isfinite(x_night_mapped)) or not np.all(np.diff(x_night_mapped) > 0.0):
        print(
            f"[Wavecal] WARNING: {recal_method!r} mapping was non-monotonic; "
            "falling back to rigid cross-correlation shift."
        )
        return prealign_shift

    # Invert monotonic mapping x_night(x_ref) -> x_ref(x_night) using PCHIP
    # (preserves monotonicity) and validate the resulting inverse grid.
    x_ref_for_night = PchipInterpolator(
        x_night_mapped, pixels, extrapolate=True
    )(pixels)
    if not np.all(np.isfinite(x_ref_for_night)) or not np.all(np.diff(x_ref_for_night) > 0.0):
        print(
            f"[Wavecal] WARNING: Inverted {recal_method!r} mapping was non-monotonic; "
            "falling back to rigid cross-correlation shift."
        )
        return prealign_shift
    return pixels - x_ref_for_night


def run_wavelength_calibration(
    night_flux_dict,
    grism=8,
    json_ref_path=None,
    ref_arc_flux_path=None,
    plot=True,
    plot_dir="plots",
    plot_prefix=None,
    recal_method="p3",
    use_phase_xcorr=False,
    upsample_factor=10,
    Reg=0,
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
    has_ref_arc = arc_path is not None and arc_path.exists()
    if has_ref_arc:
        ref_arc_flux = np.load(arc_path)
    else:
        print("Warning: Reference arc profile not found. Assuming zero initial shift.")
        ref_arc_flux = night_flux_dict["arc"]

    # 3. Extract the 1D night arrays
    night_arc_flux = np.asarray(night_flux_dict["arc"], dtype=float)
    science_flux = np.asarray(night_flux_dict["flux"], dtype=float)
    science_err = np.asarray(night_flux_dict["error"], dtype=float)
    sky = np.asarray(night_flux_dict["sky"], dtype=float)

    eff_prefix = plot_prefix if plot_prefix is not None else night_flux_dict.get("plot_prefix")
    prefix = resolve_plot_prefix(grism=grism, plot_prefix=eff_prefix)

    # 4. Calculate coarse flexure shift (always preserves arc_xcorr diagnostic plot)
    pixel_shift = calculate_nightly_shift(
        ref_arc_flux, night_arc_flux, plot=plot,
        grism=grism, plot_dir=plot_dir, plot_prefix=prefix,
    )
    prealign_shift = float(pixel_shift)
    if use_phase_xcorr and has_ref_arc and len(night_arc_flux) == len(ref_arc_flux):
        prealign_shift = calculate_pixshift_with_phase_cross_correlation(
            night_arc_flux, ref_arc_flux, upsample_factor=upsample_factor
        )
        print(
            f"Calculated instrumental flexure shift (phase xcorr): "
            f"{prealign_shift:+.3f} pixels (integer lag {pixel_shift:+d})"
        )
    else:
        print(f"Calculated instrumental flexure shift: {pixel_shift:+.2f} pixels")

    # 5. Optional full dispersion re-calibration
    if recal_method is not None and has_ref_arc:
        if len(night_arc_flux) != len(ref_arc_flux) or len(science_flux) != len(night_arc_flux):
            print(
                "[Wavecal] WARNING: Array length mismatch between science/night/reference arc "
                f"({len(science_flux)}/{len(night_arc_flux)}/{len(ref_arc_flux)}); "
                "using rigid cross-correlation shift."
            )
            effective_shift = prealign_shift
        else:
            effective_shift = _compute_recalibrated_pixel_shift(
                ref_arc_flux,
                night_arc_flux,
                prealign_shift=prealign_shift,
                recal_method=recal_method,
                Reg=Reg,
            )
            if isinstance(effective_shift, np.ndarray):
                print(
                    f"Dispersion re-calibration ({recal_method}): "
                    f"mean shift {np.mean(effective_shift):+.3f} px "
                    f"(range [{np.min(effective_shift):+.3f}, {np.max(effective_shift):+.3f}] px)"
                )
    else:
        effective_shift = prealign_shift

    # 6. Generate wavelength vector
    pixels = np.arange(len(science_flux))
    wavelengths = calibrate_wavelengths(pixels, ref_poly, effective_shift)

    print(f"Wavelength solution generated. Range: {wavelengths[0]:.2f}Å to {wavelengths[-1]:.2f}Å")

    # 7. Plot the calibrated science spectrum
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
