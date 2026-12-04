#!/usr/bin/env python3
"""
Standalone verification runner for spectrotools.flux_calibrator.
"""

from pathlib import Path
from spectrotools import flux_calibrator as fc


def main():
    # =========================================================================
    # 1. CONFIGURE YOUR TEST FILES HERE
    # =========================================================================
    STD_FITS     = Path("path/to/std_wavecalibrated.fits")
    SCI_FITS     = Path("path/to/sci_wavecalibrated.fits")
    CALSPEC_FITS = fc.DEFAULT_CALSPEC_FITS
    EXT_FILE     = fc.DEFAULT_EXT_FILE   # Set to None to skip extinction

    # Photometry options:
    #   - {"V": (15.82, 0.03)}                         -> single-band constant scaling
    #   - {"V": (15.82, 0.03), "ZTF-r": (15.10, 0.02)} -> 2-band weighted log-mean
    #   - None                                         -> stays on relative counts/s scale
    PHOTOMETRY   = None
    SCALE_MODE   = "constant"   # "constant" (default) or "linear"
    GRISM        = None         # None = auto-detect from GRISM header, or 7 / 8
    SHOW_PLOTS   = True
    INTERACTIVE  = True

    # =========================================================================
    # 2. RUN CALIBRATION CHAIN
    # =========================================================================
    resp = fc.build_instrument_response(
        std_input=str(STD_FITS),
        calspec_fits_path=str(CALSPEC_FITS),
        ext_file=str(EXT_FILE) if EXT_FILE else None,
        grism=GRISM,
        plot=SHOW_PLOTS,
        interactive=INTERACTIVE,
    )

    respc = fc.apply_response_correction(
        sci_input=str(SCI_FITS),
        resp_dict=resp,
        plot=SHOW_PLOTS,
        interactive=INTERACTIVE,
    )

    final = fc.finalize_flux_calibration(
        respc_result=respc,
        photometry=PHOTOMETRY,
        mode=SCALE_MODE,
        plot=SHOW_PLOTS,
        interactive=INTERACTIVE,
    )

    # Dynamically choose suffix based on whether absolute calibration succeeded
    suffix = "_fluxcal" if final["absolute_calibration"] else "_respc"
    out_fits = SCI_FITS.with_name(f"{SCI_FITS.stem}{suffix}.fits")

    fc.save_flux_calibrated_spectrum(
        final,
        output_file=str(out_fits),
        reduced_by="SpectroTools",
    )

    # =========================================================================
    # 3. VERIFICATION SUMMARY
    # =========================================================================
    print("\n--- Verification Summary ---")
    print(f"  respc header untouched (no CALMODE): {'CALMODE' not in respc['header']}")
    print(f"  final CALMODE                      : {final['header'].get('CALMODE')}")
    print(f"  final PHOTSCAL (actual mode used)  : {final['header'].get('PHOTSCAL')}")
    print(f"  final PHOTERR  (zero-point err)    : {final['header'].get('PHOTERR')}")
    print(f"  final PHOTBAND                     : {final['header'].get('PHOTBAND')}")
    print(f"  Output written to                  : {out_fits.resolve()}")


if __name__ == "__main__":
    main()
