import os
from astropy.io import fits
from datetime import datetime

def save_calibrated_spectrum(calibrated_dict, raw_science_file, output_file=None):
    """
    Saves the 1D wavelength-calibrated spectrum as a FITS Binary Table,
    preserving the original raw science header metadata.
    
    Parameters:
    -----------
    calibrated_dict : dict
        The output dictionary from run_wavelength_calibration containing 
        'wavelength', 'flux', 'error', and 'sky' arrays.
    raw_science_file : str
        Filename of the original raw science FITS file to copy the header from.
    output_file : str (optional)
        Desired output filename. If None, appends '_wavecalibrated.fits' to the raw name.
    """
   
    if output_file is None:
        output_file = raw_science_file[:-5] + '_wavecalibrated.fits'
        
    print(f"Reading header metadata from raw science frame: {raw_science_file}")
    with fits.open(raw_science_file) as hdul:
        # Copy the primary header
        primary_header = hdul[0].header.copy()
        
    # Update header history and metadata to document the reduction steps
    primary_header["HISTORY"] = "1D Wavelength calibrated spectrum created"
    primary_header["DATE-RED"] = (datetime.utcnow().isoformat(), "UTC pipeline reduction date")
    
    # Remove old 2D array keys if they exist in the primary header
    for key in ["NAXIS3", "NAXIS4", "BZERO", "BSCALE"]:
        if key in primary_header:
            del primary_header[key]
            
    # Create the Primary HDU (contains the header metadata, but data is empty)
    primary_hdu = fits.PrimaryHDU(header=primary_header)
    
    # Define the columns for the Binary Table
    print("Building 1D spectrum data columns...")
    col_wave = fits.Column(name='WAVELENGTH', format='E', unit='Angstrom', array=calibrated_dict['wavelength'])
    col_flux = fits.Column(name='FLUX', format='E', unit='Counts', array=calibrated_dict['flux'])
    col_err  = fits.Column(name='FLUX_ERROR', format='E', unit='Counts', array=calibrated_dict['error'])
    col_sky  = fits.Column(name='SKY', format='E', unit='Counts', array=calibrated_dict['sky'])
    
    # Combine columns into a table HDU
    table_hdu = fits.BinTableHDU.from_columns([col_wave, col_flux, col_err, col_sky], name='SPECTRUM')
    
    # Merge them into a Multi-Extension FITS (MEF) object
    hdul_output = fits.HDUList([primary_hdu, table_hdu])
    
    # Write to disk
    hdul_output.writeto(output_file, overwrite=True)
    print(f"Successfully saved finalized spectrum to: {output_file}")
    
    return output_file
