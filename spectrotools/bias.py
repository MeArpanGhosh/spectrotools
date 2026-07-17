import ccdproc
import numpy as np
from astropy.nddata import CCDData
from astropy import units as u
from astropy.io import fits
from datetime import datetime
import matplotlib.pyplot as plt

def make_master_bias(files):

    frames=[]

    for f in files:
        frames.append(
            CCDData.read(
                f,
                unit=u.adu
            )
        )


    master = ccdproc.combine(
        frames,
        method="median",
        sigma_clip=True
    )

    # --------------------------------------------------
    # Statistics
    # --------------------------------------------------

    data = master.data

    ny, nx = data.shape
    npix = nx * ny

    bias_min = np.min(data)
    bias_max = np.max(data)
    bias_mean = np.mean(data)
    bias_median = np.median(data)
    bias_std = np.std(data)

    
    print("\nMaster Bias Statistics")
    print("-" * 50)
    print(f"Shape          : {ny} x {nx}")
    print(f"Total Pixels   : {npix:,}")
    print(f"Minimum        : {bias_min:.3f}")
    print(f"Maximum        : {bias_max:.3f}")
    print(f"Mean           : {bias_mean:.3f}")
    print(f"Median         : {bias_median:.3f}")
    print(f"Stand. Dev.    : {bias_std:.3f}")
    print("-" * 50)

    
    header = master.meta.copy()
    header["HISTORY"] = "Master bias created"
    header["NBIAS"] = (len(files),"Number of bias frames combined")
    header["COMBINE"] = ("MEDIAN","Combination method")
    for i, fname in enumerate(files):
        key = f"BIAS{i+1}"
        header[key] = fname
    header["DATE"] = (datetime.utcnow().isoformat(),"UTC creation date")
    for key in ["NAXIS3", "NAXIS4"]:
        if key in header:
           del header[key]
    fits.writeto("master_biaspython.fits",master.data,header=header,overwrite=True)
    
    plt.figure(figsize=(12,12))
    plt.imshow(master, cmap="gray", vmin=np.percentile(master, 1),vmax=np.percentile(master,99),origin="lower")
    plt.colorbar(label="Counts")
    plt.title("Master Bias")
    plt.show()    
    
    
    return master



def subtract_bias(image_name, master_bias):
    """
    Subtracts the master bias from  input raw science FITS frame
    """
    
    image =  CCDData.read(image_name, unit=u.adu)
                         
    bias_subtract =  ccdproc.subtract_bias( image, master_bias )
    header = image.meta.copy()
    header["HISTORY"] = "Bias subtracted file created"
    header["DATE"] = (datetime.utcnow().isoformat(),"UTC creation date")
    for key in ["NAXIS3", "NAXIS4"]:
        if key in header:
           del header[key]
    outputname = image_name[:-5]+'bias_sub.fits'        
    fits.writeto(outputname,bias_subtract.data,header=header,overwrite=True)
    
    plt.figure(figsize=(12,12))
    plt.imshow(bias_subtract, cmap="gray",vmin=np.percentile(bias_subtract, 1),vmax=np.percentile(bias_subtract,99), origin="lower")
    plt.colorbar(label="Counts")
    plt.title("Bias Subtracted")
    plt.show()        

    return bias_subtract
