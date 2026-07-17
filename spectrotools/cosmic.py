import os
import ccdproc
import numpy as np
from astropy.nddata import CCDData
from astropy import units as u
from astropy.io import fits
from datetime import datetime
import astroscrappy
import matplotlib.pyplot as plt


def remove_cosmics(image, image_name):

   read_noise = 6.3
   gain = 1.8
   saturation_level = 65535

   mask, clean = astroscrappy.detect_cosmics(
        image.data,
        gain=gain,
        readnoise=read_noise,
        satlevel=saturation_level,
        sigclip=4.5,
        sigfrac=0.3,
        objlim=5
   )


   image.data = clean

   image.mask = mask

    #header = image.meta.copy() check if this is successful in retrieving the headerinfo
   imageheaderinfo =  CCDData.read(image_name, unit=u.adu)
   header = imageheaderinfo.meta.copy()
   header["HISTORY"] = "Cosmic corrected file created"
   header["NCRPIX"] = (np.sum(mask), "Number of cosmic ray pixels detected")
   header["DATE"] = (datetime.utcnow().isoformat(),"UTC creation date")
   for key in ["NAXIS3", "NAXIS4"]:
        if key in header:
           del header[key]
   outputname = image_name[:-5]+'cosmic_clean.fits'        
     
   fits.writeto(outputname,clean,header=header,overwrite=True)
    
   plt.figure(figsize=(12,12))
   plt.imshow(image.data, cmap="gray", vmin=np.percentile(image.data, 1),vmax=np.percentile(image.data,99),origin="lower")
   plt.colorbar(label="Counts")
   plt.title("Cosmic Corrected")
   plt.show()    
    
   return image    
