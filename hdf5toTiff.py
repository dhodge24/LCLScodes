import numpy as np
import matplotlib.pyplot as plt
import glob
from tifffile import imread, imwrite
import re
from sklearn.decomposition import PCA
from scipy.ndimage import median_filter
import h5py
import os
os.listdir()

run_number_hdf5 = '0039'  # run number listed on hdf5 -- has 2 zeros so I needed to define this line
run_number = '39'  # Change this depending on what run you want
shot = True  # If this is a shot, make this TRUE and the others false
whites = False

# # Create directory for UXI images and save UXI images
# if whites:
#     pathZyla = '/cds/home/d/dhodge/mecx49320/results/ZylaImages/Run'+run_number+'ZylaWhites'
#     saveZyla = '/cds/home/d/dhodge/mecx49320/results/ZylaImages/Run'+run_number+'ZylaWhites/'+'Run_'+run_number+'_evt_{}_Zyla_0.tiff'
#
# if shot:
#     pathZyla = '/cds/home/d/dhodge/mecx49320/results/ZylaImages/Run'+run_number+'ZylaShot'
#     saveZyla = '/cds/home/d/dhodge/mecx49320/results/ZylaImages/Run'+run_number+'ZylaShot/'+'Run_'+run_number+'_evt_{}_Zyla_0.tiff'
#
# if not os.path.exists(pathZyla):
#     os.makedirs(pathZyla)

# # HDF5 file is a container for 2 kinds of objects: datasets, which are array-like collections of data, and groups
# # which are folder-like containers that hold datasets and other groups. Groups work like dictionaries
# # and datasets work like numpy arrays.

f = h5py.File('/reg/data/drpsrcf/mec/mecx49320/scratch/hdf5/smalldata/mecx49320_Run'+run_number_hdf5+'.h5', 'r')  # Read the h5 file
keys = list(f.keys())  # List of keys to get to where images are located
print(keys)  # print locations




