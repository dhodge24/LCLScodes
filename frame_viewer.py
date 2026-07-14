import numpy as np
from tifffile import imread, imwrite
import glob
from natsort import natsorted
import matplotlib.pyplot as plt

from utilities import cropToCenter, shiftRotateMagnifyImage, padToSize

def load_multi_img_data(img_files):
    """Loads multiple images"""
    # print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data

def calculate_snr(image):
    """
    Calculate the Signal-to-Noise Ratio (SNR) of an image.

    Parameters:
        image (numpy.ndarray): The input image as a 2D array.

    Returns:
        float: The SNR value.
    """
    image = image.astype(np.float64)

    # Calculate the mean and standard deviation of the pixel values
    signal = np.mean(image)
    noise = np.std(image)

    # Avoid division by zero
    if noise == 0:
        return np.inf

    # Calculate SNR
    snr = signal / noise
    return snr

# Directory containing the data
run_dir = "run865"
run_number = "865"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)


# img = np.mean(imgs, axis=0)
img = imgs
img = padToSize(img=img, outputSize=[2500, 2500], padMethod='constant', padType='both', padValue=1e-15)
img = shiftRotateMagnifyImage(img=img, magnify=None, rotAngleDegree=None, shifts=[0, 40], padMethod='constant', order=5,
                            invertTransform=False)
# img = cropToCenter(img=img, newSize=[40, 40])
plt.figure(figsize=(12, 8))
plt.imshow(img, cmap="Greys_r", clim=(0, 3500))
plt.show()

# Directory containing the data
run_dir = "run257"
run_number = "257"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)


# img = np.mean(imgs, axis=0)
img = imgs[0]
img = padToSize(img=img, outputSize=[2500, 2500], padMethod='constant', padType='both', padValue=1e-15)
img = shiftRotateMagnifyImage(img=img, magnify=None, rotAngleDegree=None, shifts=[0, 40], padMethod='constant', order=5,
                            invertTransform=False)
# img = cropToCenter(img=img, newSize=[0, 40])
plt.figure(figsize=(14, 10))
plt.imshow(img, cmap="Greys_r", clim=(0, 1000))
plt.show()


# Directory containing the data
run_number = "173"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = "*.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + run + all_tiffs)
imgs = load_multi_img_data(dir_main + run + all_tiffs)

img = np.mean(imgs, axis=0)
img = padToSize(img=img, outputSize=[2500, 2500], padMethod='constant', padType='both', padValue=1e-15)
img = shiftRotateMagnifyImage(img=img, magnify=None, rotAngleDegree=None, shifts=[0, 40], padMethod='constant', order=5,
                            invertTransform=False)
img = cropToCenter(img=img, newSize=[50, 50])
plt.figure(figsize=(14, 10))
plt.imshow(img, cmap="Greys_r", clim=(0, 15000))
plt.show()