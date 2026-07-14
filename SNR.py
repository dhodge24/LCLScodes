import numpy as np
from tifffile import imread, imwrite
import glob
from natsort import natsorted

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
run_dir = "run844"
run_number = "844"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)
