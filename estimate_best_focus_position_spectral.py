"""
The purpose of this code is to find the sharpest or most in focus image. This is done by
summing up the  power spectrum of each image and the one that returns the highest value
corresponds to the sharpest image. This code is an alternative way of finding the sharpest
algorithm. See "estimate_best_focus_position_gradient.py"


"""

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from natsort import natsorted
import glob
from tqdm import tqdm
from tifffile import imread, imwrite
import os
from scipy.ndimage import median_filter
from scipy import ndimage

from utilities import removeOutliers, cropToCenter


def load_first_image_per_run(base_dir, run_numbers, z_positions, file_pattern="*.tiff"):
    """
    Loads the first image from each specified run directory and associates it with provided z positions.

    :param base_dir: Base directory where all run folders are located.
    :param run_numbers: List of run numbers as strings.
    :param z_positions: List of z positions corresponding to each run number.
    :param file_pattern: Pattern to match the image files (e.g., "*.tiff").
    :return: List of first images and their corresponding z positions.
    """
    if len(run_numbers) != len(z_positions):
        raise ValueError("run_numbers and z_positions must have the same length")

    images = []
    matched_z_positions = []

    for run_number, z_position in zip(run_numbers, z_positions):
        run_dir = os.path.join(base_dir, "run" + run_number)
        img_files = natsorted(glob.glob(os.path.join(run_dir, file_pattern)))

        if img_files:
            first_img = imread(img_files[0]).astype(np.float32)
            first_img = cropToCenter(img=first_img, newSize=[800, 800])
            # first_img = first_img[100:450, 100:450]
            first_img = removeOutliers(originalImage=first_img)
            images.append(first_img)
            matched_z_positions.append(z_position)

    return images, matched_z_positions

def load_multi_img_data(img_files):
    """Loads multiple images"""
    print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data


def autofocus_spectral_intensity(images, z_positions, plot_results=True):
    """
    Autofocus algorithm for a series of images using integrated spectral energy and polyfit.

    :param images: List or array of 2D arrays.
    :param z_positions: List or array of z positions corresponding to each image.
    :param plot_results: If True, plots the spectral energy vs z positions with quadratic fit.
    :return: z_measured - Optimal z position with the best focus (measured max)
             z_fitted - Optimal z position based on quadratic fit
             best_image - Most in-focus image based on measured maximum
    """

    # Ensure we have a list or array of images and corresponding z_positions
    n = len(images)
    if n != len(z_positions):
        raise ValueError("Number of images must match the number of z positions")

    spectral_intensities = np.zeros(n, dtype=np.float64)

    for i in tqdm(range(n)):
        img = images[i]
        fft_img = np.fft.fft2(img)
        fft_magnitude_sq = np.abs(fft_img) ** 2  # Power spectrum
        spectral_intensities[i] = np.sum(fft_magnitude_sq)  # Integrated spectral intensity

    # Find the index with the maximum spectral_intensity (measured)
    ind = np.argmax(spectral_intensities)
    z_measured = z_positions[ind]
    best_image = images[ind]

    # Normalize spectral energies for fitting
    #spectral_intensities = (spectral_intensities - np.min(spectral_intensities)) / (np.max(spectral_intensities) - np.min(spectral_intensities))

    # Perform polynomial fitting to find the best-fit parameters for a quadratic curve with covariance
    coeffs, cov_matrix = np.polyfit(z_positions, spectral_intensities, deg=2, cov=True)
    a, b, c = coeffs
    print("Uncertainty: ", np.sqrt(np.diag(cov_matrix)))  # Standard deviations (uncertainties) of the fit parameters

    # Calculate the z position corresponding to the peak of the fitted quadratic curve
    z_fitted = -b / (2 * a)

    # Plot the spectral_intensity vs z positions and the fitted curve if required
    if plot_results:
        z_fit = np.linspace(min(z_positions), max(z_positions), 100)  # Fine range for smooth curve
        spectral_fit = np.polyval(coeffs, z_fit)

        plt.figure(figsize=(14, 10))
        plt.scatter(z_positions, spectral_intensities, marker='o', color="blue", label="Measured Data")
        for z, si, run in zip(z_positions, spectral_intensities, run_numbers):
            plt.text(z, si, f"Run {run}", fontsize=9, ha='right', color="green")
        plt.plot(z_fit, spectral_fit, color="red", label="Quadratic Fit (Polyfit)")
        plt.xlabel("Z Position")
        plt.ylabel("Integrated Spectral Intensity")
        plt.title("Integrated Spectral Intensities vs. Z Position with Quadratic Fit (Polyfit)")
        plt.axvline(z_fitted, color='red', linestyle=':', label="Peak")
        plt.legend()
        plt.grid(True)
        plt.show()

    # Print both measured and fitted optimal z positions
    print("Best in-focus position (using measured spectral intensity):", z_measured)
    print("Best in-focus position (using quadratic fit):", z_fitted)

    return z_measured, z_fitted, best_image

run_dir = "run399"
run_number = "399"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
darks = load_multi_img_data(dir_main + all_tiffs)
darks = np.mean(darks, axis=0)
print(darks.shape)

base_dir = "/sdf/home/d/dhodge/mecl1036123/scratch/"

run_numbers = ["270", "271", "272", "273", "274", "275", "276", "277", "278", "279", "280", "281", "282", "283", "284",
              "285", "286", "287", "288"]
z_positions = [111.5, 112, 112.5, 113, 113.5, 114, 114.5, 115, 115.5, 116, 116.5, 117, 117.5, 118, 118.5, 119, 119.5, 120,
              120.5]

images, z_positions = load_first_image_per_run(base_dir, run_numbers, z_positions)
# images = images - darks[0:800, 0:800]
# images[images < 0] = 0

ims = np.array(images)
print(ims.shape)
plt.figure()
plt.imshow(ims[0])
plt.show()

z_measured, z_fitted, best_image = autofocus_spectral_intensity(images, z_positions)

