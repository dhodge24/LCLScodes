from tqdm import tqdm
from scipy.ndimage import sobel
import matplotlib.pyplot as plt
import numpy as np
import os
from natsort import natsorted
from tifffile import imread, imwrite
import glob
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
            first_img = first_img[400:800, 400:800]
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

def autofocus_series(images, z_positions, plot_results=True):
    """
    Autofocus algorithm for a series of captured images to find the most in-focus position.

    :param images: List or array of 2D arrays.
    :param z_positions: List or array of z positions corresponding to each image.
    :param plot_results: If True, plots the focus evaluation metric vs z positions.
    :return: z_measured - Optimal z position with the best focus (measured max)
             z_fitted - Optimal z position based on quadratic fit
             best_image - Most in-focus image based on measured maximum
    """
    # Ensure we have a list or array of images and corresponding z_positions
    n = len(images)
    if n != len(z_positions):
        raise ValueError("Number of images must match the number of z positions")

    F = np.zeros(n)  # Array to store focus metrics for each image

    # Calculate focus metric for each image
    # Citation: "Detection of waterborne parasites using field-portable and cost-effective lensfree microscopy"
    for i in tqdm(range(n)):
        img = images[i]
        grad_Sx = sobel(np.abs(img), axis=1)  # horizontal derivative
        grad_Sy = sobel(np.abs(img), axis=0)  # vertical derivative
        grad_S = np.sqrt(grad_Sx ** 2 + grad_Sy ** 2)
        mean_grad_S = np.mean(np.mean(grad_S))
        F[i] = np.sum((grad_S - mean_grad_S) ** 2)

    # Find the index with the maximum focus metric
    ind = np.argmax(F)
    z_measured = z_positions[ind]
    best_image = images[ind]

    # Normalize F
    F = (F - np.min(F)) / (np.max(F) - np.min(F))

    # Perform polynomial fitting to find the best-fit parameters for a quadratic curve with covariance
    coeffs, cov_matrix = np.polyfit(z_positions, F, deg=2, cov=True)
    a, b, c = coeffs
    print("Uncertainty: ", np.sqrt(np.diag(cov_matrix)))  # Standard deviations (uncertainties) of the fit parameters

    # Calculate the z position corresponding to the peak of the fitted quadratic curve
    z_fitted = -b / (2 * a)  # Derivative of quadratic function results in maximum

    # Plot the focus evaluation vs z positions and the fitted curve if required
    if plot_results:
        z_fit = np.linspace(min(z_positions), max(z_positions), 100)
        focus_fit = np.polyval(coeffs, z_fit)

        plt.figure(figsize=(14, 8))
        plt.scatter(z_positions, F, marker='o', color="blue", label="Measured Data")
        for z, f, run in zip(z_positions, F, run_numbers):
            plt.text(z, f, f"Run {run}", fontsize=9, ha='right', color="green")
        plt.plot(z_fit, focus_fit, color="red", label="Quadratic Fit (Polyfit)")
        plt.xlabel("Z Position [mm]")
        plt.ylabel("Focus Evaluation Metric")
        plt.title("Focus Evaluation vs. Z Position with Quadratic Fit (Polyfit)")
        plt.axvline(z_fitted, color='red', linestyle=':', label="Peak")
        plt.grid(True)
        plt.legend()
        plt.show()

    print("Best in-focus position (measured):", z_measured)
    print("Best in-focus position (quadratic fit):", z_fitted)

    return z_measured, z_fitted, best_image

base_dir = "/sdf/home/d/dhodge/mecl1036123/scratch/"

# run_numbers = ["257", "258", "259", "260", "261", "262", "263", "264", "265", "266", "267", "268", "269"]
# z_positions = [111, 110.5, 110, 109.5, 109, 108.5, 108, 107.5, 107, 106.5, 106, 105.5, 105]


run_numbers = ["270", "271", "272", "273", "274", "275", "276", "277", "278", "279", "280", "281", "282", "283", "284",
              "285", "286", "287", "288"]
z_positions = [111.5, 112, 112.5, 113, 113.5, 114, 114.5, 115, 115.5, 116, 116.5, 117, 117.5, 118, 118.5, 119, 119.5, 120,
              120.5]

images, z_positions = load_first_image_per_run(base_dir, run_numbers, z_positions)

z_measured, z_fitted, best_image = autofocus_series(images, z_positions)

