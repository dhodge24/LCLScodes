"""
Code created by Daniel Hodge

The purpose of this code is to calculate z01, z12 (R1, R2) using Fourier analysis. z01 (R1) is the source to sample
distance and z12 (R2) is the sample (or grid) to detector distance.

Sources of uncertainty/error:
1) Finite sampling of Fourier space limits the precision of calculated effective pixel size, Px.
2) Dilation of the grid images due to the nature of the XFEL beam (natural bandwidth, beam jitter) causes Fourier peaks
to shift in Fourier space. To counteract this, we need take the first event (first grid image) for all the grid runs
and apply our linear fit. This will yield z01 (R1) and z12 (R2) values. This needs to be done for several events/images
to obtain multiple z01 and z12 values. We average all the z01 and z12 values at the end to get our final values.
3) Noise. To counteract this, we could apply PCA to the grid images. I still need to test this to see if results
improve.
"""


import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.feature import peak_local_max
from tqdm import tqdm
import os
from scipy.ndimage import center_of_mass


def FFT(x):
    """Fourier transform that gives the proper amplitude AND phase output

    x: 2D image to be Fourier transformed
    """
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))


# Directories to access
dir_main = "/Users/danielhodge/Library/CloudStorage/Box-Box/meclx4819DATA/"
run_dirs = ["run246_exp/", "run247_exp/", "run248_exp/", "run251_exp/", "run252_exp/",
            "run253_exp/", "run254_exp/", "run257_exp/", "run258_exp/", "run259_exp/",
            "run260_exp/", "run262_exp/", "run263_exp/"]

# Z is the Be CRLs motor position -- measured in mm
Z_vals = np.array([382.249, 382.249, 397.249, 377.249, 367.249, 357.249, 347.249,
                   317.249, 307.249, 297.249, 287.249, 267.249, 257.249])

# Find the z01 value given CRL motor position Z_choice
Z_choice = 347  # In mm

# Peak finding parameters
min_distance = 5  # The minimal allowed distance separating the peaks
threshold_abs = 30  # Minimum intensity of peaks for them to be considered peaks

# Constants for calculation
grid_pitch = 12.5  # In um
mag_lens = 2  # 2x objective lens -- must be the lens magnification used when capturing the grid images
Pd = 6.5 / mag_lens  # In um

# For subplots
num_plots = len(run_dirs)
cols = 4  # Number of columns in subplot grid
rows = (num_plots + cols - 1) // cols  # Calculate the required number of rows

# Set up figure for all subplots
fig, axes = plt.subplots(rows, cols, figsize=(14, 8))
axes = axes.flatten()  # Flatten to easily iterate through

# Define sub-region to zoom into
x1, x2, y1, y2 = 1225, 1335, 1030, 1125

# Initialize list to store x values (Px_eff / (Pd - Px_eff))
x_vals = []


for i, run_dir in tqdm(enumerate(run_dirs), total=len(run_dirs)):
    run_number = run_dir.split('_')[0][-3:]  # Extract run number from directory
    file_name = f"Run_{run_number}_evt_1_Zyla_0.tiff"
    file_path = os.path.join(dir_main, run_dir, file_name)

    try:
        img = np.array(imread(file_path), dtype=np.float64)

        # Power spectrum
        P = np.abs(FFT(img)) ** 2

        # Find the closest 8 Fourier peaks with subpixel accuracy
        num_peaks = 8
        # Apply log to the power spectrum (P) to enhance visibility of peaks
        log_P = np.log(P)
        # Find peaks in the Fourier space with integer pixel accuracy first
        coordinates_all = peak_local_max(log_P, min_distance=min_distance, threshold_abs=threshold_abs)

        # Calculate the initial integer center peak location
        initial_center_y, initial_center_x = np.array(P.shape) // 2
        # Refine the center peak position with subpixel accuracy
        region_size = 3  # Define a small region around the center
        center_region = log_P[initial_center_y - region_size:initial_center_y + region_size + 1,
                        initial_center_x - region_size:initial_center_x + region_size + 1]

        # The center of mass function is able to find the peak to subpixel precision
        center_y_subpixel, center_x_subpixel = center_of_mass(center_region)

        # Add the region offset to get the subpixel-accurate center coordinates in the original array
        center_y = initial_center_y - region_size + center_y_subpixel
        center_x = initial_center_x - region_size + center_x_subpixel

        # Calculate the distances from the center with subpixel accuracy
        distances = np.sqrt((coordinates_all[:, 0] - center_y) ** 2 + (coordinates_all[:, 1] - center_x) ** 2)
        center_exclusion_radius = 2  # Exclude peaks very close to the center, consider only 8 exterior peaks

        # Filter out central peak and sort by distance
        non_center_indices = np.where(distances > center_exclusion_radius)[0]
        coordinates_filtered = coordinates_all[non_center_indices]
        filtered_distances = distances[non_center_indices]
        sorted_indices = np.argsort(filtered_distances)
        closest_coordinates = coordinates_filtered[sorted_indices[:num_peaks]]

        # Refine each peak position using subpixel accuracy via interpolation
        def refine_peak(log_P, y, x):
            """Refine the peak position using center of mass."""
            region_size = 3  # Define a small region for peak refinement
            region = log_P[y - region_size:y + region_size + 1, x - region_size:x + region_size + 1]
            offset_y, offset_x = center_of_mass(region)
            refined_y = y - region_size + offset_y
            refined_x = x - region_size + offset_x
            return refined_y, refined_x

        # Apply subpixel refinement to the 8 closest Fourier peaks to the central Fourier peak
        refined_coordinates = []
        for y, x in closest_coordinates:
            refined_y, refined_x = refine_peak(log_P, y, x)
            refined_coordinates.append((refined_y, refined_x))

        pitch_values = []  # In pixels
        for j, (refined_y, refined_x) in enumerate(refined_coordinates):
            kx = refined_x - center_x
            ky = refined_y - center_y
            fx = np.array(kx / (P.shape[1] * 1.0), dtype=np.float64)  # d=1.0, working in pixels
            fy = np.array(ky / (P.shape[0] * 1.0), dtype=np.float64)  # d=1.0, working in pixels
            if j < 4:  # 4 closest Fourier peaks to the central Fourier peak
                pitch = 1 / np.sqrt(fx**2 + fy**2)
            else:  # 4 diagonal peaks to the central Fourier peak
                pitch = np.sqrt(2) / np.sqrt(fx ** 2 + fy ** 2)
            pitch_values.append(pitch)

        refined_coordinates = np.array(refined_coordinates, dtype=np.float64)
        pitch_values = np.array(pitch_values, dtype=np.float64)

        # Calculate mean or median pitch and Px_eff in the object domain. I use median to exclude outliers.
        pixel_pitch = np.median(pitch_values)
        Px_eff = grid_pitch / pixel_pitch
        x_value = Px_eff / (Pd - Px_eff)
        x_vals.append(x_value)

        print(f"Run {run_number}:")
        print("Average pitch in pixels: {:.12f} pixels".format(pixel_pitch))
        print("Px_eff: {:.12f} um".format(Px_eff))
        print("Px_eff/(Pd - Px_eff): {:.12f} um".format(x_value))

        # Plot the zoomed-in power spectrum with circles and annotations
        ax = axes[i]
        ax.imshow(np.log(P)[y1:y2, x1:x2], cmap='Greys_r')
        ax.set_title(f'Run {run_number}')
        ax.axis('off')  # Hide axes for cleaner visualization

        # Draw circles around the peaks and annotate
        for j, (y, x) in enumerate(closest_coordinates):
            circle = plt.Circle((x - x1, y - y1), radius=5, color='red', fill=False)
            ax.add_artist(circle)

            annotations = ['(0, ky)', '(0, -ky)', '(-kx, 0)', '(kx, 0)',
                           '(kx, -ky)', '(-kx, ky)', '(kx, ky)', '(-kx, -ky)']
            ax.annotate(annotations[j], xy=(x - x1, y - y1),
                        xytext=(x - x1 + 4, y - y1 + 4), fontsize=5,
                        arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))

    except FileNotFoundError:
        print(f"File not found: {file_path}")

# Hide any remaining empty subplots
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()



# Apply linear fit to the data points. Specifically, np.polyfit with degree=1 fits a linear regression
m, b = np.poly1d(np.polyfit(x_vals, Z_vals, deg=1))
# m is the z12 value (distance from sample to detector)
# b is the z0 value (position of the CRL when focal point is smallest)
print('\n\nBest fit line:\ny = {:.8f}x + {:.8f}\n'.format(m, b))

x_vals = np.array(x_vals, dtype=np.float64)
y_fit = m * x_vals + b
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111)
ax.plot(x_vals, y_fit, label='Best Fit Line', color='black')
ax.plot(x_vals, Z_vals, 'o', color='blue', label='Data Points')  # Original data points
ax.set_title('Linear Fit/Regression -- x (Px_eff/(Pd-Px_eff)) [um] vs Z [mm]')
ax.set_xlabel('x (Px_eff/(Pd-Px_eff)) [um]')
ax.set_ylabel('Z [mm]')
ax.grid()
ax.legend()
# ax.set_xticks(x_vals)
# ax.set_xticklabels([f'{val:.5f}' for val in x_vals], rotation=45, ha='right')
fig.tight_layout()
plt.show()


best_focus = b
print('Best focus (FOV = 0): {:.8f} mm\n'.format(best_focus))

z01_vals = b - Z_vals
print("z01 (R1) vals: ", z01_vals)
print("\n")

R1_Z_choice = b - Z_choice  # Given R1 value (Focus to sample in mm) with any chosen Z motor position (in mm)
print('The z01 (R1) value (mm) at a Z position of {:.4f} mm: {:.8f} mm\n'.format(Z_choice, R1_Z_choice))


# The most common interpretation of r-squared is how well the regression model fits the observed data (goodness of fit).
# For example, an r-squared of 60% reveals that 60% of the data fit the regression model. Generally, a higher r-squared
# indicates a better fit for the model. The coefficient of determination or R squared, is a statistical measure of how
# close the data pairs in a set are to their fitted regression line. This measure ranges from 0 to 1, indicating the
# extent to which the dependent variable in a data set is predictable. An R squared of 0 means that the dependent
# variable cannot be predicted by the independent variable, while an R squared of 1 means that it can be predicted
# without error.
correlation_matrix = np.corrcoef(x_vals, Z_vals)
# Use the indexing syntax [0, 1] to slice the array of correlation_matrix to get the coefficient of correlation
correlation_xy = correlation_matrix[0, 1]
r_squared = correlation_xy**2
print('R Squared value: {:.9f}\n'.format(r_squared))


z12 = np.abs(m)
mags = []
for i in range(len(z01_vals)):
    mag = (z12 + z01_vals[i]) / z01_vals[i]
    mags.append(mag)
mags = np.array(mags, dtype=np.float64)
print("Magnifications: ", mags)
print("\n")

z12s_ssd = []
for i in range(len(z01_vals)):
    z12_ssd = mags[i] * z01_vals[i] - z01_vals[i]
    z12s_ssd.append(z12_ssd)
z12s_ssd = np.array(z12s_ssd, dtype=np.float64)
print("z12s: ", z12s_ssd)
