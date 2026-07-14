import numpy as np
import matplotlib.pyplot as plt
from tifffile import imread, imwrite
from skimage.feature import peak_local_max
import glob
from natsort import natsorted
from scipy.ndimage import center_of_mass
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

from utilities import FFT


def load_multi_img_data(img_files):
    """Loads multiple images"""
    print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data


def load_img_data(img_file):
    """Loads one image"""
    img_data = np.array(imread(img_file), dtype=np.float32)
    return img_data

# Directory containing the data
# run_dir = "run330"
# run_number = "330"
run_dir = "run277"
run_number = "277" # 277 shift 2, 408 shift 3
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)

run_dir = "run793"  # 793
run_number = "793"  # 793
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"
darks = load_multi_img_data(dir_main + all_tiffs)
darks = np.mean(darks, axis=0)

img = imgs[1] - darks
img[img < 0] = 0

plt.figure(figsize=(14, 10))
plt.imshow(img, cmap="Greys_r", clim=(0, 1500))
plt.show()

mag_lens = 4
Pd = 6.5  # microns -- Detector pixel size
grid_pitch = 12.5  # microns -- Real space grid spacing

# Peak finding parameters -- These must be tuned to find the correct peaks. You can roughly check the if the right
# peaks are found by checking the pixel distance between grid points by hand and seeing if it is close to the pitch
# that we calculate below.
# min_distance = 200  # Need to manually adjust based on spacing of Fourier peaks
# threshold_abs = 30  # Minimum intensity of peaks for them to be considered peaks
min_distance = 7  # Need to manually adjust based on spacing of Fourier peaks
threshold_abs = 26  # Minimum intensity of peaks for them to be considered peaks

# Compute the power spectrum and plot
P = np.abs(FFT(img)) ** 2
fig1, ax1 = plt.subplots(figsize=[12, 7])
plt.title('Power Spectrum Zoomed In (Log Scale)')
power_spec_plot = ax1.imshow(np.log(P), cmap='Greys_r', origin='lower')
axins1 = ax1.inset_axes(bounds=[0.62, 0.62, 0.35, 0.35])
axins1.imshow(np.log(P), cmap='inferno', origin='lower')
# x1, x2, y1, y2 = 1235, 1325, 1035, 1115
x1, x2, y1, y2 = 1250, 1315, 1055, 1105
# x1, x2, y1, y2 = 800, 1800, 600, 1600
axins1.set_xlim(x1, x2)
axins1.set_ylim(y1, y2)
axins1.set_xticklabels([])
axins1.set_yticklabels([])
axins1.xaxis.set_ticks_position('none')
axins1.yaxis.set_ticks_position('none')
ax1.indicate_inset_zoom(axins1, edgecolor="red")
ax1_divider = make_axes_locatable(ax1)
cax = ax1_divider.append_axes('right', size='5%', pad=0.15)
fig1.colorbar(power_spec_plot, cax=cax, orientation='vertical')
plt.show()

# Find the closest 8 Fourier peaks with subpixel accuracy
num_peaks = 8
# Apply log to the power spectrum (P) to enhance visibility of peaks
log_P = np.log(P)
# Find peaks in the Fourier space with integer pixel accuracy first
coordinates_all = peak_local_max(log_P, min_distance=min_distance, threshold_abs=threshold_abs)

# Calculate the initial integer center peak location
initial_center_y, initial_center_x = np.array(P.shape) // 2
# Refine the center peak position with subpixel accuracy
region_size = 15  # Define a small region around the center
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
    region_size = 5  # Define a small region for peak refinement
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

refined_coordinates = sorted(
    refined_coordinates,
    key=lambda coord: np.sqrt((coord[0] - center_y) ** 2 + (coord[1] - center_x) ** 2)
)

pitch_values = []  # In pixels
for j, (refined_y, refined_x) in enumerate(refined_coordinates):
    kx = refined_x - center_x
    ky = refined_y - center_y
    fx = np.array(kx / (P.shape[1] * 1.0), dtype=np.float64)  # d=1.0, working in pixels
    fy = np.array(ky / (P.shape[0] * 1.0), dtype=np.float64)  # d=1.0, working in pixels
    if j < 4:  # 4 closest Fourier peaks to the central Fourier peak
        pitch = 1 / np.sqrt(fx ** 2 + fy ** 2)
    else:  # 4 diagonal peaks to the central Fourier peak
        pitch = np.sqrt(2) / np.sqrt(fx ** 2 + fy ** 2)
    pitch_values.append(pitch)

refined_coordinates = np.array(refined_coordinates, dtype=np.float64)
pitch_values = np.array(pitch_values, dtype=np.float64)

fig2, ax2 = plt.subplots(figsize=(12, 7))
power_spec_plot = ax2.imshow(np.log(P), cmap='Greys_r')
for j, i in closest_coordinates:
    circle = plt.Circle((i, j), radius=15, color='r', fill=False)
    ax2.add_artist(circle)
plt.title('Closest 8 Fourier Peaks', fontsize=14)
plt.xlabel('Pixels', fontsize=12)
plt.ylabel('Pixels', fontsize=12)
ax2.annotate('(0, ky)', xy=(closest_coordinates[0, 1], closest_coordinates[0, 0]),
             xytext=(closest_coordinates[0, 1] + 4, closest_coordinates[0, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(0, -ky)', xy=(closest_coordinates[1, 1], closest_coordinates[1, 0]),
             xytext=(closest_coordinates[1, 1] + 4, closest_coordinates[1, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(-kx, 0)', xy=(closest_coordinates[2, 1], closest_coordinates[2, 0]),
             xytext=(closest_coordinates[2, 1] + 4, closest_coordinates[2, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(kx, 0)', xy=(closest_coordinates[3, 1], closest_coordinates[3, 0]),
             xytext=(closest_coordinates[3, 1] + 4, closest_coordinates[3, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(-kx, ky)', xy=(closest_coordinates[4, 1], closest_coordinates[4, 0]),
             xytext=(closest_coordinates[4, 1] + 4, closest_coordinates[4, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(kx, -ky)', xy=(closest_coordinates[5, 1], closest_coordinates[5, 0]),
             xytext=(closest_coordinates[5, 1] + 4, closest_coordinates[5, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(-kx, -ky)', xy=(closest_coordinates[6, 1], closest_coordinates[6, 0]),
             xytext=(closest_coordinates[6, 1] + 4, closest_coordinates[6, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))
ax2.annotate('(kx, ky)', xy=(closest_coordinates[7, 1], closest_coordinates[7, 0]),
             xytext=(closest_coordinates[7, 1] + 4, closest_coordinates[7, 0] + 4),
             fontsize=5, arrowprops=dict(facecolor='green', width=2, headwidth=5, headlength=5))

# inset axes
axins2 = ax2.inset_axes(bounds=[0.62, 0.62, 0.35, 0.35])
axins2.imshow(np.log(P), cmap='inferno')
# sub region of the original image
x1, x2, y1, y2 = 1250, 1315, 1055, 1105
# x1, x2, y1, y2 = 1270, 1300, 1070, 1095
# x1, x2, y1, y2 = 800, 1800, 600, 1600
axins2.set_xlim(x1, x2)
axins2.set_ylim(y1, y2)
axins2.set_xticklabels([])
axins2.set_yticklabels([])
axins2.annotate('(0, -ky)', xy=(closest_coordinates[0, 1], closest_coordinates[0, 0]),
                xytext=(closest_coordinates[0, 1] + 4, closest_coordinates[0, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(0, ky)', xy=(closest_coordinates[1, 1], closest_coordinates[1, 0]),
                xytext=(closest_coordinates[1, 1] + 4, closest_coordinates[1, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(-kx, 0)', xy=(closest_coordinates[2, 1], closest_coordinates[2, 0]),
                xytext=(closest_coordinates[2, 1] + 4, closest_coordinates[2, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(kx, 0)', xy=(closest_coordinates[3, 1], closest_coordinates[3, 0]),
                xytext=(closest_coordinates[3, 1] + 4, closest_coordinates[3, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(kx, -ky)', xy=(closest_coordinates[4, 1], closest_coordinates[4, 0]),
                xytext=(closest_coordinates[4, 1] + 4, closest_coordinates[4, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(-kx, ky)', xy=(closest_coordinates[5, 1], closest_coordinates[5, 0]),
                xytext=(closest_coordinates[5, 1] + 4, closest_coordinates[5, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(kx, ky)', xy=(closest_coordinates[6, 1], closest_coordinates[6, 0]),
                xytext=(closest_coordinates[6, 1] + 4, closest_coordinates[6, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
axins2.annotate('(-kx, -ky)', xy=(closest_coordinates[7, 1], closest_coordinates[7, 0]),
                xytext=(closest_coordinates[7, 1] + 4, closest_coordinates[7, 0] + 4),
                fontsize=5, arrowprops=dict(facecolor='green', headwidth=3, headlength=3))
ax2.indicate_inset_zoom(axins2, edgecolor="red")
ax2_divider = make_axes_locatable(ax2)
cax2 = ax2_divider.append_axes('right', size='5%', pad=0.15)
fig2.colorbar(power_spec_plot, cax=cax2, orientation='vertical')
plt.show()

# Calculate the average effective pixel size
average_pitch = np.median(pitch_values)
Px_eff = grid_pitch / average_pitch
M_geom = 4440.67 / 211.291
M = Pd / Px_eff
M_geom = M / mag_lens
print("Average pitch in pixels (real space): {:.12f} pixels".format(average_pitch))
print("Px_eff: {:.12f} um".format(Px_eff))
print("Magnification Objective Lens: {:.12f}".format(mag_lens))
print("Magnification Geometric: {:.12f}".format(M_geom))
print("Magnification Total check (rough estimate)-->M_geom*mag_lens: {:.12f}".format(M_geom*mag_lens))
print("Magnification Total-->Pd/Px_eff: {:.12f}".format(M))

# To find the O and I distances given f.
# z01 = (f * (M_geom + 1))/M_geom
# z12 = f * (M_geom + 1)





