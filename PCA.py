import numpy as np
from sklearn.decomposition import PCA
from scipy.ndimage import median_filter
import joblib
import glob
from natsort import natsorted
import matplotlib.pyplot as plt
from scipy import ndimage
from tifffile import imread, imwrite


def bin_image(image, bin_factor):
    """
    Bin a 2D image by a specified factor in both dimensions.

    Parameters:
    - image (2D array): The input image to be binned.
    - bin_factor (int): The factor by which to bin (e.g., 2 for 2x2 binning).

    Returns:
    - binned_image (2D array): The binned image.
    """
    # Ensure the image dimensions are divisible by the bin_factor
    h, w = image.shape
    h_trimmed = h - (h % bin_factor)
    w_trimmed = w - (w % bin_factor)
    image = image[:h_trimmed, :w_trimmed]

    # Reshape and sum/average the blocks
    binned_image = image.reshape(h_trimmed // bin_factor, bin_factor,
                                 w_trimmed // bin_factor, bin_factor).sum(axis=(1, 3))

    return binned_image

def load_multi_img_data(img_files):
    """Loads multiple images"""
    # print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data

def save_pca_model(pca_model, filename):
    joblib.dump(pca_model, filename)


def remove_outliers(originalImage, threshold=2, kernel_size=(3, 3)):
    """

    Parameters
    -----------

    :param originalImage: [N, M] image for outlier removal
    :param threshold: How many standard deviations away to consider when fixing pixels

    Returns
    -----------
    :returns Fixed image [N, M]

    """

    # Handles NaN
    originalImage[np.isnan(originalImage)] = np.inf

    # Remove hot and cold pixels
    filteredImage = median_filter(originalImage, mode='nearest', size=kernel_size)
    differenceImg = (originalImage - filteredImage)  # difference between original and filtered image

    # standard deviation of gray values in difference-image, excluding infinite values
    differenceImageFinite = differenceImg[np.logical_not(np.isinf(differenceImg))]
    stdGrayVal = differenceImageFinite.std(axis=0)

    # Find pixels to correct
    pixelsToCorrect = np.abs(differenceImg) > (threshold * stdGrayVal)

    # Replace faulty pixels
    correctedImage = originalImage
    correctedImage[pixelsToCorrect] = filteredImage[pixelsToCorrect]
    return correctedImage


def calculate_pca(ref_data, num_components):
    filtered_ref_data = ref_data
    pca_model = PCA(n_components=num_components)
    pca_input_dims = [filtered_ref_data.shape[0], filtered_ref_data.shape[2]*filtered_ref_data.shape[1]]
    pca_input = filtered_ref_data.reshape(pca_input_dims)
    pca_model.fit(pca_input)
    return pca_model


def correct_flatfield(image, pca_model):
    """

    :param image: Image to be flat-field corrected
    :param pca_model: Model created based on the white fields
    :return: Flat-field corrected image and synthetic white field
    """
    pca_model.mean_ = np.array(pca_model.mean_)
    pca_model.components_ = np.array(pca_model.components_)

    synthetic_flat_field = image.reshape(np.prod(image.shape)) - pca_model.mean_
    synthetic_flat_field = np.matmul(pca_model.components_, synthetic_flat_field)
    synthetic_flat_field = np.matmul(np.transpose(pca_model.components_, (1, 0)), synthetic_flat_field)
    synthetic_flat_field += pca_model.mean_
    corrected_image = image / np.reshape(synthetic_flat_field, image.shape)
    corrected_image[np.where(corrected_image < 10*np.finfo(float).eps)] = 10*np.finfo(float).eps
    corrected_image = remove_outliers(corrected_image)

    return corrected_image, synthetic_flat_field

# # Directory containing the data
# run_number = "143"
# dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
# dir_darks = ""
# dir_whites = ""
# run = "run" + run_number + "/"

# # Images to analayze
# all_tiffs = "*.tiff"

# # Images to save
# save_img = ""

# img -= darks
# img[img < 0] = 0
# wfs -= darks
# wfs[wfs < 0] = 0

# Directory containing the data
run_dir = "run853"
run_number = "853"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)

# img2new = []
# for i in range(len(imgs)):
#     imgs22 = bin_image(imgs[i], 4)
#     img2new.append(imgs22)

# imgs = np.array(img2new, dtype=np.float32)

# Directory containing the dynamic data
run_dir = "run852"
run_number = "852"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
imgs2 = load_multi_img_data(dir_main + all_tiffs)
print(imgs2.shape)

# imgs2 = bin_image(imgs2, 4)
pca = calculate_pca(ref_data=imgs, num_components=20)
corr_img, syn_wf = correct_flatfield(image=imgs2, pca_model=pca)

plt.figure(figsize=(10, 8))
plt.imshow(corr_img, cmap="Greys_r", clim=(0, 3))
plt.show()




