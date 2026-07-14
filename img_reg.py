import os
import SimpleITK as sitk
from tifffile import imread, imwrite
import numpy as np
from tqdm import tqdm
import shutil
from natsort import natsorted
import matplotlib.pyplot as plt
from scipy import ndimage
import glob

from utilities import remove_outliers_mult_imgs, FFT, IFFT

def load_multi_img_data(img_files):
    """Loads multiple images"""
    # print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data

def command_iteration(method):
    if method.GetOptimizerIteration() == 0:
        print(f"\tLevel: {method.GetCurrentLevel()}")
        print(f"\tScales: {method.GetOptimizerScales()}")
    print(f"#{method.GetOptimizerIteration()}")
    #print(f"\tMetric Value: {method.GetMetricValue():10.5f}")
    #print(f"\tLearningRate: {method.GetOptimizerLearningRate():10.5f}")

def command_multiresolution_iteration(method):
    print(f"\tStop Condition: {method.GetOptimizerStopConditionDescription()}")
    print("============= Resolution Change =============")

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

# if len(img.shape) < 3:
#     img = np.expand_dims(img, axis=0)
#     img = remove_outliers_mult_imgs(img, threshold=3, kernSize=3).squeeze(axis=0)
# else:
#     img = remove_outliers_mult_imgs(img, threshold=3, kernSize=3).squeeze(axis=0)
# if len(wfs.shape) < 3:
#     wfs = np.expand_dims(wfs, axis=0)
#     wfs = remove_outliers_mult_imgs(wfs, threshold=3, kernSize=3).squeeze(axis=0)
# else:
#     wfs = remove_outliers_mult_imgs(wfs, threshold=3, kernSize=3)
#     if len(wfs.shape) < 3:
#         moving = np.expand_dims(wfs, axis=0)

# Directory containing the data
run_dir = "run802"  # White fields
run_number = "802"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)

# Directory containing the dynamic data
run_dir = "run801" # Shots
run_number = "801"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
imgs2 = load_multi_img_data(dir_main + all_tiffs)
print(imgs2.shape)

# Assign fixed and moving images
fixed = imgs2
moving = imgs

fixed_img = sitk.GetImageFromArray(fixed)

### BEGIN REGISTRATION ###

# Set registration method and track progress
R = sitk.ImageRegistrationMethod()
# R.AddCommand(sitk.sitkIterationEvent, lambda: command_iteration(R))
# R.AddCommand(sitk.sitkMultiResolutionIterationEvent, lambda: command_multiresolution_iteration(R))

# Create initial displacement field
initial_df = sitk.Image(fixed_img.GetWidth(), fixed_img.GetHeight(), sitk.sitkVectorFloat64)
initial_df.CopyInformation(fixed_img)
initial_df_tx = sitk.DisplacementFieldTransform(initial_df)
del initial_df  # Clear some memory


# Regularization
initial_df_tx.SetSmoothingGaussianOnUpdate(varianceForUpdateField=3.3, varianceForTotalField=3.3)

# Set initial transform (Need a good initial guess for better convergence)
R.SetInitialTransform(initial_df_tx, inPlace=False)  # inPlace=False -- initial_df_tx will NOT change every iteration

# Set similarity metric settings
R.SetMetricAsANTSNeighborhoodCorrelation(radius=2)
R.MetricUseFixedImageGradientFilterOn()  # Utilize the gradient of the fixed image when evaluating the registration metric
R.MetricUseMovingImageGradientFilterOn()  # Utilize the gradient of the moving image when evaluating the registration metric

# Set interpolator settings
R.SetInterpolator(sitk.sitkLinear)

# Set optimizer settings
R.SetOptimizerAsGradientDescent(learningRate=0.1,
                                numberOfIterations=300,
                                convergenceMinimumValue=1e-9,
                                convergenceWindowSize=20,
                                estimateLearningRate=R.EachIteration)


# Set up the multi-resolution framework

# This is what I used before
R.SetShrinkFactorsPerLevel([256, 128, 64, 32, 16, 8, 4, 1])
R.SetSmoothingSigmasPerLevel([128, 64, 32, 16, 8, 4, 2, 1])

for i in tqdm(range(1)):
    # for i in tqdm(range(len(wfs))):
    # Calculate mean of each individual white field and the fixed dynamic image
    # mean_moving_img = np.mean(moving[i][mask])
    # mean_fixed_img = np.mean(fixed[mask])
    # # Scale moving_img (wf) to have the same mean as fixed_img (dyn)
    # moving_img = moving[i] * (mean_fixed_img / mean_moving_img)
    # moving_img = sitk.GetImageFromArray(moving_img)

    moving_img = sitk.GetImageFromArray(moving[i])

    outTx = R.Execute(moving=moving_img, fixed=fixed_img)

    # Displacement fields
    df = sitk.TransformToDisplacementField(transform=outTx,
                                           outputPixelType=sitk.sitkVectorFloat64,
                                           size=fixed_img.GetSize(),
                                           outputOrigin=fixed_img.GetOrigin(),
                                           outputSpacing=fixed_img.GetSpacing(),
                                           outputDirection=fixed_img.GetDirection())

    # x and y components of the displacement field
    dfx = sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(df)[:, :, 0]))
    dfy = sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(df)[:, :, 1]))
    # if save_dfs:
    #     sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(dfx))),
    #                     dfx_loc + f"dfx_evt_{i+1}.tiff")
    #     sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(dfy))),
    #                     dfy_loc + f"dfy_evt_{i+1}.tiff")

    # Resample the image
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_img)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(1)
    resampler.SetTransform(outTx)
    moving_warped = resampler.Execute(moving_img)
    # if save_warped_wf:
    #     sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(moving_warped))),
    #                     warped_wf_loc + f"warped_wf_evt_{i+1}.tiff")

    # Create and show the flat-field corrected image
    result = sitk.GetArrayFromImage(fixed_img / moving_warped)

    sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(fixed_img / moving_warped))),
                    "/sdf/home/d/dhodge/dhodge_mecl10361/run_" + run_number + "_FFC.tiff")

    # if save_ffc_img:
    #     sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(result))),
    #                     ffc_loc + f"ffc_evt_{i+1}.tiff")

    # Calculate Jacobian given a displacement field. jac > 1 = dilated, jac < 1 = contracted, jac = 1 = no deformation
    # Negative Jacobian values mean that the registration is non-diffeomorphic and not valid
    # if save_jac:
    #     jac = sitk.DisplacementFieldJacobianDeterminant(image1=df)
    #     sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(jac))),
    #                     jac_loc + f"jac_evt_{i+1}.tiff")

    # Generates displacement grid with altered lines (x and y displacements)
#     if save_gridlines:
#         # Create grid image that occupies the same spatial location as the fixed image
#         grid_image = sitk.GridSource(outputPixelType=sitk.sitkFloat32,
#                                      size=fixed_img.GetSize(),
#                                      sigma=(1, 1),
#                                      gridSpacing=(5.0, 5.0),
#                                      spacing=fixed_img.GetSpacing(),
#                                      origin=fixed_img.GetOrigin())
#         grid_image.CopyInformation(moving_img)

#         # Resample the grid
#         grid_resampler = sitk.ResampleImageFilter()
#         grid_resampler.SetReferenceImage(fixed_img)
#         grid_resampler.SetInterpolator(sitk.sitkLinear)
#         grid_resampler.SetDefaultPixelValue(0)
#         grid_resampler.SetTransform(outTx)
#         grid = grid_resampler.Execute(grid_image)
#         sitk.WriteImage(sitk.GetImageFromArray(np.float32(sitk.GetArrayFromImage(grid))),
#                         gridlines_loc + f"gridlines_evt_{i+1}.tiff")
#         # grid = sitk.InvertIntensity(grid)  # Changes it to black background instead of white

plt.figure(figsize=(14, 10))
plt.imshow(result, cmap="Greys_r", clim=(0, 3))
plt.show()

plt.figure(figsize=(14, 10))
plt.imshow(fixed, cmap="Greys_r", clim=(0, 4000))
plt.show()

plt.figure(figsize=(14, 10))
plt.imshow(moving[0], cmap="Greys_r", clim=(0, 15000))
plt.show()

dfxx = np.float32(sitk.GetArrayFromImage(dfx))
dfyy = np.float32(sitk.GetArrayFromImage(dfy))

# set up object grid
Nx = 2560  # Pixels in x
Ny = 2160  # Pixels in y
E = np.array(8285.0, dtype=np.float32)  # Energy of the beam
det_pix_size = np.array(6.5e-6, dtype=np.float32)  # Detector pixel size
lam = (1240.0 / E) * 1e-9  # Beam wavelength
dx_eff = 0.07729e-6
dy_eff = 0.07729e-6
k0 = 2 * np.pi / lam  # Wave number
extent_x = Nx * dx_eff  # Physical grid length in x
extent_y = Ny * dx_eff  # Physical grid length in y
z_eff = 12e-3
fresnel_number = dx_eff ** 2 / (z_eff * lam)

KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=dx_eff))
KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=dy_eff))
kx, ky = np.meshgrid(KX, KY)

Sx = np.array(dfxx, dtype=np.float32)
Sy = np.array(dfyy, dtype=np.float32)


num = FFT(np.arctan2((Sx*dx_eff) , z_eff) + 1j*np.arctan2((Sy*dy_eff) , z_eff))
denom = (1j*kx-ky)
rhs = np.divide(num, denom, out=np.zeros_like(num), where=denom != 0)
phase = k0 * IFFT(rhs)
phase = np.real(phase)

plt.figure(figsize=(10, 8))
plt.imshow(dfyy, cmap="Greys_r")
plt.colorbar()
plt.show()

plt.figure(figsize=(10, 8))
plt.imshow(-phase, cmap="Greys_r")
plt.colorbar()
plt.show()

