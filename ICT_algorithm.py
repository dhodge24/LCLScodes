import numpy as np
from tifffile import imread, imwrite
import scipy.special as sp
import glob
from natsort import natsorted
from tifffile import imread, imwrite
from sklearn.decomposition import PCA
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt
from mechanize import Browser
from scipy.interpolate import interp1d
import joblib

from utilities import FFT, IFFT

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

class CTF_HOMOGENEOUS:
    """
    Reconstructs the phase from one or several holograms for a pure phase- or homogeneous object based on the
    CTF-inversion approach by Peter Cloetens et al.

    lim1 : Default = 1e-3 -- Regularization parameter for low frequencies
    lim2 : Default = 1e-1 -- Regularization parameter for high frequencies
    beta_delta_ratio : Default = 0 -- Fixed ratio between absorption and phase shifts to be assumed in the
                                      reconstruction. The value 0 corresponds to assuming a pure phase object.

    """
    def __init__(self, measurements, fresnel_numbers, lim1=1e-3, lim2=1e-1, beta_delta_ratio=0,
                 initial_guess=None, max_iters=100, rho=1e-15, eta=0.999, min_phase=-np.inf, max_phase=np.inf,
                 support=None, tolerance=1e-3, verbose=False):

        self.initial_guess = initial_guess

        self.measurements = np.array(measurements, dtype=np.float32)
        self.fresnel_numbers = np.array(fresnel_numbers, dtype=np.float32)
        self.lim1 = lim1
        self.lim2 = lim2
        self.beta_delta_ratio = beta_delta_ratio
        self.num_dim = np.ndim(self.measurements)
        if self.num_dim == 2:
            self.measurements = np.expand_dims(self.measurements, axis=0)
        self.num_measurements = self.measurements.shape[0]

        self.max_iters = max_iters
        self.tolerance = tolerance
        self.rho = rho
        self.eta = eta
        self.min_phase = min_phase
        self.max_phase = max_phase
        if support is None:
            self.support = []
        else:
            self.support = support
        self.verbose = verbose
        self.do_iterative_optimization = (len(self.support) > 0 or self.min_phase > -np.inf or self.max_phase < np.inf)
        if self.verbose:
            print("Run iterative optimization: ", self.do_iterative_optimization)

        # SPECIAL CASE: if beta_delta_ratio is sufficiently high, regularization of low frequencies is omitted
        if self.lim1 < 2 * self.num_measurements * self.beta_delta_ratio ** 2:
            self.lim1 = 0

        # Check compatibility of Fresnel numbers
        if not isinstance(self.fresnel_numbers, (int, float, list, tuple, np.ndarray)):
            raise ValueError('fresnel_numbers must be a single number, list, tuple, or array.')
        if self.fresnel_numbers.shape[0] != self.num_measurements:
            raise ValueError('fresnel_numbers must be equal to the number of assigned holograms measurements).')

        self.Ny = self.measurements.shape[-2]
        self.Nx = self.measurements.shape[-1]

        self.it_num = 0

    @staticmethod
    def FFT(x):
        """
        2D Fourier transform
        see: https://github.com/numpy/numpy/issues/13442
        see: https://stackoverflow.com/questions/33846123/when-should-i-use-fftshiftfftfftshiftx-and-when-fftx
        """
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))  # Provides correct magnitude AND phase output

    @staticmethod
    def IFFT(x):
        """
        2D inverse Fourier transform
        see: https://github.com/numpy/numpy/issues/13442
        see: https://stackoverflow.com/questions/33846123/when-should-i-use-fftshiftfftfftshiftx-and-when-fftx
        """
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(x)))  # Provides correct magnitude AND phase output

    def ctf_Reg_Weights(self, fresnel_numbers, lim1, lim2):
        """
        Computes regularization weights in Fourier space, suitable for regularized inversion of the CTF and
        similar reconstruction methods. The main idea, originally proposed by Peter Cloetens, is to create a mask
        that smoothly transitions from one (typically low) regularization parameter lim1 at low Fourier frequencies
        around the central CTF-mimimum to a second value lim2 that determines the regularization in
        the higher Fourier frequencies beyond the first CTF-maximum
        """

        FX = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        FY = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        fx, fy = np.meshgrid(FX, FY)  # Spatial frequency map

        arg = np.pi * (fx ** 2 + fy ** 2) / fresnel_numbers  # Argument of sin and cos for CTF

        sigma = (np.sqrt(2) - 1) / 8  # was 2 on denominator, 8 works better for some cases
        w = 1 / 2 * sp.erfc((np.sqrt(arg) - 1) / (np.sqrt(2) * sigma))
        reg_weights = lim1 * w + lim2 * (1 - w)

        fresnel_numbers_FOV = fresnel_numbers * self.Nx * self.Ny
        freq_cutoff_FOV = np.pi * (fresnel_numbers_FOV / self.Nx)
        w_cutoff_FOV = 1 / 2 * sp.erfc((np.sqrt(fx**2 + fy**2) / freq_cutoff_FOV - 1) / 0.1)
        reg_weights = w_cutoff_FOV * reg_weights + (1 - w_cutoff_FOV) * 10

        return reg_weights

    def ctf_Calc(self):
        """
        This function computes the phase using the Contrast Transfer Function (CTF)
        :return: Phase
        """

        FX = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        FY = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        fx, fy = np.meshgrid(FX, FY)  # Spatial frequency map

        sum_CTF_holograms = 0
        sum_CTF_sq = 0
        for i in range(self.num_measurements):
            arg = np.pi * (fx ** 2 + fy ** 2) / self.fresnel_numbers[i]  # Argument of sin and cos for CTF
            ctf = 2 * np.sin(arg) + 2 * self.beta_delta_ratio * np.cos(arg)  # cos is + instead of -, why?
            sum_CTF_holograms = sum_CTF_holograms + ctf * CTF_HOMOGENEOUS.FFT(self.measurements[i] - 1.0)  # Numerator
            sum_CTF_sq = sum_CTF_sq + ctf ** 2  # Denominator

        # Add regularization weights in Fourier-space that smoothly transition from the value lim1 in the
        # low-frequency regime (around the central CTF-minimum) to lim2 at larger spatial frequencies beyond
        # the first CTF-maximum
        sum_CTF_sq_reg = sum_CTF_sq + self.ctf_Reg_Weights(fresnel_numbers=np.mean(a=self.fresnel_numbers,
                                                                                   axis=0),
                                                           lim1=self.lim1,
                                                           lim2=self.lim2)
        if self.do_iterative_optimization:

            def prox_CTF(f, sigma):
                x = np.real(IFFT((sum_CTF_holograms + FFT((1.0 / sigma) * f)) / (sum_CTF_sq_reg + 1.0 / sigma)))
                return x

            # Assemble proximal map that implements the optional support- and min/max-constraints
            def Id(f):
                return f

            if self.min_phase > -np.inf:
                def prox_Min(f):
                    return np.maximum(f, self.min_phase)
            else:
                prox_Min = Id

            if self.max_phase < np.inf:
                def prox_Max(f):
                    return np.minimum(f, self.max_phase)
            else:
                prox_Max = Id

            if len(self.support):
                # If padding is applied to the data, the support has to be padded as well
                #support = pad(self.support, ((self.pady, self.pady), (self.padx, self.padx)))
                pass

                def prox_Support(f):
                    # original code
                    # f = self.support * f

                    # # For static image
                    # f, _ = fadeoutImage(img=f,
                    #                     fadeMethod='ellipse',
                    #                     ellipseSize=[0.54, 0.54],
                    #                     transitionLength=[50, 50],
                    #                     fadeToVal=None,
                    #                     numSegments=None,
                    #                     bottomApply=False)


                    # For dynamic image
                    # mask = create_circular_mask(size=f.shape[0], percentage=0.54, smooth_pixels=1)
                    # f = extend_horizontally(image=f, mask=mask, percentage_split=1)


                    return f
            else:
                prox_Support = Id

            # Proximal operator of the total constraint functional G
            def prox_Constraints(f):
                return prox_Min(prox_Max(prox_Support(f)))


            def fADMM(prox_H, prox_G, v_hat_start):
                v_hat = v_hat_start
                v_old = 0
                lam_hat = 0
                lam_old = 0
                c_old = np.inf
                t = 1

                x = None
                it = 0
                for it in range(self.max_iters):

                    if self.verbose:
                        print('[FADMM_Restart] Iteration: ', it)

                    # Perform ADMM - step
                    x = prox_H(v_hat - lam_hat)

                    v = prox_G(x + lam_hat, 1.0 / self.rho)
                    lam = lam_hat + x - v
                    resi_primal = np.linalg.norm(x - v)
                    resi_dual = np.linalg.norm(v - v_hat)
                    c = self.rho * (resi_primal ** 2 + resi_dual ** 2)

                    # Compute relative residuals
                    norm_x = np.linalg.norm(x)
                    norm_v = np.linalg.norm(v)
                    norm_v_hat = np.linalg.norm(v_hat)
                    resi_primal = resi_primal / np.maximum(norm_x, norm_v)
                    resi_dual = resi_dual / np.maximum(norm_v, norm_v_hat)

                    if self.verbose:
                        print(f" Relative residuals: primal = {resi_primal:.2e}, dual = {resi_dual:.2e}")

                    # Check stopping conditions
                    if np.maximum(resi_primal, resi_dual) < self.tolerance:
                        print("Condition met...exiting algorithm")
                        break

                    # Check convergence behavior
                    if c < self.eta * c_old:
                        # Case "converging": CONTINUE with extrapolation step
                        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t ** 2))
                        v_hat = v + ((t - 1) / t_new) * (v - v_old)
                        lam_hat = lam + ((t - 1) / t_new) * (lam - lam_old)
                        lam_old = lam
                        c_old = c
                        v_old = v
                        t = t_new
                    else:
                        # Case "not converging": RESTART algorithm with initial step length t = 1
                        t = 1
                        v_hat = v_old
                        lam_hat = lam_old
                        c = c_old / self.eta

                result = x
                num_it = it

                return result, num_it

            # Compute minimizer using a fast ADMM algorithm
            result, _ = fADMM(prox_Constraints, prox_CTF, np.zeros(sum_CTF_holograms.shape, dtype=np.float32))
            return result

        else:
            # End result will be IFFT(CTF * [FFT(I) - 1.0]/[CTF^2 + Reg_Weights])
            result = np.real(CTF_HOMOGENEOUS.IFFT(sum_CTF_holograms / sum_CTF_sq_reg))
            return result


class ICT_HOMOGENEOUS:
    """
    Reconstructs the phase from one or several holograms for a pure phase- or homogeneous object based on the
    CTF-inversion approach by Peter Cloetens et al.

    lim1 : Default = 1e-3 -- Regularization parameter for low frequencies
    lim2 : Default = 1e-1 -- Regularization parameter for high frequencies
    delta_beta_ratio : Default = np.inf -- Fixed ratio between absorption and phase shifts to be assumed in the
                                      reconstruction. The value 0 corresponds to assuming a pure phase object.

    """
    def __init__(self, measurements, fresnel_numbers, lim1=1e-3, lim2=1e-1, delta_beta_ratio=np.inf,
                 initial_guess=None, max_iters=100, rho=1e-15, eta=0.999, min_phase=-np.inf, max_phase=np.inf,
                 support=None, tolerance=1e-3, verbose=False):

        self.initial_guess = initial_guess

        self.measurements = np.array(measurements, dtype=np.float32)
        self.fresnel_numbers = np.array(fresnel_numbers, dtype=np.float32)
        self.lim1 = lim1
        self.lim2 = lim2
        self.delta_beta_ratio = delta_beta_ratio
        self.num_dim = np.ndim(self.measurements)
        if self.num_dim == 2:
            self.measurements = np.expand_dims(self.measurements, axis=0)
        self.num_measurements = self.measurements.shape[0]

        self.max_iters = max_iters
        self.tolerance = tolerance
        self.rho = rho
        self.eta = eta
        self.min_phase = min_phase
        self.max_phase = max_phase
        if support is None:
            self.support = []
        else:
            self.support = support
        self.verbose = verbose
        self.do_iterative_optimization = (len(self.support) > 0 or self.min_phase > -np.inf or self.max_phase < np.inf)
        if self.verbose:
            print("Run iterative optimization: ", self.do_iterative_optimization)

        # Check compatibility of Fresnel numbers
        if not isinstance(self.fresnel_numbers, (int, float, list, tuple, np.ndarray)):
            raise ValueError('fresnel_numbers must be a single number, list, tuple, or array.')
        if self.fresnel_numbers.shape[0] != self.num_measurements:
            raise ValueError('fresnel_numbers must be equal to the number of assigned holograms measurements).')

        self.Ny = self.measurements.shape[-2]
        self.Nx = self.measurements.shape[-1]

        self.it_num = 0

    @staticmethod
    def FFT(x):
        """
        2D Fourier transform
        see: https://github.com/numpy/numpy/issues/13442
        see: https://stackoverflow.com/questions/33846123/when-should-i-use-fftshiftfftfftshiftx-and-when-fftx
        """
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))  # Provides correct magnitude AND phase output

    @staticmethod
    def IFFT(x):
        """
        2D inverse Fourier transform
        see: https://github.com/numpy/numpy/issues/13442
        see: https://stackoverflow.com/questions/33846123/when-should-i-use-fftshiftfftfftshiftx-and-when-fftx
        """
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(x)))  # Provides correct magnitude AND phase output

    def ict_Reg_Weights(self, fresnel_numbers, lim1, lim2):
        """
        Computes regularization weights in Fourier space, suitable for regularized inversion of the CTF and
        similar reconstruction methods. The main idea, originally proposed by Peter Cloetens, is to create a mask
        that smoothly transitions from one (typically low) regularization parameter lim1 at low Fourier frequencies
        around the central ICT-mimimum to a second value lim2 that determines the regularization in
        the higher Fourier frequencies beyond the first ICT-maximum
        """

        FX = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        FY = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        fx, fy = np.meshgrid(FX, FY)  # Spatial frequency map

        arg = np.pi * (fx ** 2 + fy ** 2) / fresnel_numbers  # Argument of sin and cos for CTF

        sigma = (np.sqrt(2) - 1) / 2
        w = 1 / 2 * sp.erfc((np.sqrt(arg) - 1) / (np.sqrt(2) * sigma))
        reg_weights = lim1 * w + lim2 * (1 - w)

        # fresnel_numbers_FOV = fresnel_numbers * self.Nx * self.Ny
        # freq_cutoff_FOV = np.pi * (fresnel_numbers_FOV / self.Nx)
        # w_cutoff_FOV = 1 / 2 * sp.erfc((np.sqrt(fx**2 + fy**2) / freq_cutoff_FOV - 1) / 0.1)
        # reg_weights = w_cutoff_FOV * reg_weights + (1 - w_cutoff_FOV) * 10

        return reg_weights

    def ict_Calc(self):
        """
        This function computes the phase using the Intensity Contrast Transfer (ICT) approach
        :returns Phase
        """

        FX = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        FY = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=1.0))  # Pixel size included in Fresnel number, so d=1.0
        fx, fy = np.meshgrid(FX, FY)  # Spatial frequency map

        sum_ICT_holograms = 0
        sum_ICT_sq = 0
        for i in range(self.num_measurements):
            arg = np.pi * (fx ** 2 + fy ** 2) / self.fresnel_numbers[i]  # Argument of sin and cos for ICT
            ict = self.delta_beta_ratio * np.sin(arg) + np.cos(arg)
            sum_ICT_holograms = sum_ICT_holograms + ict * ICT_HOMOGENEOUS.FFT(self.measurements[i])  # Numerator
            sum_ICT_sq = sum_ICT_sq + ict ** 2  # Denominator

        # Calculate the first maximum
        u_first_max = np.sqrt((1 / (np.pi * lam * z_eff)) * np.arctan(self.delta_beta_ratio))
        # Spatial frequency grid
        FX = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=dx_eff))
        FY = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=dx_eff))
        fx, fy = np.meshgrid(FX, FY)  # Spatial frequency map
        spatial_frequency = np.sqrt(fx ** 2 + fy ** 2)
        # Apply alpha = 0 for frequencies up to the first maximum, and alpha = 1 for higher frequencies
        alpha = np.ones_like(spatial_frequency) * self.lim2
        alpha[spatial_frequency <= u_first_max] = self.lim1
        sum_ICT_sq_reg = sum_ICT_sq + alpha

        # sum_ICT_sq_reg = sum_ICT_sq + self.ict_Reg_Weights(fresnel_numbers=np.mean(a=self.fresnel_numbers,
        #                                                                            axis=0),
        #                                                    lim1=self.lim1,
        #                                                    lim2=self.lim2)

        if self.do_iterative_optimization:

            def prox_ICT(f, sigma):
                x = self.delta_beta_ratio / 2 * np.log(np.real(IFFT((sum_ICT_holograms + FFT((1.0 / sigma) * f)) / (sum_ICT_sq_reg + 1.0 / sigma))))
                return x

            # Assemble proximal map that implements the optional support- and min/max-constraints
            def Id(f):
                return f

            if self.min_phase > -np.inf:
                def prox_Min(f):
                    return np.maximum(f, self.min_phase)
            else:
                prox_Min = Id

            if self.max_phase < np.inf:
                def prox_Max(f):
                    return np.minimum(f, self.max_phase)
            else:
                prox_Max = Id

            if len(self.support):
                # If padding is applied to the data, the support has to be padded as well
                #support = pad(self.support, ((self.pady, self.pady), (self.padx, self.padx)))
                pass

                def prox_Support(f):

                    # mask = create_circular_mask(size=f.shape[0], percentage=0.56, smooth_pixels=1)
                    # f = extend_horizontally(image=f, mask=mask, percentage_split=1)
                    # f = self.support * f

                    # mask = create_circular_mask(size=f.shape[0], percentage=0.54, smooth_pixels=1)
                    # f = extend_horizontally(image=f, mask=mask, percentage_split=1)

                    # f, _ = fadeoutImage(img=f,
                    #                     fadeMethod='ellipse',
                    #                     ellipseSize=[0.54, 0.54],
                    #                     transitionLength=[70, 70],
                    #                     fadeToVal=None,
                    #                     numSegments=20,
                    #                     bottomApply=False)

                    return f
            else:
                prox_Support = Id

            # Proximal operator of the total constraint functional G
            def prox_Constraints(f):
                return prox_Min(prox_Max(prox_Support(f)))


            def fADMM(prox_H, prox_G, v_hat_start):
                v_hat = v_hat_start
                v_old = 0
                lam_hat = 0
                lam_old = 0
                c_old = np.inf
                t = 1

                x = None
                it = 0
                for it in range(self.max_iters):

                    if self.verbose:
                        print('[FADMM_Restart] Iteration: ', it)

                    # Perform ADMM - step
                    x = prox_H(v_hat - lam_hat)

                    v = prox_G(x + lam_hat, 1.0 / self.rho)
                    lam = lam_hat + x - v
                    resi_primal = np.linalg.norm(x - v)
                    resi_dual = np.linalg.norm(v - v_hat)
                    c = self.rho * (resi_primal ** 2 + resi_dual ** 2)

                    # Compute relative residuals
                    norm_x = np.linalg.norm(x)
                    norm_v = np.linalg.norm(v)
                    norm_v_hat = np.linalg.norm(v_hat)
                    resi_primal = resi_primal / np.maximum(norm_x, norm_v)
                    resi_dual = resi_dual / np.maximum(norm_v, norm_v_hat)

                    if self.verbose:
                        print(f" Relative residuals: primal = {resi_primal:.2e}, dual = {resi_dual:.2e}")

                    # Check stopping conditions
                    if np.maximum(resi_primal, resi_dual) < self.tolerance:
                        print("Condition met...exiting algorithm")
                        break

                    # Check convergence behavior
                    if c < self.eta * c_old:
                        # Case "converging": CONTINUE with extrapolation step
                        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t ** 2))
                        v_hat = v + ((t - 1) / t_new) * (v - v_old)
                        lam_hat = lam + ((t - 1) / t_new) * (lam - lam_old)
                        lam_old = lam
                        c_old = c
                        v_old = v
                        t = t_new
                    else:
                        # Case "not converging": RESTART algorithm with initial step length t = 1
                        t = 1
                        v_hat = v_old
                        lam_hat = lam_old
                        c = c_old / self.eta

                result = x
                num_it = it

                return result, num_it

            # Compute minimizer using a fast ADMM algorithm
            result, _ = fADMM(prox_Constraints, prox_ICT, np.zeros(sum_ICT_holograms.shape, dtype=np.float32))
            return result

        else:
            # End result will be IFFT(ICT * [FFT(I)]/[ICT^2 + Reg_Weights])
            result = self.delta_beta_ratio / 2 * np.log(np.real(ICT_HOMOGENEOUS.IFFT(sum_ICT_holograms / sum_ICT_sq_reg)))
            return result


# Define experimental parameters
Ny, Nx = (2500, 2500)  # Grid size
E = np.array(8285.0, dtype=np.float32)  # Energy of the beam
det_pix_size = np.array(6.5e-6, dtype=np.float32)  # Detector pixel size
lam = (1240.0 / E) * 1e-9  # Beam wavelength
dx_eff = 0.07729e-6  # From calc_mag.py
dy_eff = 0.07729e-6
dz_eff = dy_eff
k0 = 2 * np.pi / lam  # Wave number
extent_x = Nx * dx_eff  # Physical grid length in x
extent_y = Ny * dx_eff  # Physical grid length in y
z_eff = 12e-3  # From sim_cu_grid.py
fresnel_number = dx_eff ** 2 / (z_eff * lam)
print(fresnel_number)

# Directory containing the data
run_dir = "run431"
run_number = "431"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)


# Directory containing the dynamic data
run_dir = "run430"
run_number = "430"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"


print("Images Location:", dir_main + all_tiffs)
imgs2 = load_multi_img_data(dir_main + all_tiffs)
print(imgs2.shape)

plt.figure(figsize=(10, 8))
plt.imshow(imgs2, cmap="Greys_r", clim=(0, 3500))
plt.colorbar()
plt.show()

pca = calculate_pca(ref_data=imgs, num_components=20)
corr_img, syn_wf = correct_flatfield(image=imgs2, pca_model=pca)

plt.figure(figsize=(10, 8))
plt.imshow(corr_img, cmap="Greys_r", clim=(0, 3))
plt.colorbar()
plt.show()

E = 8285  # Energy in eV
element = "C8H7Br"  # Single element or a combination of elements, C15H20O6
material_density =  250e-3 #2.2  # From CXRO

# Find delta and beta parameters for Be -- Form here: https://henke.lbl.gov/optical_constants/getdb2.html
br1 = Browser()  # Open browser
br1.open("https://henke.lbl.gov/optical_constants/getdb2.html")  # Open to specified URL
br1.form = list(br1.forms())[0]  # If the form has no name
br1.form['Formula'] = element  # Choose element or combination of elements
br1.form['Density'] = str(material_density)  # Be density is 1.845 g/cc
br1.form['Scan'] = ["Energy"]  # Specify energy
br1.form['Min'] = str(30)  # Minimum x-ray energy to consider -- 30 eV is the min energy allowed
br1.form['Max'] = str(30000)  # Max x-ray energy to consider -- 30000 eV is the max energy allowed
br1.form['Npts'] = str(500)  # More points for more accuracy in interpolation -- 500 is maximum
br1.form['Output'] = ["Text File"]  # Choose text file so we can extract data
req1 = br1.submit()  # Submit the form
data = req1.get_data()  # Obtain the data
data = data.splitlines(True)  # Splits string into a list
data = data[2:]  # Remove title headers and extract only numerical values
E_vals, delta_vals, beta_vals = np.loadtxt(data, unpack=True)

# Plot the refractive index
plt.figure()
plt.loglog(E_vals, delta_vals, color='blue', label='Real part (delta)')
plt.loglog(E_vals, beta_vals, color='red', label='Imaginary part (beta)')
plt.title('Energies vs delta/beta Values for ' + element, fontsize=18)
plt.xlabel('Photon Energy [eV]', fontsize=14)
plt.ylabel('beta/delta Values', fontsize=14)
plt.legend()
plt.show()

# Interpolation to find the most accurate delta value for Be corresponding to a specific beam energy
interp_delta = interp1d(E_vals, delta_vals, kind='linear')
delta = interp_delta(E)
interp_beta = interp1d(E_vals, beta_vals, kind='linear')
beta = interp_beta(E)


print("Real part of the refractive index (delta) is:", delta)
print("Imaginary part of the refractive index (beta) is:", beta)
print("delta/beta ratio: ", delta/beta)
print("beta/delta ratio: ", beta/delta)

ict_alg = ICT_HOMOGENEOUS(measurements=corr_img,
                          fresnel_numbers=fresnel_number.reshape(-1, 1),
                          support=None,
                          lim1=1e-15,  # Regularization for low spatial freq.
                          lim2=1e3,  # Regularization for high spatial freq.
                          delta_beta_ratio=66.82633152596689,  #66.0824690941346
                          max_iters=10,
                          min_phase=-np.inf,
                          max_phase=np.inf,
                          rho=1e-3,
                          eta=0.999,
                          verbose=True)
ph = ict_alg.ict_Calc()
imwrite("/sdf/home/d/dhodge/dhodge_mecl10361/ph.tiff", ph)

plt.figure(figsize=(10, 8))
plt.imshow(ph, cmap="Greys_r")
plt.colorbar()
plt.show()

from skimage.filters import gaussian


class Refractive:
    """Applies refractive framework to the phase retrieval problem. Avoids phase unwrapping altogether by working
    directly with the real and imaginary parts of the sample"""

    def __init__(self, max_real=np.inf, min_real=0, max_imag=np.inf, min_imag=0, imag_negative_scale_factor=0,
                 fwhm_real=0, fwhm_imag=0, delta_over_beta=None, periodic_boundaries=False):

        self.max_real = max_real
        self.min_real = min_real
        self.max_imag = max_imag
        self.min_imag = min_imag
        self.imag_negative_scale_factor = imag_negative_scale_factor # Reflections can be achieved via negative factors
        self.fwhm_real = fwhm_real
        self.fwhm_imag = fwhm_imag
        self.delta_over_beta = delta_over_beta
        self.periodic_boundaries = periodic_boundaries


    def __repr__(self):
        """Indicates the current settings used in the class."""

        s = f'Support object:\n' \
            f'\tmax_real: {self.max_real}\n' \
            f'\tmin_real: {self.min_real}\n' \
            f'\tmax_imag: {self.max_imag}\n' \
            f'\tmin_imag: {self.min_imag}\n' \
            f'\timag_negative_scale_factor: {self.imag_negative_scale_factor}\n' \
            f'\tfwhm_real: {self.fwhm_real}\n' \
            f'\tfwhm_imag: {self.fwhm_imag}\n' \
            f'\tdelta_over_beta: {self.delta_over_beta}\n' \
            f'\tperiodic_boundaries: {self.periodic_boundaries}\n'

        return s

    def eval(self, x, it_num):
        """Applies the projector and returns the error"""

        error_val = np.inf

        # For phase
        real_x = np.real(x)
        imag_x = np.imag(x)

        if self.min_real > -np.inf:
            if abs(self.imag_negative_scale_factor) > 1e-4:
                real_x[real_x < self.min_real] *= -1 * self.imag_negative_scale_factor
            else:
                real_x = np.maximum(real_x, self.min_real)

        if self.max_real < np.inf:
            if abs(self.imag_negative_scale_factor) > 1e-4:
                real_x[real_x > self.max_real] *= 1 * self.imag_negative_scale_factor
            else:
                real_x = np.minimum(real_x, self.max_real)

        # Smoothness for phase
        if self.fwhm_real > 1e-4:
            real_x = gaussian(real_x, sigma=self.fwhm_real / 2.35, truncate=2)  # Same as MATLAB imgaussfilt

        # For absorption
        if self.delta_over_beta is not None:
            imag_x = -real_x / self.delta_over_beta
        else:
            if np.abs(self.imag_negative_scale_factor) > 1e-4:
                idx = imag_x < self.min_imag
                imag_x[idx] *= self.imag_negative_scale_factor
            else:
                imag_x = np.maximum(imag_x, self.min_imag)

            if np.abs(self.imag_negative_scale_factor) > 1e-4:
                idx = imag_x > self.max_imag
                imag_x[idx] *= -1 * self.imag_negative_scale_factor
            else:
                imag_x = np.minimum(imag_x, self.max_imag)

        # Smoothness for absorption
        if self.fwhm_imag > 1e-4:
            imag_x = gaussian(imag_x, sigma=self.fwhm_imag / 2.35, truncate=2)  # Same as MATLAB imgaussfilt

        if self.periodic_boundaries:
            # real_x, _ = fadeoutImage(real_x, fadeMethod='ellipse', fadeToVal=-60, transitionLength=[40, 40],
            #                      ellipseSize=[0.58, 0.58], numSegments=None, angularOffsetSegments=None,
            #                       windowShift=None)

            imag_x = imag_x
            # imag_x, _ = fadeoutImage(imag_x, fadeMethod='ellipse', fadeToVal=None, transitionLength=[1, 1],
            #                      ellipseSize=[0.32, 0.32], numSegments=None, angularOffsetSegments=None,
            #                       windowShift=None)

        x = real_x + 1j * imag_x

        return x, error_val

class ProjectorComposition:
    """Class that implements composition (sequential application) of projectors"""

    def __init__(self, proj1, proj2):
        self.proj1 = proj1
        self.proj2 = proj2

    def eval(self, x, it_num):
        """
        Evaluate the composition of projectors.

        :param x: Image
        :param it_num: Iteration number
        :return: The result of applying the composition of projectors.
        """
        result, err1 = self.proj1.eval(x, it_num)
        result, err2 = self.proj2.eval(result, it_num)
        error = np.minimum(err1, err2)
        return result, error


def croppedArray(array, crop_pre, crop_post=None):
    """Code converted from MATLAB to python from here:
    https://gitlab.gwdg.de/irp/holotomotoolbox/-/blob/master/functions/auxiliary/croparray.m

    This function crops a given numerical array by a specified amount of rows/columns at the beginning and/or
    end of the array

    :param array: Input image to be cropped [N, M] or [N, N]
    :param crop_pre: Tuple of non-negative integers. Amount of rows/columns/etc to crop at the beginning of the array
    along the different dimensions
    :param crop_post: Tuple of non-negative integers, optional Amount rows/columns/etc to crop at the end of the array
    along the different dimensions. If not assigned, cropPost = cropPre (--> symmetric cropping) is assumed.

    :return: Cropped image
    """

    N = array.shape
    num_dimensions = len(N)

    if crop_post is None:
        crop_post = crop_pre

    # If crop_pre and/or crop_post have fewer entries than the number of dimensions of the array, fill with zeros
    crop_pre = np.concatenate((crop_pre, np.zeros(num_dimensions - len(crop_pre)))).astype(int)
    crop_post = np.concatenate((crop_post, np.zeros(num_dimensions - len(crop_post)))).astype(int)

    cropped_array = array.copy()
    for dim in range(num_dimensions):
        if crop_pre[dim] > 0 or crop_post[dim] > 0:
            idx_start = crop_pre[dim]
            idx_end = N[dim] - crop_post[dim]
            idx = tuple(slice(None) if i != dim else slice(idx_start, idx_end) for i in range(num_dimensions))
            cropped_array = cropped_array[idx]
    return cropped_array



def padToSize(img, outputSize, padMethod, padType, padValue):
    """
    padToSize pads or crops an image (either real or complex) to a given size.
    This exactly replicates the MATLAB padarray function -- See: https://www.mathworks.com/help/images/ref/padarray.html


    Parameters
    -----------
    :param img : Numerical real or complex array to be padded -- [N, M]
    :param outputSize : Padded image size -- [P, Q]
    :param padMethod : string, Options are: 'replicate', 'constant'
    :param padType : string, Options are: 'pre', 'post', 'both', 'preandpost', 'postandpre'
              pre:  Pad before the first array element along each dimension.
              post: Pad after the last array element along each dimension.
              both: Pads before the first array element and after the last array element along each dimension.
    :param padValue : constant number/value: e.g, mean value of the image, 0, 1, etc...

    Returns
    -----------
    :returns imgPadded : Numerical array that is padded or cropped
    """

    img = np.array(img)
    imageSize = np.shape(img)
    y, x = imageSize[0], imageSize[1]
    ynew, xnew = outputSize  # Desired output size
    ypad = ynew - y  # padding to add in y
    xpad = xnew - x  # padding to add in x

    if padValue is None:
        padValue = 0.0

    # Crop the image if padding becomes negative
    if (np.array([ypad, xpad]) < 0).any():  # any is a logical OR operation
        imageSize = np.minimum(imageSize, outputSize)
        imgCropped = cropToCenter(img, imageSize)
        return imgCropped

    # Pad the image if padding is positive
    else:
        if padMethod == 'replicate' and padType == 'pre':
            paddedImg = np.pad(img,
                               pad_width=[(int(ypad), 0), (int(xpad), 0)],
                               mode='edge')
            return paddedImg
        if padMethod == 'replicate' and padType == 'post':
            paddedImg = np.pad(img,
                               pad_width=[(0, int(ypad)), (0, int(xpad))],
                               mode='edge')
            return paddedImg
        if padMethod == 'replicate' and padType == 'both':
            pad_top = int(ypad // 2)
            pad_bottom = int(ypad // 2 + ypad % 2)
            pad_left = int(xpad // 2)
            pad_right = int(xpad // 2 + xpad % 2)
            paddedImg = np.pad(img,
                               pad_width=[(pad_top, pad_bottom), (pad_left, pad_right)],
                               mode='edge')
            return paddedImg
        if padMethod == 'replicate' and padType == 'preandpost':
            pad_top = int(np.ceil(ypad / 2))
            pad_bottom = int(np.floor(ypad / 2))
            pad_left = int(np.ceil(xpad / 2))
            pad_right = int(np.floor(xpad / 2))
            paddedImg = np.pad(img,
                               pad_width=[(pad_top, 0), (pad_left, 0)],
                               mode='edge')
            paddedImg = np.pad(paddedImg,
                               pad_width=[(0, pad_bottom), (0, pad_right)],
                               mode='edge')
            return paddedImg
        if padMethod == 'replicate' and padType == 'postandpre':
            pad_top = int(np.floor(ypad / 2))
            pad_bottom = int(np.ceil(ypad / 2))
            pad_left = int(np.floor(xpad / 2))
            pad_right = int(np.ceil(xpad / 2))
            paddedImg = np.pad(img,
                               pad_width=[(0, pad_bottom), (0, pad_right)],
                               mode='edge')
            paddedImg = np.pad(paddedImg,
                               pad_width=[(pad_top, 0), (pad_left, 0)],
                               mode='edge')
            return paddedImg

        if padMethod == 'constant' and padType == 'pre':
            paddedImg = np.pad(img,
                               pad_width=[(int(ypad), 0), (int(xpad), 0)],
                               mode='constant',
                               constant_values=padValue)
            return paddedImg
        if padMethod == 'constant' and padType == 'post':
            paddedImg = np.pad(img,
                               pad_width=[(0, int(ypad)), (0, int(xpad))],
                               mode='constant',
                               constant_values=padValue)

            return paddedImg
        if padMethod == 'constant' and padType == 'both':
            pad_top = int(ypad // 2)
            pad_bottom = int(ypad // 2 + ypad % 2)
            pad_left = int(xpad // 2)
            pad_right = int(xpad // 2 + xpad % 2)
            paddedImg = np.pad(img,
                               pad_width=[(pad_top, pad_bottom), (pad_left, pad_right)],
                               mode='constant',
                               constant_values=padValue)
            return paddedImg
        if padMethod == 'constant' and padType == 'preandpost':
            pad_top = int(np.ceil(ypad / 2))
            pad_bottom = int(np.floor(ypad / 2))
            pad_left = int(np.ceil(xpad / 2))
            pad_right = int(np.floor(xpad / 2))
            paddedImg = np.pad(img,
                               pad_width=[(pad_top, 0), (pad_left, 0)],
                               mode='constant',
                               constant_values=padValue)
            paddedImg = np.pad(paddedImg,
                               pad_width=[(0, pad_bottom), (0, pad_right)],
                               mode='constant',
                               constant_values=padValue)
            return paddedImg
        if padMethod == 'constant' and padType == 'postandpre':
            pad_top = int(np.floor(ypad / 2))
            pad_bottom = int(np.ceil(ypad / 2))
            pad_left = int(np.floor(xpad / 2))
            pad_right = int(np.ceil(xpad / 2))
            paddedImg = np.pad(img,
                               pad_width=[(0, pad_bottom), (0, pad_right)],
                               mode='constant',
                               constant_values=padValue)
            paddedImg = np.pad(paddedImg,
                               pad_width=[(pad_top, 0), (pad_left, 0)],
                               mode='constant',
                               constant_values=padValue)
            return paddedImg


def FFT(img):
    """2D Fourier transform"""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))  # Provides correct magnitude and phase output


def IFFT(img):
    """2D inverse Fourier transform"""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(img)))  # Provides correct magnitude and phase output


def fresnel_propagation_kernel_fourier(Ny, Nx, fresnel_number):
    """ This is the standard propagator variant

    See:
    1. "Digital simulation of scalar optical diffraction: revisiting chirp function sampling criteria and consequences"
        by David G. Voelz
    2. "Computational Fourier Optics" by David G. Voelz. Applied here is the "transfer function approach (TF)" where
        Voelz writes it as H(Fx, Fy) = exp(ikz)exp(-i*pi*lam*z(Fx^2+Fy^2)). Equivalently, this can be written as
        H(kx, ky) = exp(ikz)exp(-i/(4*pi*Fr)*(kx^2+ky^2)). exp(ikz) is ignored since it is just some constant. kx and
        ky are defined here as 2*pi/Nx and 2*pi/Ny multiplied by the values at each point in the array. We divide by
        Δx^2 since it was not included in the spacing for the fftfreq function. Thus, we can rewrite the variables in
        terms of the Fresnel number. Fr is defined as Fr=Δx^2/(z*lam), but is modified if we are in cone beam geometry
        to Fr=Δx_eff^2/(z_eff*lam)

    The regime in which this propagator is valid depends on this condition: Δx >= z*lam / L --> Δx >= z*lam / (N*dx),
    where Δx is the pixel size, z is the propagation distance, and lam is the wavelength

    :param Nx: Length of the object in the x dimension
    :param Ny: Length of the object in the y dimension
    :param fresnel_number: Single Fresnel number used for propagation
    :return: Transfer function (TF) propagation kernel
    """

    condition = 1.0/(Nx*fresnel_number)

    if condition <= 1.0:
        # fftfreq automatically does an ifftshift, so take fftshift to put 0 in the center and take the normal FFT/IFFT.
        # Another option is to leave off the fftshift here and use the  normal numpy fft2 and ifft2 functions (might be
        # better computationally and saves time? For clarity, I will do the first option.)
        # fftfreq is the same as: 2*np.pi*np.fft.ifftshift(np.arange(np.ceil(-Nx/2), np.ceil(Ny/2), 1))/(N*dx)

        KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=1))  # Spacing in Fourier space
        KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=1))  # Spacing in Fourier space
        kx, ky = np.meshgrid(KX, KY)
        kernel = np.exp((-1j / (4 * np.pi * fresnel_number)) * (kx**2 + ky**2))
    else:
        raise ValueError("Not oversampled enough for this propagator. Use another method.")
    return kernel

def fresnel_propagation_kernel_chirp(Ny, Nx, fresnel_number):
    """This is a real space convolution-kernel

    See:
    1. "Digital simulation of scalar optical diffraction: revisiting chirp function sampling criteria and consequences"
        by David G. Voelz
    2. "Computational Fourier Optics" by David G. Voelz. Applied here is the "Impulse Response approach (IR)" where
        Voelz writes it as h(x, y) = exp(ikz)*-i/(lam*z)*exp(i*k/(2*z)*(x^2+y^2)). Equivalently, this can be written as
        h(x, y) = exp(ikz)*-i/(lam*z)*exp(i*pi*Fr*(x^2+y^2)). exp(ikz) is ignored since it is just some constant. Δx^2
        comes out of the x^2 and y^2 since it was not included in the sample spacing in the fftfreq function. Thus, we
        can rewrite the variables in terms of the Fresnel number.

    The regime in which this propagator is valid depends on this condition: Δx <= z*lam / L --> Δx <= z*lam / (N*dx),
    where Δx is the pixel size, z is the propagation distance, and lam is the wavelength

    :param Nx: Length of the object in the x dimension
    :param Ny: Length of the object in the y dimension
    :param fresnel_number: Single Fresnel number used for propagation
    :return: Impulse response (IR) propagation kernel (chirp)
    """

    condition = 1.0 / (Nx * fresnel_number)

    if condition >= 1.0:
        # fftfreq automatically does an ifftshift, so take fftshift to put 0 in the center and take the normal FFT/IFFT.
        # Another option is to leave off the fftshift here and use the  normal numpy fft2 and ifft2 functions (might be
        # better computationally and saves time? For clarity, I will do the first option.)
        # fftfreq is the same as: 2*np.pi*np.fft.ifftshift(np.arange(np.ceil(-Nx/2), np.ceil(Ny/2), 1))/(N*dx)
        X = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=2 * np.pi / Nx))  # Spacing in real space
        Y = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=2 * np.pi / Ny))  # Spacing in real space
        x, y = np.meshgrid(X, Y)
        pre_factor = -1j * np.abs(fresnel_number) * np.sign(fresnel_number)
        kernel = pre_factor * np.exp((1j * np.pi * fresnel_number) * (x ** 2 + y ** 2))
        kernel = FFT(kernel)
    else:
        raise ValueError("Not oversampled enough for this propagator. Use another method.")
    return kernel

def fresnel_propagation_kernel_chirpLimited(Ny, Nx, fresnel_number):
    """Same as chirp, but with an additional modification that limits the scattering angle of image features to
    a physically correct range defined by Abbe's criterion. In particular, this suppresses the artifacts that typically
    arise from the 'chirp' method at larger Fresnel numbers.


    See:
    1. "Digital simulation of scalar optical diffraction: revisiting chirp function sampling criteria
    and consequences" by David G. Voelz
    2. "Computational Fourier Optics" by David G. Voelz
    3. "Time-resolved X-ray phase-contrast tomography" by Aike Ruhlandt (2017)

    OF = np.cos(np.pi / 2 * np.minimum(np.arctan2(np.sqrt(x**2+y**2), z) / np.arcsin(lam / (2*Δx)), 1)**2).
    The OF (obliquity factor) above is the equivalent statement to the one in this code, which is defined as
    OF = cos(pi/2 * minimum(4 * Fr^2 * (x^2 + y^2), 1). Not sure where this was obtained/derived, but it works.

    :param Nx: Length of the object in the x dimension
    :param Ny: Length of the object in the y dimension
    :param fresnel_number: Single Fresnel number used for propagation
    :return: ChirpLimited propagation kernel
    """
    # fftfreq automatically does an ifftshift, so take fftshift to put 0 in the center and take the normal FFT/IFFT.
    # Another option is to leave off the fftshift here and use the  normal numpy fft2 and ifft2 functions (might be
    # better computationally and saves time? For clarity, I will do the first option.)
    # fftfreq is the same as: 2*np.pi*np.fft.ifftshift(np.arange(np.ceil(-Nx/2), np.ceil(Ny/2), 1))/(N*dx)
    X = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=2 * np.pi / Nx))  # Spacing in real space
    Y = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=2 * np.pi / Ny))  # Spacing in real space
    x, y = np.meshgrid(X, Y)
    pre_factor = -1j * np.abs(fresnel_number) * np.sign(fresnel_number)
    kernel = pre_factor * np.exp((1j * np.pi * fresnel_number) * (x ** 2 + y ** 2))
    # Multiply by obliquity factor as proposed in Aike Ruhlandts PhD-thesis (2017)
    theta_div_theta_max = 4 * fresnel_number**2 * (x**2 + y**2)
    obliquity_factor = np.cos((np.pi / 2) * np.minimum(theta_div_theta_max, 1))
    kernel = kernel * obliquity_factor
    kernel = FFT(kernel)
    return kernel

def fresnel_propagation_kernel(Ny, Nx, fresnel_number, prop_method):
    """Propagation methods"""

    if prop_method == 'fourier':
        return fresnel_propagation_kernel_fourier(Ny, Nx, fresnel_number)
    elif prop_method == 'chirp':
        return fresnel_propagation_kernel_chirp(Ny, Nx, fresnel_number)
    elif prop_method == 'chirpLimited':
        return fresnel_propagation_kernel_chirpLimited(Ny, Nx, fresnel_number)
    # elif prop_method == 'AS':  # Need to implement this
    #     pass
    else:
        raise ValueError('Invalid value of the argument method. Admissible choices: '
                             '\'fourier\', \'chirp\', and \'chirpLimited\'.')


class FresnelPropagator:
    """Fresnel propagation for forward and backward"""
    def __init__(self, size_in, fresnel_number, size_pad=None, size_out=None, pad_method='replicate',
                 prop_method='fourier'):
        self.size_in = np.array(size_in)
        self.fresnel_number = fresnel_number
        if isinstance(self.fresnel_number, (int, float)):
            self.fresnel_number = np.array(self.fresnel_number, dtype=np.float32).reshape(-1, 1)  # Make it a 2d array
        self.size_pad = np.array(size_pad) if size_pad is not None else size_pad
        self.size_out = np.array(size_out) if size_out is not None else size_out
        self.pad_method = pad_method
        self.prop_method = prop_method
        self.num_dims = len(self.size_in)

        if self.size_pad is None:
            self.size_pad = self.size_in
        elif len(self.size_pad) != len(self.size_in) or any(self.size_pad < self.size_in):
            raise ValueError('size_pad must be of the same length as size_in AND size_pad >= size_in.')

        if self.size_out is None:
            self.size_out = self.size_pad
        elif len(self.size_out) != len(self.size_in) or any(self.size_out > self.size_pad):
            raise ValueError('size_out must be of the same length as size_in AND size_pad >= size_out.')

        if self.fresnel_number.shape[-1] > 1 and self.fresnel_number.shape[-1] != np.ndim(self.size_in):
            raise ValueError('fresnel_numbers must be 1 or equal to the number of dimensions size_in')

        # Determine padding and cropping amounts, if any
        self.pad_pre = np.ceil((self.size_pad - self.size_in) / 2).astype(int)
        self.pad_post = np.floor((self.size_pad - self.size_in) / 2).astype(int)
        self.crop_pre = np.ceil((self.size_pad - self.size_out) / 2).astype(int)
        self.crop_post = np.floor((self.size_pad - self.size_out) / 2).astype(int)

        # Construct propagation kernel
        self.prop_kernel = fresnel_propagation_kernel(Ny=self.size_pad[-2],
                                                      Nx=self.size_pad[-1],
                                                      fresnel_number=self.fresnel_number,
                                                      prop_method=self.prop_method)

    def forward_propagate(self, im):
            """Propagate Fresnel-propagates a given image according to the internal parameters
            (Fresnel-numbers, padding, etc) of the Fresnel-propagator object.

            :param im: Real space object to forward propagate to detector plane
            :return: Forward propagated image
            """

            N = np.shape(im)

            # Optional padding
            if any(self.size_pad != self.size_in):
                im = padToSize(im,
                               outputSize=[int(self.pad_pre[-2] + N[-2]),
                                           int(self.pad_pre[-1] + N[-1])],
                               padMethod=self.pad_method,
                               padType='pre',
                               padValue=None)

                im = padToSize(im,
                                outputSize=[int(self.pad_pre[-2] + self.pad_post[-2] + N[-2]),
                                            int(self.pad_pre[-1] + self.pad_post[-1] + N[-1])],
                                padMethod=self.pad_method,
                                padType='post',
                                padValue=None)

            # Forward propagation step
            im_forward= IFFT(FFT(im) * self.prop_kernel)

            # Optional cropping
            if any(self.size_pad != self.size_out):
                im_forward = croppedArray(im_forward, crop_pre=self.crop_pre, crop_post=self.crop_post)

            return im_forward

    def back_propagate(self, im):
        """
        :param im: Fourier space object to backward propagate to sample plane
        :return: Backward propagated image
        """

        N = np.shape(im)

        if any(self.size_pad != self.size_out):
            im = padToSize(im,
                           outputSize=[int(self.crop_pre[-2] + N[-2]),
                                       int(self.crop_pre[-1] + N[-1])],
                           padMethod=self.pad_method,
                           padType='pre',
                           padValue=None)

            im = padToSize(im,
                           outputSize=[int(self.crop_pre[-2] + self.crop_post[-2] + N[-2]),
                                       int(self.crop_pre[-1] + self.crop_post[-1] + N[-1])],
                           padMethod=self.pad_method,
                           padType='post',
                           padValue=None)

        # Backward propagation step
        im_backward = IFFT(FFT(im) * np.conj(self.prop_kernel))

        if any(self.size_pad != self.size_in):
            im_backward = croppedArray(im_backward, crop_pre=self.pad_pre, crop_post=self.pad_post)

        return im_backward


class FresnelMagnitude:
    """FresnelMagnitude matches a given image to Fresnel-amplitudes (square-root of measured holograms) by applying
    a magnitude-constraint in the Fresnel domain."""

    def __init__(self, measurements, fresnel_numbers, size_pad=None, size_out=None, pad_method='replicate',
                 prop_method='fourier', projection_order="averaged", representation="angleAmp", x_new=None,
                 application_mask=None, do_M_errors=False, zero_threshold=1e-10, plot_iterates=False, plot_interval=50):

        self.measurements = np.array(measurements, dtype=np.float32)
        self.fresnel_numbers = np.array(fresnel_numbers, dtype=np.float32)
        self.size_pad = size_pad  # Size to pad the array prior to propagation to avoid periodicity artifacts
        self.size_out = size_out  # Must be the same size as measurements
        self.pad_method = pad_method
        self.prop_method = prop_method
        self.num_dim = np.ndim(self.measurements)
        if self.num_dim == 2:
            self.measurements = np.expand_dims(self.measurements, axis=0)
        self.num_measurements = self.measurements.shape[0]
        self.x_new = x_new
        self.projection_order = projection_order
        self.representation = representation
        self.application_mask = application_mask
        self.do_M_errors = do_M_errors
        self.zero_threshold = zero_threshold
        self.plot_iterates = plot_iterates
        self.plot_interval = plot_interval
        self.size_img = np.shape(self.measurements)

        # Check compatibility of input measurements and Fresnel numbers
        if not isinstance(self.fresnel_numbers, (int, float, list, tuple, np.ndarray)):
            raise ValueError('fresnel_numbers must be a single number, 1D, or 2D array.')
        if self.fresnel_numbers.shape[0] != self.num_measurements:
            raise ValueError(
                'fresnel_numbers.shape[0] must be equal to the number of assigned holograms measurements).')
        if self.fresnel_numbers.shape[-1] != 1 and self.fresnel_numbers.shape[-1] != 2:
            raise ValueError(
                'fresnel_numbers[0] must be either 1 (no astigmatism) or 2 (possibly astigmatic setting).')

        if self.application_mask is None:
            self.application_mask = np.empty((0, 0))
            self.application_mask = np.repeat(self.application_mask[np.newaxis, ...],
                                              repeats=self.num_measurements,
                                              axis=0)
        else:
            self.applicationMask = application_mask

        self.prop = []
        for i in range(self.num_measurements):
            self.prop.append(FresnelPropagator(size_in=self.size_img[1:],
                                               fresnel_number=self.fresnel_numbers[i, :],
                                               size_pad=self.size_pad,
                                               size_out=self.size_out,
                                               pad_method=self.pad_method,
                                               prop_method=self.prop_method))

    def __repr__(self):
        """Parameters currently set for the class"""

        s = f'\n' \
            f'\tnum_measurements: {self.num_measurements}\n' \
            f'\tfresnel_numbers: {self.fresnel_numbers}\n' \
            f'\tsize_pad: {self.size_pad}\n' \
            f'\tsize_out: {self.size_out}\n' \
            f'\tpad_method: {self.pad_method}\n' \
            f'\tprojection_order: {self.projection_order}\n' \
            f'\tplot_interval: {self.plot_interval}\n' \
            f'\tdo_M_errors: {self.do_M_errors}\n' \
            f'\tzero_threshold: {self.zero_threshold}\n' \
            f'\tplot_iterates: {self.plot_iterates}\n' \
            f'\tplot_interval: {self.plot_interval}\n'

        return s

    def eval(self, x, it_num):
        """
        :param x: Object guess -- 2-dimensional guess for the refractive object function
        :param it_num: Current iteration number
        :return: Evaluated results for object "x" and residuals "residual"
        """""

        def eval_averaged(x, current_iter):
            """Conventional holography update -- See "Phase retrieval for near-field X-ray imaging beyond
            linearisation or compact support".

            :param x: Object guess (obj transmission function) -- 2-dimensional guess for the refractive object function
            :param current_iter: Iteration number
            :return: x -- updated object
                     abs_x -- magnitude
            """

            x_old = x
            x_new = np.zeros_like(x_old, dtype=complex)
            abs_x_arrays = []
            for i in range(self.num_measurements):
                tmp, abs_x = self.eval_base(x=x_old,
                                            M=self.measurements[i],
                                            prop=self.prop[i],
                                            mask=self.application_mask[i],
                                            current_iteration=current_iter)
                x_new = x_new + tmp
                abs_x_arrays.append(abs_x)
            abs_x = np.array(abs_x_arrays, dtype=np.float32)

            if self.do_M_errors:
                residual = np.linalg.norm(abs_x - self.measurements)
            else:
                residual = np.inf

            x = x_new / self.num_measurements
            return x, residual

        def eval_averaged_refractive(x, current_iter):
            """Obtain the refractive object function by averaging over 1+ object distances

            :param x: Object guess (refractive obj function)  -- 2-dimensional guess for the refractive object function
            :param current_iter: Iteration number
            :return: x -- Refractive object function, updated object
                     residual -- residuals
            """
            x_old = np.exp(1j * x)  # Object transmission function, x is the refractive object function
            x_new = np.zeros_like(x_old, dtype=complex)
            max_O = np.max(np.abs(x_old) ** 2)
            abs_x_arrays = []
            for i in range(self.num_measurements):
                tmp, abs_x = self.eval_base(x=x_old,
                                            M=self.measurements[i],
                                            prop=self.prop[i],
                                            mask=self.application_mask[i],
                                            current_iteration=current_iter)
                x_new = x_new + tmp
                abs_x_arrays.append(abs_x)

            abs_x = np.array(abs_x_arrays, dtype=np.float32)
            if self.do_M_errors:
                residual = np.linalg.norm(abs_x - self.measurements)
                print(residual)
            else:
                residual = np.inf

            # Equations 15 and 16 in Wittwer manuscript
            x = x - ((1.0 / self.num_measurements) * -1j * np.conj(x_old) / max_O * x_new)

            return x, residual

        if self.projection_order == 'averaged':
            x, residual = eval_averaged(x, it_num)
            return x, residual

        elif self.projection_order == 'averagedRefractive':
            x, residual = eval_averaged_refractive(x, it_num)
            return x, residual

        else:
            raise ValueError('Undefined projection order {}. Options are "averaged" and '
                             '"averagedRefractive"'.format(self.projection_order))

    def eval_base(self, x, M, prop, mask, current_iteration):
        """
        See:
        1) Phase retrieval framework for direct reconstruction of the projected refractive index applied to ptychography
           and holography by Wittwer et al.
        2) Phase retrieval for near-field X-ray imaging beyond linearisation or compact support by Hagemann et al.

        :param x: object transmission function (not the refractive object function). This is the exponential of the
                  refractive object function
        :param M: Measurements
        :param prop: Propagator for particular Fresnel number
        :param mask: Mask for diffraction image, if any
        :param current_iteration: Current iteration number
        :return: updated object transmission function and residuals
        """
        x = prop.forward_propagate(x)
        # Apply the magnitude-constraint to Fresnel-propagated array
        abs_x = abs(x)

        non_zero_idx = (abs_x >= self.zero_threshold)
        if np.all(non_zero_idx):
            if self.representation == "refractive":
                self.x_new = x * (1 - (M / abs_x))  # Refractive -- See eq. 16 Wittwer
            else:
                self.x_new = x * (M / abs_x)  # Conventional -- See eq. 2 Hagemann
        else:
            self.x_new = M
            self.x_new[non_zero_idx] = (M[non_zero_idx] / abs_x[non_zero_idx]) * x[non_zero_idx]

        if not mask:  # if mask.size == 0:
            x = self.x_new
        else:
            if self.representation == "refractive":
                x = self.x_new * mask + x * (1 - mask)
            else:
                x[mask] = self.x_new[mask]

        x = prop.back_propagate(x)

        if self.plot_iterates and current_iteration % self.plot_interval == 0:
            # plot code omitted
            pass

        return x, abs_x


class Support:
    """This projector applies a support constraint in the sample plane. This differs from the SupportAdaptation class
    where the support changes every iteration"""

    def __init__(self, supp, value_outside_supp):
        self.supp = supp
        if value_outside_supp is None:
            self.value_outside_supp = 1
        else:
            self.value_outside_supp = value_outside_supp

    def eval(self, x, it_num):
        x = x * self.supp + self.value_outside_supp * (1 - self.supp)
        error = np.inf
        return x, error


"""Projection algorithm"""

class ProjectionAlgorithm:
    """Provides general implementations of several projection algorithms for phase retrieval"""
    def __init__(self, PM, PS, guess, roi_size, iterations=100, algorithm="AP", do_M_errors=False, do_S_errors=False,
                 do_gap=False, do_convergence_history=False, abort_threshold=-7.2, abort_threshold_PM=-7.2,
                 abort_threshold_PS=-7.2, abort_average_iterations=100, plot_iterates=True, plot_interval=10,
                 add_momentum=False, acceleration_start_at=100, acceleration_stop_at=100,acceleration_frequency=5,
                 eta=1.5, gamma=0.9, do_refractive=True):

        self.PM = PM
        self.PS = PS

        # Algorithm parameters
        self.iterations = iterations
        self.algorithm = algorithm

        # Track errors
        self.do_M_errors = do_M_errors  # Errors with respect to measurement
        self.do_S_errors = do_S_errors  # Errors with respect to PS constraint
        self.do_gap = do_gap  # |P_S(x) - P_M(x)|/N
        self.do_convergence_history = do_convergence_history  # |x_n - x_(n-1)|

        # Error measures
        self.convergence_history = []
        self.gap = []
        self.error_PM = []
        self.error_PS = []

        # # Abort Criteria
        # self.abort_threshold = abort_threshold  # Early abort criteria for convergence
        # self.abort_threshold_PM = abort_threshold_PM  # Early abort criteria for PM
        # self.abort_threshold_PS = abort_threshold_PS  # Early abort criteria for PS
        # self.abort_average_iterations = abort_average_iterations

        # Plotting
        self.plot_iterates = plot_iterates
        self.plot_interval = plot_interval
        self.roi_size = roi_size

        # Momentum options
        self.add_momentum = add_momentum
        self.acceleration_start_at = acceleration_start_at
        self.acceleration_stop_at = acceleration_stop_at
        self.acceleration_frequency = acceleration_frequency
        self.eta = eta
        self.gamma = gamma
        self.do_refractive = do_refractive

        self.curr_iteration = 0
        self.converged = False
        self.x = guess
        self.x_old = self.x
        self.x_v = None
        self.x_grad = None

        # Choose algorithm
        if self.algorithm == 'AP':
            self.update = self.update_AP
        elif algorithm == 'NAG':
            self.update = self.update_NAG
            self.add_momentum = False
        else:
            TypeError(f"Undefined algorithm: {self.algorithm}")

        print(f"Using algorithm: {self.algorithm}")

    def execute(self, iterations):
        """Execute the algorithm"""
        self.converged = False
        self.convergence_history = np.zeros((iterations, 1))
        self.gap = np.zeros((iterations, 1))
        self.error_PM = np.ones((iterations, 1)) * np.inf
        self.error_PS = np.ones((iterations, 1)) * np.inf

        if iterations is None:
            iterations = self.iterations

        while not self.converged and self.curr_iteration < iterations:
            self.iterate()

        self.x, residual = self.PM.eval(self.x, it_num=0)
        self.x, residual = self.PS.eval(self.x, it_num=0)
        return self.x, residual


    def iterate(self):
        """Iterate to find the solution"""
        global fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8
        global ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8
        it_num = int(self.curr_iteration)
        self.curr_iteration += 1
        self.x_old = self.x
        self.x, x_PM, self.error_PM, self.error_PS = self.update(x=self.x,
                                                                 PM=self.PM,
                                                                 PS=self.PS,
                                                                 it_num=it_num,
                                                                 error_PM=self.error_PM,
                                                                 error_PS=self.error_PS)

        # Calculation of convergence: convergence = |(x_n) - (x_{n-1})|_2
        if self.do_convergence_history and it_num >= 0:
            self.convergence_history[it_num] = np.linalg.norm(self.x - self.x_old, ord="fro")
            if self.plot_iterates and it_num == 0:
                pass
                # fig1, ax1 = plt.subplots()
                # fig2, ax2 = plt.subplots()
            if self.plot_iterates and it_num % self.plot_interval == 0:
                pass

                # plotUpdate(data=np.log10(self.convergence_history + 1),
                #            fig=fig1,
                #            ax=ax1,
                #            title='Convergence iteration ' + str(it_num))
                # ax1.set_xscale('log')
                #
                # figureUpdate(img=abs(self.x-self.x_old),
                #              fig=fig2,
                #              ax=ax2,
                #              title='Difference to previous iteration ' + str(it_num))

        if self.add_momentum:
            """Add momentum"""

            if self.x_v is None:
                self.x_v = np.zeros_like(self.x)
                self.x_grad = np.zeros_like(self.x)

            if it_num == (self.acceleration_start_at - self.acceleration_frequency):
                self.x_grad = self.x
                print("Adding Momentum")

            if it_num < self.acceleration_start_at or it_num % self.acceleration_frequency == 1:
                return

            # Evaluate function
            self.x_grad, _, _, _ = self.update(x=self.x - self.gamma * self.x_v,
                                               PM=self.PM,
                                               PS=self.PS,
                                               it_num=it_num,
                                               error_PM=self.error_PM,
                                               error_PS=self.error_PS)

            # Calculate gradient
            self.x_grad = (self.x - self.gamma * self.x_v) - self.x_grad
            self.x_v = self.gamma * self.x_v + self.eta * self.x_grad
            self.x = self.x - self.x_v
            return self.x

        # Calculation of gap: gap = |PM(x_n) - PS(x_n)|_2
        if self.do_gap:
            x_PS, _ = self.PS.eval(self.x_old, it_num=it_num)
            self.gap[it_num] = np.linalg.norm(x_PM - x_PS, ord="fro")

        if self.plot_iterates and it_num % self.plot_interval:
            if self.do_refractive:
                if self.plot_iterates and it_num == 0:
                    pass
                    # fig3, ax3 = plt.subplots()
                    # fig4, ax4 = plt.subplots()

                pass
                # plt.figure()
                # plt.imshow(cropToCenter(np.real(self.x), newSize=self.roi_size))
                # plt.show()
                #
                # plt.figure()
                # plt.imshow(cropToCenter(np.imag(self.x), newSize=self.roi_size))
                # plt.show()

                # # Plot real part
                # figureUpdate(img=cropToCenter(np.real(self.x), newSize=self.roi_size),
                #              fig=fig3,
                #              ax=ax3,
                #              title='Real Part - iteration ' + str(it_num))
                #
                # # Plot imaginary part
                # figureUpdate(img=cropToCenter(np.imag(self.x), newSize=self.roi_size),
                #              fig=fig4,
                #              ax=ax4,
                #              title='Imaginary Part - iteration ' + str(it_num))

            else:
                if self.plot_iterates and it_num == 0:
                    pass
                    # fig5, ax5 = plt.subplots()
                    # fig6, ax6 = plt.subplots()


                pass

                # plt.figure()
                # plt.imshow(cropToCenter(np.angle(self.x), newSize=self.roi_size))
                # plt.show()
                #
                # plt.figure()
                # plt.imshow(cropToCenter(np.abs(self.x), newSize=self.roi_size))
                # plt.show()

                # # Plot real part
                # figureUpdate(img=cropToCenter(np.angle(self.x), newSize=self.roi_size),
                #              fig=fig5,
                #              ax=ax5,
                #              title='Angle - iteration ' + str(it_num))
                #
                # # Plot imaginary part
                # figureUpdate(img=cropToCenter(np.abs(self.x), newSize=self.roi_size),
                #              fig=fig6,
                #              ax=ax6,
                #              title='Absolute Value - iteration ' + str(it_num))


        if self.do_M_errors and self.plot_iterates and it_num % self.plot_interval:
            if self.plot_iterates and it_num == 0:
                pass
                # fig5, ax5 = plt.subplots()
                # fig6, ax6 = plt.subplots()
            pass
            # plotUpdate(data=np.log10(self.error_PM + 1),
            #            fig=fig7,
            #            ax=ax7,
            #            title='Magnitude Error - iteration ' + str(it_num))
            # ax1.set_xscale('log')

        if self.do_gap and self.plot_iterates and it_num % self.plot_interval:
            if self.plot_iterates and it_num == 0:
                pass
                # fig5, ax5 = plt.subplots()
                # fig6, ax6 = plt.subplots()

            pass
            # plt.figure()
            # plt.plot(self.gap)
            # plt.show()

            # plotUpdate(data=np.log10(self.gap + 1),
            #            fig=fig8,
            #            ax=ax8,
            #            title='Gap - iteration ' + str(it_num))
            # ax1.set_xscale('log')

    def update_AP(self, x, PM, PS, it_num, error_PM, error_PS):
        """
        AP = Alternating Projections: x_{n+1} = PS(PM(x_n))

        :param x: Object transmission function
        :param PM: Projection onto the measurements
        :param PS: Projector in the sample plane
        :param it_num: Current iteration
        :param error_PM: Errors with respect to the measurements
        :param error_PS: Errors with respect to the sample constraint
        :return:
        """
        # Project on M
        x_PM, self.error_PM[it_num] = PM.eval(x, it_num)
        # Project on S
        x_new, self.error_PS[it_num] = PS.eval(x_PM, it_num)
        return x_new, x_PM, self.error_PM, self.error_PS

    def update_NAG(self, x, PM, PS, it_num, error_PM, error_PS):
        """
        NAG = Nesterov Accelerated Gradient update
        See:
        1) https://jlmelville.github.io/mize/nesterov.html#nag

        :param x: Object transmission function
        :param PM: Projection onto the measurements
        :param PS: Projector in the sample plane
        :param it_num: Current iteration
        :param error_PM: Errors with respect to the measurements
        :param error_PS: Errors with respect to the sample constraint
        :return:
        """

        if self.x_v is None:
            self.x_v = x
            self.x_grad = self.x_v

        x_PM, _, _, _ = self.update_AP(self.x_v, PM, PS, it_num, error_PM, error_PS)
        x_new = self.x_v + self.eta * (x_PM - self.x_v)
        self.x_v = x_new + self.gamma * (x_new - x)
        return x_new, x_PM, self.error_PM, self.error_PS


rec_size = [3000, 3000]
size_out = [2160, 2560]
roi_size = [1500, 1500]
iterations = 500

guess = np.zeros_like(ph)
mask = np.ones_like(ph)

PSupp = Support(supp=mask,
                value_outside_supp=0)

PRef = Refractive(max_real=6,
                  min_real=-6,
                  max_imag=0.05,
                  min_imag=0.0,
                  imag_negative_scale_factor=0,
                  fwhm_real=2,
                  fwhm_imag=0,
                  delta_over_beta=np.inf,
                  periodic_boundaries=True)

PS = ProjectorComposition(PRef, PSupp)


PM = FresnelMagnitude(measurements=np.sqrt(corr_img),
                      fresnel_numbers=fresnel_number.reshape(-1, 1),
                      size_pad=rec_size,
                      size_out=size_out,
                      pad_method='replicate',
                      prop_method='fourier',
                      projection_order="averagedRefractive",
                      representation="refractive",
                      x_new=None,
                      application_mask=None,
                      do_M_errors=True,
                      zero_threshold=1e-10,
                      plot_iterates=False,
                      plot_interval=100)

ProjAlg = ProjectionAlgorithm(PM=PM,
                              PS=PS,
                              guess=guess,
                              roi_size=roi_size,
                              add_momentum=False,
                              do_convergence_history=False,
                              acceleration_start_at=1,
                              acceleration_stop_at=100,
                              acceleration_frequency=1,
                              eta=1.2,
                              gamma=0.9,
                              algorithm="NAG")

reco = ProjAlg.execute(iterations=iterations)





