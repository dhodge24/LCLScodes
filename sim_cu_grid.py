"""

The purpose of this code is to simulate the copper grid to compare with the experimental grid so we can
determine the defocus distance, which can be used for phase retrieval for iterative or deterministic codes.

"""

import numpy as np
import matplotlib.pyplot as plt
from mechanize import Browser
from scipy.interpolate import interp1d
from tqdm import tqdm
from tifffile import imwrite
import glob
from natsort import natsorted
from tifffile import imread, imwrite
from scipy.ndimage import map_coordinates

from utilities import cropToCenter, FFT, IFFT

def make_ellipsoid(x_coords, y_coords, z_coords, a_length, b_length, c_length):
    """
    :param x_coords: Contains the x-coordinates for each point in the bounding box
    :param y_coords: Contains the y-coordinates for each point in the bounding box
    :param z_coords: Contains the z-coordinates for each point in the bounding box
    :param a_length: Length of the semi-major axis in x in pixels
    :param b_length: Length of the semi-major axis in y in pixels
    :param c_length: Length of the semi-major axis in z in pixels

    :return: An ellipsoid shape (the voxels for the ellipsoid) within a bounding box are set to true (1's)
    """
    return (x_coords / a_length) ** 2 + (y_coords / b_length) ** 2 + (z_coords / c_length) ** 2 <= 1


def cropToCenter(img, newSize):
    """Code converted from MATLAB to python from here:
    https://gitlab.gwdg.de/irp/holotomotoolbox/-/blob/master/functions/imageProcessing/cropPadWindow/cropToCenter.m

    cropToCenter returns the central part of a 2d or 3d input array. It trims downs the input image and leaves
    the  coordinate grid untouched. If a resampling is required, use cropToCenterSubpixel, to interpolate the output
    (over 1 pixel difference)

        Parameters
        -----------
        :param img : Numerical array to crop of size [N, M]
        :param newSize : Size in which to crop the numerical array [N, M]

        Returns
        -----------
        :returns croppedImg : Numerical array that is cropped
    """
    img = np.array(img)
    imageSize = np.array(np.shape(img), dtype=np.float32)  # Image shape
    #[y, x] = imageSize[0], imageSize[1]
    y, x = imageSize[0], imageSize[1]

    assert newSize[0] <= y, 'Output height is larger than the input.'
    assert newSize[1] <= x, 'Output width is larger than the input.'

    # Note: if N or M is even and N or M odd, then the (M/2)+1 element is the center, the same holds for N. This is the
    # location of the 0th order in a FFT of an image with even number of pixels.

    newSizey = newSize[0]
    newSizex = newSize[1]
    rawOffset = (np.asarray([y, x]) - np.asarray(newSize)) / 2 + 1
    rawOffsety = rawOffset[0]
    rawOffsetx = rawOffset[1]
    offsety = int(np.ceil(rawOffsety)) - 1
    offsetx = int(np.ceil(rawOffsetx)) - 1
    offsetEndy = offsety + newSizey
    offsetEndx = offsetx + newSizex
    croppedImg = img[offsety:offsetEndy, offsetx: offsetEndx]

    return croppedImg

def make_Gaussian(size, fwhm=1200, center=None, exponent=1.0):
    """
    Make a square Gaussian kernel with adjustable sharpness.

    size: int
        The length of a side of the square.
    fwhm: float
        Full-width-half-maximum, which can be thought of as an effective radius.
    center: tuple of two ints
        The coordinates of the center of the Gaussian. If None, the center is the middle of the image.
    exponent: float
        A factor to control the sharpness of the falloff. Higher values result in faster falloff.
    """

    # Convert FWHM to standard deviation (sigma)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

    x = np.arange(-size // 2, size // 2, 1, float)
    y = x[:, np.newaxis]

    if center is None:
        x0 = y0 = size // 2
    else:
        x0, y0 = center

    return np.exp(-(((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2)) ** exponent)


def make_top_hat(size, fwhm=1200, center=None):
    """
    Make a square top hat function with a specified width.

    size: int
        The length of a side of the square.
    fwhm: float
        Full-width-half-maximum, which can be thought of as an effective diameter.
    center: tuple of two ints
        The coordinates of the center of the top hat. If None, the center is the middle of the image.
    """

    radius = fwhm / 2  # Radius is half of the FWHM

    x = np.arange(-size // 2, size // 2, 1, float)
    y = x[:, np.newaxis]

    if center is None:
        x0 = y0 = size // 2
    else:
        x0, y0 = center

    # Top hat function
    top_hat = np.sqrt((x - x0) ** 2 + (y - y0) ** 2) <= radius

    return top_hat

def create_circular_mask(size, percentage, smooth_pixels):
    """
    Create a circular mask of a certain percentage of the grid size with smoothed edges.

    size: int
        The length of a side of the square grid.
    percentage: float
        The percentage of the grid size that the circle should occupy (0 to 100).
    smooth_pixels: int
        The number of pixels over which the edges should be smoothed.

    Returns
    -------
    mask: 2D numpy array
        The circular mask with values smoothly transitioning from 1 inside the circle to 0 outside.
    """
    radius = percentage * (size / 2)  # Convert percentage to radius
    y, x = np.ogrid[:size, :size]
    center = (size // 2, size // 2)
    distance_from_center = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)

    # Create a circular mask with a smooth transition
    mask = np.ones((size, size))
    mask[distance_from_center > radius + smooth_pixels] = 0
    transition_zone = (distance_from_center >= radius) & (distance_from_center <= radius + smooth_pixels)
    mask[transition_zone] = np.cos((distance_from_center[transition_zone] - radius) * (np.pi / (2 * smooth_pixels)))

    return mask


def FFT(img):
    """2D Fourier transform"""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))  # Provides correct magnitude and phase output


def IFFT(img):
    """2D inverse Fourier transform"""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(img)))  # Provides correct magnitude and phase output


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

    condition = 1.0 / (Nx * fresnel_number)

    if condition <= 1.0:
        # fftfreq automatically does an ifftshift, so take fftshift to put 0 in the center and take the normal FFT/IFFT.
        # Another option is to leave off the fftshift here and use the  normal numpy fft2 and ifft2 functions (might be
        # better computationally and saves time? For clarity, I will do the first option.)
        # fftfreq is the same as: 2*np.pi*np.fft.ifftshift(np.arange(np.ceil(-Nx/2), np.ceil(Ny/2), 1))/(N*dx)

        KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=1))  # Spacing in Fourier space
        KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=1))  # Spacing in Fourier space
        kx, ky = np.meshgrid(KX, KY)
        kernel = np.exp((-1j / (4 * np.pi * fresnel_number)) * (kx ** 2 + ky ** 2))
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

    The regime in which this propagator is valid depends on this condition: Δx <= z*lam / L ---> Δx <= z*lam / (N*dx),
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
    theta_div_theta_max = 4 * fresnel_number ** 2 * (x ** 2 + y ** 2)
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
        im_forward = IFFT(FFT(im) * self.prop_kernel)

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


def simulate_hologram(fresnel_number, phase_image, beam=None, absorption_image=None, size_pad=None, size_out=None,
                      beta_over_delta_ratio=0, pad_method='replicate', prop_method='fourier', simulate_linear=False):
    """

    beta_delta_ratio : Default = 0
    Fixed ratio between absorption and phase shifts.

    phase_image : Numerical array
    Numerical array (2D image) used to simulate the projected phase shift of an object defined as the negative integral
    over the phase shifting component delta of the refractive index along the direction of propagation through the
    object; only 2D arrays with negative values are accepted

    absorption_image : Default = None
    Numerical array (2D image) used to simulate the projected absorption of an object defined as the negative integral
    over the absorption component beta of the refractive index along the direction of propagation through the object.
    Only 2D arrays with positive values are accepted. If left empty, the projected absorption is calculated by
    beta_delta_ratio * phase_image.

    simulate_linear : Default = False
    Simulate using the linear or nonlinear model of x-ray phase-contrast imaging
"""

    # fresnel_number = np.array(fresnel_number).reshape(-1, 1)

    if beam is None:
        beam = np.ones_like(phase_image)

    # Make sure that phaseImage only contains negative values
    if len(phase_image[phase_image > 0]) > 0:
        raise ValueError('Positive values exist. Please use only images containing negative values for phase_image.')

    # Construct mixed phase- and absorption-image
    if absorption_image is None:
        phase_abs_image = (beta_over_delta_ratio + 1j) * phase_image
    else:
        # Make sure that absorption_image only contains positive values
        if len(absorption_image[absorption_image < 0]) > 0:
            raise ValueError('Negative values exist. Please use only images containing positive values for '
                             'absorption_image.')

        phase_abs_image = 1j * phase_image - absorption_image

    # Set up propagator
    fp = FresnelPropagator(size_in=phase_image.shape,
                           fresnel_number=fresnel_number,
                           size_pad=size_pad,
                           size_out=size_out,
                           pad_method=pad_method,
                           prop_method=prop_method)

    # Simulate hologram using the linear or nonlinear model of X-ray phase contrast
    if simulate_linear:
        hologram = 1 + 2 * np.real(fp.forward_propagate(beam * phase_abs_image))
    else:
        hologram = np.abs(fp.forward_propagate(beam * np.exp(phase_abs_image))) ** 2

    return hologram, phase_abs_image

# Save and plot options
save = False
plot_index_of_refrac = False

# Define experimental parameters
Ny, Nx = (2500, 2500)  # Grid size
E = np.array(8285.0, dtype=np.float32)  # Energy of the beam
det_pix_size = np.array(6.5e-6, dtype=np.float32)  # Detector pixel size
lam = (1240.0 / E) * 1e-9  # Beam wavelength
dx_eff = 0.07729e-6
dy_eff = 0.07729e-6
dz_eff = dy_eff
k0 = 2 * np.pi / lam  # Wave number
extent_x = Nx * dx_eff  # Physical grid length in x
extent_y = Ny * dx_eff  # Physical grid length in y

# Define box physical and pixel length to contain ellipsoids
Lz = 84.5e-6  # Length of the box in z-direction (propagation direction)
Nz = int(Lz / dx_eff)  # Define the number of grid points (pixels) in the z-direction

# Find delta and beta parameters from CXRO
# Form here: https://henke.lbl.gov/optical_constants/getdb2.html
br = Browser()  # Open browser
br.open("https://henke.lbl.gov/optical_constants/getdb2.html")  # Open to specified URL
br.form = list(br.forms())[0]  # If the form has no name
br.form['Formula'] = 'SiO2'  # Choose element or combination of
br.form['Density'] = str(2.2)  # SiO2 density is 2.2 g/cc
br.form['Scan'] = ["Energy"]  # Specify energy
br.form['Min'] = str(30)  # Minimum x-ray energy to consider -- 30 eV is the min energy allowed
br.form['Max'] = str(30000)  # Max x-ray energy to consider -- 30000 eV is the max energy allowed
br.form['Npts'] = str(500)  # More points for more accuracy in interpolation -- 500 is maximum
br.form['Output'] = ["Text File"]  # Chooses text file so I can extract data
req = br.submit()  # Submit the form
data = req.get_data()  # Obtain the data
data = data.splitlines(True)  # Splits string into a list
data = data[2:]  # Remove title headers and extract only numerical values
E_vals, delta_vals, beta_vals = np.loadtxt(data, unpack=True)  # Obtain the delta and beta values

plt.figure()
plt.loglog(E_vals, delta_vals, color='blue', label='Real part (delta)')
plt.loglog(E_vals, beta_vals, color='red', label='Imaginary part (beta)')
plt.title('Energies vs delta/beta Values for SiO2', fontsize=18)
plt.xlabel('Photon Energy [eV]', fontsize=14)
plt.ylabel('beta/delta Values', fontsize=14)
plt.legend()
plt.show()

# Interpolation to find the most accurate delta/beta values corresponding to a specific beam energy
func_delta = interp1d(E_vals, delta_vals, kind='linear')
delta = func_delta(E)  # Phase -- refractive portion in the refractive index n=1-delta+i*beta
func_beta = interp1d(E_vals, beta_vals, kind='linear')
beta = func_beta(E)  # Attenuation -- absorption in the refractive index n=1-delta+i*beta
print("delta: ", delta)
print("beta: ", beta)

# Define the semi-axes lengths of the ellipsoids in meters
a = (1.4 / 2) * 1e-6  # Semi-major axis in x direction
b = (0.5 / 2) * 1e-6  # Semi-major axis in y direction
c = (2.0 / 2) * 1e-6  # Semi-major axis in z direction

# Convert semi-axes lengths from meters to pixels
a_pixels = a / dx_eff
b_pixels = b / dy_eff
c_pixels = c / dz_eff

# Calculate the volume of the ellipsoid
volume_ellipsoid_pixels = (4/3) * np.pi * a * b * c / (dx_eff * dy_eff * dz_eff)

# Define the packing density and calculate the number of ellipsoids
packing_density = 0.01  # Multiply by 100 for percentage
volume_box_pixels = Nx * Ny * Nz
num_ellipsoids = int(packing_density * (volume_box_pixels / volume_ellipsoid_pixels))
print("Number of ellipsoids (dust particles) that will be placed in the box: ", num_ellipsoids)

# Generate unique random x, y, z positions for the ellipsoids within the box
x_positions = np.random.choice(np.linspace(0, Nx, num_ellipsoids), num_ellipsoids, replace=False)
y_positions = np.random.choice(np.linspace(0, Ny, num_ellipsoids), num_ellipsoids, replace=False)
z_positions = np.random.choice(np.linspace(0, Nz, num_ellipsoids), num_ellipsoids, replace=False)
positions = np.vstack((y_positions, x_positions, z_positions)).T

# Preallocate memory for a 3D boolean box that will hold 3D ellipsoids. Any other method requires insane memory.
box = np.zeros((Nx, Ny, Nz), dtype=bool)

# Insert ellipsoids into the box
for pos in tqdm(positions):

    # Random x, y, z positions defined previously
    x0, y0, z0 = pos

    # Define the bounding box for the ellipsoid
    x_min = np.maximum(0, int(x0 - a_pixels))
    x_max = np.minimum(Nx, int(x0 + a_pixels) + 1)
    y_min = np.maximum(0, int(y0 - b_pixels))
    y_max = np.minimum(Ny, int(y0 + b_pixels) + 1)
    z_min = np.maximum(0, int(z0 - c_pixels))
    z_max = np.minimum(Nz, int(z0 + c_pixels) + 1)

    # Create a local grid -- the subtraction shifts the coordinate system so that the ellipsoid's center is at the
    # origin (0, 0, 0) in each created local grid
    X = np.linspace(x_min - x0, x_max - x0, x_max - x_min)
    Y = np.linspace(y_min - y0, y_max - y0, y_max - y_min)
    Z = np.linspace(z_min - z0, z_max - z0, z_max - z_min)
    y, x, z = np.meshgrid(Y, X, Z, indexing='ij')

    # Use the ellipsoid equation to turn certain voxels to true within this local bounding box
    mask = make_ellipsoid(x, y, z, a_pixels, b_pixels, c_pixels)

    # Update the 3D box locally and prevent ellipsoid overlap or rewriting. The 'logical_or' operation ensures that if
    # any voxel in the box is already true, it remains true, and if a voxel in the mask is true, it sets the
    # corresponding voxel in the box to true.
    box[y_min:y_max, x_min:x_max, z_min:z_max] = np.logical_or(box[y_min:y_max, x_min:x_max, z_min:z_max], mask)

# Projection Approximation
box_2d_proj = np.sum(box, axis=-1)  # Sum along the z direction of the box containing the ellipsoids
phase = -k0 * delta * box_2d_proj * dx_eff  # thickness = box_2d_proj * dx_eff
attenuation = k0 * beta * box_2d_proj * dx_eff

plt.figure(figsize=(10, 8))
plt.imshow(phase,
           extent=[-extent_x / 2 / 1e-6, extent_y / 2 / 1e-6, -extent_x / 2 / 1e-6, extent_y / 2 / 1e-6],
           cmap='Greys_r')
plt.colorbar()
plt.xlabel('x [um]')
plt.ylabel('y [um]')
plt.title('2D Phase Shift')
plt.show()

plt.figure(figsize=(10, 8))
plt.imshow(attenuation,
           extent=[-extent_x / 2 / 1e-6, extent_y / 2 / 1e-6, -extent_x / 2 / 1e-6, extent_y / 2 / 1e-6],
           cmap='Greys_r')
plt.colorbar()
plt.xlabel('x [um]')
plt.ylabel('y [um]')
plt.title('2D Attenuation')
plt.show()


E = 8285  # Energy in eV
element = "Cu"  # Single element or a combination of elements
material_density = 8.96  # From CXRO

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


# Parameters
pitch = 12.5e-6  # pitch in meters (12.5 micrometers)
bar_width = 5e-6  # bar width in meters (6 micrometers)
FOV_x = 2500 * dx_eff
FOV_y = 2500 * dy_eff
grid_size = FOV_x  # size of the grid in meters

# Create mesh grid
x = np.arange(-grid_size / 2, grid_size / 2, dx_eff)
y = np.arange(-grid_size / 2, grid_size / 2, dy_eff)
X, Y = np.meshgrid(x, y)

# Define rotation angle in radians
rotation_angle = np.radians(6)  # for example, 7.5 degrees

# Rotate coordinates
X_rot = X * np.cos(rotation_angle) - Y * np.sin(rotation_angle)
Y_rot = X * np.sin(rotation_angle) + Y * np.cos(rotation_angle)

# Calculate the grid lines based on pitch and bar width using rotated coordinates
grid_pattern_x = (np.mod(X_rot + pitch / 2, pitch) < bar_width)
grid_pattern_y = (np.mod(Y_rot + pitch / 2, pitch) < bar_width)
grid_pattern = np.logical_or(grid_pattern_x, grid_pattern_y)
grid_pattern = grid_pattern.astype(np.float32)
grid_pattern = grid_pattern / np.max(grid_pattern)
grid_pattern = grid_pattern * -k0 * delta * 35e-6

# Plotting the grid
plt.figure(figsize=(8, 8))
plt.imshow(grid_pattern, cmap="Greys_r", extent=(-grid_size / 2, grid_size / 2, -grid_size / 2, grid_size / 2))
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Simulated TEM 2000 Mesh Copper Grid (12.5 µm Pitch, 6 µm Bars)")
plt.show()

# COMPARE WITH RUN 408
z_eff = 12e-3  # Adjust
circle_grid_percentage = 1.5
smooth_outer_circle_edges = 20
Gaussian_exponential = 0.65
Gaussian_FWHM = 4000  # Pixels

beam_center = np.array([0, 0])
top_hat = create_circular_mask(size=Ny,
                               percentage=circle_grid_percentage,
                               smooth_pixels=smooth_outer_circle_edges)
beam = make_Gaussian(size=Ny,
                     fwhm=Gaussian_FWHM,
                     center=beam_center,
                     exponent=Gaussian_exponential)
beam = top_hat * beam

holo, _ = simulate_hologram(fresnel_number=dx_eff ** 2 / (z_eff * lam),
                               phase_image=(phase + grid_pattern),
                               absorption_image=attenuation,
                               beam=beam,
                               size_pad=[2500, 2500],
                               size_out=[2500, 2500])

holo = holo * 2000
holo = np.random.poisson(holo).astype(np.float32)
holo = cropToCenter(img=holo, newSize=[2100, 2100])

plt.figure(figsize=(10, 8))
plt.imshow(holo, clim=(0, 3500), cmap="Greys_r")
plt.show()


center_row = holo.shape[0] // 2 + 15
center_col = holo.shape[1] // 2 + 50

# Define the angle in radians (tilt of 6 degrees)
theta = np.radians(6)

# Define the length of the lineout in pixels
line_length = 700
half_length = 240

# Generate positions along the line (from -200 to +200 pixels)
delta_s = np.linspace(-half_length, half_length, line_length)

# Compute x and y coordinates along the tilted line
x_coords = center_col + delta_s * np.cos(theta)
y_coords = center_row - delta_s * np.sin(theta)  # Negative sign due to image coordinate system

# Stack coordinates for interpolation (order: row coordinates, column coordinates)
coordinates = np.vstack((y_coords, x_coords))

# Extract pixel values along the line using interpolation
lineout1 = map_coordinates(holo, coordinates, order=1, mode='reflect')

# Plot the hologram with an overlay of the tilted lineout position
plt.figure(figsize=(10, 8))
plt.imshow(holo, clim=(0, 3500), cmap="Greys_r")
plt.plot(x_coords, y_coords, color='red', linestyle='--', linewidth=1, label="Lineout Position")
plt.xlabel("x (pixels)")
plt.ylabel("y (pixels)")
plt.title("Hologram with Tilted Lineout Position")
plt.legend()
plt.show()

# Plot the lineout (intensity vs. position along the line)
plt.figure(figsize=(10, 4))
plt.plot(delta_s, lineout1, color='black')
plt.xlabel("Position along line (pixels)")
plt.ylabel("Intensity")
plt.title("Lineout at 6 Degrees Across 400 Pixels")
plt.show()


def load_multi_img_data(img_files):
    """Loads multiple images"""
    # print("Reading ", len(img_files), " images")
    img_data = glob.glob(img_files)
    img_data = natsorted(img_data)
    img_data = imread(img_data)
    img_data = np.array(img_data, dtype=np.float32)
    return img_data

# Directory containing the data
run_dir = "run408"
run_number = "408"
dir_main = "/sdf/home/d/dhodge/mecl1036123/scratch/"
run = "run" + run_number + "/"

# Images to analayze
all_tiffs = run_dir + "/Run_" + run_number + "_evt_*_Zyla_xray_east.tiff"

# Images to save
save_img = ""

print("Images Location:", dir_main + all_tiffs)
imgs = load_multi_img_data(dir_main + all_tiffs)
print(imgs.shape)


img = imgs[0]
img = cropToCenter(img=img, newSize=[2100, 2100])

plt.figure(figsize=(12, 8))
plt.imshow(img, cmap="Greys_r", clim=(0, 3500))
plt.show()


center_row = holo.shape[0] // 2 + 125
center_col = holo.shape[1] // 2

# Define the angle in radians (tilt of 6 degrees)
theta = np.radians(6)

# Define the length of the lineout in pixels
line_length = 700
half_length = 240

# Generate positions along the line (from -200 to +200 pixels)
delta_s = np.linspace(-half_length, half_length, line_length)

# Compute x and y coordinates along the tilted line
x_coords = center_col + delta_s * np.cos(theta)
y_coords = center_row - delta_s * np.sin(theta)  # Negative sign due to image coordinate system

# Stack coordinates for interpolation (order: row coordinates, column coordinates)
coordinates = np.vstack((y_coords, x_coords))

# Extract pixel values along the line using interpolation
lineout2 = map_coordinates(img, coordinates, order=1, mode='reflect')

# Plot the hologram with an overlay of the tilted lineout position
plt.figure(figsize=(10, 8))
plt.imshow(img, clim=(0, 3500), cmap="Greys_r")
plt.plot(x_coords, y_coords, color='red', linestyle='--', linewidth=1, label="Lineout Position")
plt.xlabel("x (pixels)")
plt.ylabel("y (pixels)")
plt.title("Hologram with Tilted Lineout Position")
plt.legend()
plt.show()

# Plot the lineout (intensity vs. position along the line)
plt.figure(figsize=(10, 4))
plt.plot(delta_s, lineout2, color='black')
plt.xlabel("Position along line (pixels)")
plt.ylabel("Intensity")
plt.title("Lineout at 6 Degrees Across 400 Pixels")
plt.show()

# Plot the lineout (intensity vs. position along the line)
plt.figure(figsize=(10, 4))
plt.plot(delta_s, lineout1, color='red')
plt.plot(delta_s, lineout2, color='black')
plt.xlabel("Position along line (pixels)")
plt.ylabel("Intensity")
plt.title("Lineout Comparison at 6 Degrees Across 400 Pixels")
plt.show()



