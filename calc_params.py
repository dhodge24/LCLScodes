import numpy as np
import matplotlib.pyplot as plt
from mechanize import Browser
from scipy.interpolate import interp1d

E = 8200  # Energy in eV
element = "Be"  # Single element or a combination of elements
material_density = 1.848  # From CXRO
plot = True

# Find delta and beta parameters for Be -- Form here: https://henke.lbl.gov/optical_constants/getdb2.html
br1 = Browser()  # Open browser
br1.open("https://henke.lbl.gov/optical_constants/getdb2.html")  # Open to specified URL
br1.form = list(br1.forms())[0]  # If the form has no name
br1.form['Formula'] = element  # Choose element or combination of elements
br1.form['Density'] = str(material_density)  # Be density is 1.848 g/cc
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

if plot:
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


# CRL configurations
num_lenses = [25, 35, 50]
R = 50e-6  # Radius of curvature of the lens [m]

# From Pia's experiment
old_f = 201.366  # Old focal length in Pia's experiment [mm]
z12 = 4432.07  # Lens-to-detector distance, equivalently called I for the lens equation [mm]

# Object-to-lens distance
z01 = 107  # Object-to-lens distance, equivalently called O for the lens equation [mm]

# Camera pixels in x and y
Nx = 512
Ny = 1024

# Detector / beam parameters
lens_fac = 1  # Additional magnification factor, unitless
px_size = 25.0  # Detector pixel size [microns]
aperture_CRL = 300  # CRL aperture / beam extent [microns]


print("\nSummary")
print("------------------------------------------------------------------------------------------------------------------------------------------")
print(
    f"{'Lenses':>8} | "
    f"{'f [mm]':>10} | "
    f"{'Status':>8} | "
    f"{'M_geom':>10} | "
    f"{'M_tot':>10} | "
    f"{'pxeff [um]':>12} | "
    f"{'Object/Sample Extent [px]':>25} | "
    f"{'FOV x [um]':>12} | "
    f"{'FOV y [um]':>12}"
)
print("------------------------------------------------------------------------------------------------------------------------------------------")

for N in num_lenses:

    # Focal length
    f = R / (2 * delta * N) * 1000  # [mm]

    # Real-image condition
    if z01 > f:
        status = "PASS"
    else:
        status = "FAIL"

    # Updated geometry
    z12_new = z12 - old_f + f
    z02_new = z01 + z12_new

    # Magnification
    m_geom = z12_new / z01
    m_tot = m_geom * lens_fac

    # Effective object-plane pixel size
    pxeff = px_size / m_tot  # [microns / pixel]

    # Beam/object extent in pixels
    beam_size_px = int(aperture_CRL / pxeff)

    # Field of view
    FOV_x = Nx * pxeff  # [microns]
    FOV_y = Ny * pxeff  # [microns]

    print(
        f"{N:8d} | "
        f"{f:10.3f} | "
        f"{status:>8} | "
        f"{m_geom:10.3f} | "
        f"{m_tot:10.3f} | "
        f"{pxeff:12.3f} | "
        f"{beam_size_px:25d} | "
        f"{FOV_x:12.3f} | "
        f"{FOV_y:12.3f}"
    )

print("------------------------------------------------------------------------------------------------------------------------------------------")
print("PASS means z01 > f, so a real image can be formed.")
print("FAIL means z01 <= f, so a finite real image is not formed. A virtual image is obtained for z01 < f.")

