import numpy as np
import matplotlib.pyplot as plt
from tifffile import imread, imwrite
from mechanize import Browser
from scipy.interpolate import interp1d

E = 8285  # Energy in eV
element = "Be"  # Single element or a combination of elements
material_density = 1.848  # From CXRO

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

N = 25  # Number of lenses
R = 50e-6  # Radius of curvature of the lens
f = R / (2 * delta * N) * 1000
print(f"Focal length of the CRL: {f} mm")
