import os.path
from math import nan

import h5py
import matplotlib.pyplot as plt
from numpy import linspace, empty, count_nonzero

from detector import calculate_response, Detector
from optimization import calculate_background_sensitivity, FOCAL_PLANE_HEIGHT, tight_spectrum
from simulation import Beam


def scan():
	if not os.path.isfile("results/scan.h5"):
		num_electrons = 10_000

		widths = linspace(0.0, 4.0, 9)
		length = 30
		depths = linspace(0.0, 10.0, 6)
		full_deposition = empty((len(widths), len(depths)))
		spectroscopic_quality = empty((len(widths), len(depths)))
		signal_to_background = empty((len(widths), len(depths)))

		for i, width in enumerate(widths):
			for j, depth in enumerate(depths):

				if width == 0 or depth == 0:
					full_deposition[i, j] = 0.
					spectroscopic_quality[i, j] = 0.
					signal_to_background[i, j] = nan

				else:
					result = calculate_response(
						Detector("EJ-276D", width, length, depth),
						Beam("electron", tight_spectrum(16.5), shape="rectangular", width=width, height=FOCAL_PLANE_HEIGHT),
						num_particles=num_electrons,
					)[0]
					full_deposition[i, j] = count_nonzero(result >= 16.49)/num_electrons
					spectroscopic_quality[i, j] = count_nonzero(result >= 16.0)/num_electrons

					signal_to_background[i, j] = .50/calculate_background_sensitivity(
						"EJ-276D", width, length, depth, foil_material="Al",
						lower_percentile=50, upper_percentile=100, incident_energy=16.5,
						include_neutrons=True, include_photons=True, include_crosstalk=False,
						num_electrons=num_electrons, num_background_particles=100_000)

		with h5py.File("results/scan.h5", "w") as file:
			file["widths"] = widths
			file["widths"].attrs["unit"] = "cm"
			file["widths"].make_scale("width")
			file.attrs["length"] = f"{length} cm"
			file["depths"] = depths
			file["depths"].attrs["unit"] = "cm"
			file["depths"].make_scale("depth")
			file["full_deposition"] = full_deposition
			file["full_deposition"].dims[0].attach_scale(file["widths"])
			file["full_deposition"].dims[1].attach_scale(file["depths"])
			file["spectroscopic_quality"] = spectroscopic_quality
			file["spectroscopic_quality"].dims[0].attach_scale(file["widths"])
			file["spectroscopic_quality"].dims[1].attach_scale(file["depths"])
			file["background"] = signal_to_background
			file["background"].dims[0].attach_scale(file["widths"])
			file["background"].dims[1].attach_scale(file["depths"])

	else:
		with h5py.File("results/scan.h5", "r") as file:
			widths = file["widths"][:]
			depths = file["depths"][:]
			full_deposition = file["full_deposition"][:, :]
			spectroscopic_quality = file["spectroscopic_quality"][:, :]
			signal_to_background = file["background"][:, :]

	plt.figure()
	plt.contourf(
		widths, depths, full_deposition.T*100,
		levels=linspace(0, 50, 11))
	plt.xlim(0, None)
	plt.ylim(0, None)
	plt.xlabel("Width (cm)")
	plt.ylabel("Depth (cm)")
	plt.colorbar().set_label("Fraction depositing full energy (%)")
	plt.savefig("figures/full_deposition.pdf")

	plt.figure()
	plt.contourf(
		widths, depths, spectroscopic_quality.T*100,
		levels=linspace(0, 50, 11))
	plt.xlim(0, None)
	plt.ylim(0, None)
	plt.xlabel("Width (cm)")
	plt.ylabel("Depth (cm)")
	plt.colorbar().set_label("Fraction depositing > 16.0 MeV (%)")
	plt.savefig("figures/spectroscopic_quality.pdf")

	plt.figure()
	plt.contourf(
		widths, depths, signal_to_background.T,
		levels=linspace(0, 2, 11), extend="max")
	plt.xlim(0, None)
	plt.ylim(0, None)
	plt.xlabel("Width (cm)")
	plt.ylabel("Depth (cm)")
	plt.colorbar().set_label("Signal/background ratio")
	plt.savefig("figures/scan_sbr.pdf")

	plt.show()


if __name__ == "__main__":
	scan()