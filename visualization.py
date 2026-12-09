""" some cool plots of energy deposition by electron beams in solids """

import os

from matplotlib import pyplot as plt
from numpy import linspace, sqrt, diff, histogram, arange, reshape, pi, cumulative_sum, interp, quantile

from detector import Detector
from simulation import Beam, simulate, Solid


def plot_moliere_radius(material: str, beam: Beam, num_particles=10000) -> float:
	"""
	calculate the moliere radius of this material and plot it
	"""
	radius_bins = linspace(0, 10, 101)
	cylinders = []
	for i in range(1, radius_bins.size):
		cylinders.append(Solid("tube", z=20, deltaphi=2*pi, rmin=radius_bins[i - 1], rmax=radius_bins[i]))
	entries = simulate(material, cylinders, beam, num_particles)
	deposition = histogram(
		entries.AsNumpy(["channel"])["channel"],
		weights=entries.AsNumpy(["E_deposited"])["E_deposited"],
		bins=arange(-1/2, len(cylinders)))[0]
	total_deposition = sum(deposition)
	cumulative_deposition = cumulative_sum(deposition, include_initial=True)
	moliere_radius = interp(0.9*total_deposition, cumulative_deposition, radius_bins)
	# area = diff(pi*radius_bins**2)
	# deposition_density = deposition/area

	os.makedirs("figures", exist_ok=True)
	plt.figure()
	plt.stairs(edges=radius_bins, values=deposition)
	plt.axvline(moliere_radius, linestyle="dashed", color="k")
	plt.xlim(0, 2.0*moliere_radius)
	plt.ylim(0, None)
	plt.xlabel("Radius (cm)")
	plt.ylabel("Deposition distribution")
	plt.title(material)
	plt.tight_layout()
	plt.savefig(f"figures/moliere_radius_{material}.pdf")

	return moliere_radius


def plot_heatmap(detector: Detector, beam: Beam, num_particles=10000) -> None:
	"""
	visualize the spacial distribution of energy deposition in this material
	:param detector: the detector to depict
	:param beam: the species and energy of the particles that are depositing energy
	:param num_particles: the number of particles to simulate
	"""
	x_edges = linspace(-detector.width/2, detector.width/2, round((20*sqrt(detector.width/detector.depth) + 1)/2)*2)  # make sure there's an odd number of x bins
	z_edges = linspace(-detector.depth/2, detector.depth/2, round(20*sqrt(detector.depth/detector.width) + 1))
	x_positions = (x_edges[0:-1] + x_edges[1:])/2
	z_positions = (z_edges[0:-1] + z_edges[1:])/2
	x_sizes = diff(x_edges)
	z_sizes = diff(z_edges)

	grid = []
	for i in range(x_positions.size):
		for j in range(z_positions.size):
			grid.append(Solid(
				"box",
				x_position=x_positions[i],
				z_position=z_positions[j],
				x=x_sizes[i],
				y=10,
				z=z_sizes[j],
			))

	entries = simulate(detector.material_name, grid, beam, num_particles=num_particles)
	deposition = reshape(
		histogram(
			entries.AsNumpy(["channel"])["channel"],
			weights=entries.AsNumpy(["E_deposited"])["E_deposited"],
			bins=arange(len(grid) + 1),
		)[0],
		shape=(x_positions.size, z_positions.size))/num_particles/(x_sizes[0]*z_sizes[0])

	os.makedirs("figures", exist_ok=True)
	plt.figure()
	plt.imshow(
		deposition.T, extent=(-detector.width/2, detector.width/2, detector.depth, 0),
		cmap="inferno", vmin=0, vmax=quantile(deposition, .98))
	plt.colorbar().set_label("Deposited energy (MeV/cm²/e)")
	plt.tight_layout()
	plt.savefig("figures/deposition_heatmap.pdf")


if __name__ == "__main__":
	for material in ["EJ-276D", "EJ-100", "LaBr3", "LaCl3", "BGO", "NaI", "LYSO", "quartz", "PMMA", "silicon"]:
		print(f"{material}: {plot_moliere_radius(material, Beam('electron', 16.5)):.1f} cm")
	plot_heatmap(Detector("EJ-100", 5, 10, 8), Beam("electron", 16.5))
	plt.show()
