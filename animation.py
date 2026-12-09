import os
import shutil
from typing import Sequence

from imageio.v3 import imread, imwrite
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numpy import array, empty, zeros, stack, loadtxt, expand_dims, linspace, cumulative_sum, interp, gradient, sqrt
import pygifsicle

from simulation import Solid, simulate, Beam


COLORMAP = ListedColormap(loadtxt("data/cmap_black_blue.csv", delimiter=","))


def animate_hodoscope(name: str, widths: Sequence[float], depths: Sequence[Sequence[float]], foil_thickness=0.02, num_particles=5):
	print(f"animating a {sum(widths)} cm hodoscope of {sum(len(column) for column in depths)} channels")
	# first, set up the simulation geometry
	solids = []
	boxen = []
	total_depth = 0.
	x = 0
	for i, width in enumerate(widths):
		total_depth = sum(depths[i]) + foil_thickness*(len(depths[i]) + 1)
		# add the left foil
		solids.append(Solid(
			kind="box", material="aluminum",
			x=foil_thickness, x_position=x + foil_thickness/2,
			y=10, y_position=0,
			z=total_depth, z_position=total_depth/2))
		x += foil_thickness

		z = 0
		for j, depth in enumerate(depths[i]):
			# add the top foil
			solids.append(Solid(
				kind="box", material="aluminum",
				x=width, x_position=x + width/2,
				y=10, y_position=0,
				z=foil_thickness, z_position=z + foil_thickness/2))
			z += foil_thickness

			# add the scintillator
			solids.append(Solid(
				kind="box", material="detector",
				x=width, x_position=x + width/2,
				y=10, y_position=0,
				z=depth, z_position=z + depth/2))
			boxen.append((x, z, x + width, z + depth))
			z += depth

		# add the bottom foil
		solids.append(Solid(
			kind="box", material="aluminum",
			x=width, x_position=x + width/2,
			y=10, y_position=0,
			z=foil_thickness, z_position=z + foil_thickness/2))

		x += width

	# add the right foil
	solids.append(Solid(
		kind="box", material="aluminum",
		x=foil_thickness, x_position=x + foil_thickness/2,
		y=10, y_position=0,
		z=total_depth, z_position=total_depth/2))

	# sort the detectors first so that they're numbered reasonably
	solids = sorted(solids, key=lambda solid: 0 if solid.material == "detector" else 1)

	# simulate electrons at different positions
	dispersion_curve = stack([
		linspace(10, 18, len(widths) + 1),
		foil_thickness/2 + cumulative_sum(array(widths) + foil_thickness, include_initial=True),
		], axis=1)
	photon_energies = linspace(10, 18, 9)[1:-1]
	entries = []
	for photon_energy in photon_energies:
		x = interp(photon_energy, dispersion_curve[:, 0], dispersion_curve[:, 1])
		dispersion = interp(photon_energy, dispersion_curve[:, 0], gradient(dispersion_curve[:, 1], dispersion_curve[:, 0]))
		beam = Beam(particle="electron", energy=photon_energy - 0.255, shape="circular", x=x, diameter=0.3*dispersion)
		result = simulate("EJ-276D", solids, beam, num_particles=num_particles, full_output=True)
		entries.append(result.AsNumpy(["EventID", "TrackID", "x_incident", "channel", "E_deposited"]))

	# collect the results into a list of vectors representing each particle's response
	incident_xs = empty(num_particles*len(photon_energies))
	responses = zeros((num_particles*len(photon_energies), len(boxen)))
	for i in range(num_particles):
		for j, photon_energy in enumerate(photon_energies):
			incident_xs[i*len(photon_energies) + j] = entries[j]["x_incident"][(entries[j]["EventID"] == i) & (entries[j]["TrackID"] == 1)][0]
			for k in range(len(entries[j]["EventID"])):
				if entries[j]["EventID"][k] == i:
					responses[i*len(photon_energies) + j, int(entries[j]["channel"][k])] += entries[j]["E_deposited"][k]

	# normalize the response by scintillator volume
	for k, (left, top, right, bottom) in enumerate(boxen):
		responses[:, k] /= (right - left)*(bottom - top)

	# draw the scintillators at each timestep
	print(f"generating imagery...")
	frames_per_particle = 8
	os.makedirs("figures/frames", exist_ok=True)
	fig, ax = plt.subplots(1, 1, facecolor="black", figsize=(
			0.5*(max(right for left, bottom, right, top in boxen) + 2),
			0.5*(max(bottom for left, top, right, bottom in boxen) + 2)))
	patches = []
	for left, top, right, bottom in boxen:
		patches.append(Rectangle(
			(left, top), right - left, bottom - top,
			edgecolor="white", linewidth=1.0))
		ax.add_patch(patches[-1])
	arrow = plt.annotate("", (-1, -1), (-1, -1), arrowprops=dict(width=2.0, color="#FFBF00"))
	ax.set_xlim(-1, max(right for left, bottom, right, top in boxen) + 1)
	ax.set_ylim(max(bottom for left, top, right, bottom in boxen) + 1, -1)
	ax.axis("off")
	ax.set_xmargin(0)
	ax.set_ymargin(0)
	fig.tight_layout()
	for i in range(len(responses)):
		for j in range(frames_per_particle):
			frame_index = i*frames_per_particle + j
			arrow.xy = (incident_xs[i], 0)
			arrow.xyann = (incident_xs[i], -1)
			arrow.arrow_patch.set_alpha(1 - j/frames_per_particle)
			for k, patch in enumerate(patches):
				value = 0
				for iota in range(i - 3, i + 1):
					decay_time = i - iota + j/frames_per_particle  # in units of particle incidence cadence
					decay_function = (1 - decay_time/4)**2
					value += responses[iota%len(responses), k]*decay_function
				patch.set_facecolor(COLORMAP(sqrt(value/(1.5*responses.max()))))
			fig.savefig(f"figures/frames/frame_{frame_index:03d}.png", dpi=144)

	# compile the frames into a GIF
	print("moving frames back into memory...")
	num_frames = len(responses)*frames_per_particle
	frames = stack([imread(f"figures/frames/frame_{i:03d}.png") for i in range(num_frames)])
	shutil.rmtree("figures/frames", ignore_errors=True)
	print("saving GIF...")
	imwrite(f"figures/animation_{name}.gif", frames, loop=0, fps=frames_per_particle*2)  # 2 particles per second
	print("optimizing GIF...")
	try:
		pygifsicle.optimize(f"figures/animation_{name}.gif")
	except PermissionError:
		raise FileNotFoundError("I think you might need to apt install gifsicle")
	print("done!")


def infill(values: Sequence[float]) -> Sequence[float]:
	values = array(values)
	output = empty(2*len(values) - 1)
	output[0::2] = values
	output[1::2] = (values[0:-1] + values[1:])/2
	return output


if __name__ == "__main__":
	animate_hodoscope(
		name="multiple blocks",
		widths=infill([2.7, 4.0, 4.6, 5.4, 7.1]),
		depths=expand_dims(infill([5.7, 6.0, 7.0, 8.0, 9.3]), axis=1),
	)
	animate_hodoscope(
		name="one big block",
		widths=[8.0],
		depths=[[10.0]],
	)
	animate_hodoscope(
		name="strip",
		widths=[0.2]*40,
		depths=[[0.1]]*40,
	)
	animate_hodoscope(
		name="narrow",
		widths=[1.0]*24,
		depths=[[5.7 + (i/23)**1.5*(9.3 - 5.7)] for i in range(24)],  # this interpolation is not exact; it's just for illustration
	)
	animate_hodoscope(
		name="grid",
		widths=[1.0]*24,
		depths=[[1.0]*round(5.7 + (i/23)**1.5*(9.3 - 5.7)) for i in range(24)],
	)
