from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import logging
import os
from typing import Literal, Optional

import matplotlib.pyplot as plt
from numpy import inf, array, empty, interp, loadtxt, median, nanmax

from detector import Detector
from optimization import calculate_background_sensitivity, plot_responses, optimize_detector, ELECTRON_RATE

plt.rcParams["font.size"] = 11

IGNORABLE_PULSE_HEIGHT = 0.1  # MeV

_, spectrum_0 = loadtxt("data/gamma0_spectrum_interpol.dat", unpack=True)
spectrum_energy, spectrum_1 = loadtxt("data/gamma1_spectrum_interpol.dat", unpack=True)
spectrum = spectrum_0 + spectrum_1


def compare(materials: list[str], foil_material: str, plot: bool):
	os.makedirs("figures", exist_ok=True)

	signal_sensitivities = array([.50])
	incident_energies = array([10., 12., 14., 16., 18.])

	for material in materials:
		logging.info(f"designing {2*len(signal_sensitivities)*len(incident_energies)} {material} detectors...")
		optimistic_background_levels = empty(
			(signal_sensitivities.size, incident_energies.size),
			dtype=[("spectrometer", float), ("detector", float)])
		conservative_background_levels = empty(
			(signal_sensitivities.size, incident_energies.size),
			dtype=[("spectrometer", float), ("detector", float)])
		count_rates = empty(
			(signal_sensitivities.size, incident_energies.size),
			dtype=[("spectrometer", float), ("detector", float)])
		for mode in ["spectrometer", "detector"]:
			for i, signal_sensitivity in enumerate(signal_sensitivities):
				num_processes = min(len(incident_energies), os.cpu_count())
				for optimistic in [True, False]:
					# determine the detector parameters
					logging.info(f"launching {num_processes} simultaneus {'optimistic' if optimistic else 'conservative'} {signal_sensitivity:.0%} {mode} optimizations...")
					with ProcessPoolExecutor(max_workers=num_processes) as pool:
						results = []
						for energy in incident_energies:
							results.append(pool.submit(
								optimize_and_evaluate_detector,
								material, foil_material, signal_sensitivity, 1/3 if mode == "spectrometer" else 0, optimistic, "any", energy, plot,
							))
						for j, (energy, result) in enumerate(zip(incident_energies, results)):
							try:
								background_level, count_rate = result.result()
							except RuntimeError:
								background_level, count_rate = inf, inf
							if optimistic:
								optimistic_background_levels[mode][i, j] = background_level
								count_rates[mode][i, j] = count_rate
							else:
								conservative_background_levels[mode][i, j] = background_level
					logging.info(f"done with {'optimistic' if optimistic else 'conservative'} {signal_sensitivity:.0%} {mode}s!")
		logging.info(f"all jobs completed!")

		logging.info(f"plotting summary of {2*len(signal_sensitivities)*len(incident_energies)} {material} detectors...")
		for i, signal_sensitivity in enumerate(signal_sensitivities):
			plot_detector_concept(
				material, signal_sensitivity, incident_energies,
				optimistic_background_levels[i, :],
				conservative_background_levels[i, :],
				count_rates[i, :])

		logging.info(f"done!")
	plt.show()


def optimize_and_evaluate_detector(material: str, foil_material: str, signal_sensitivity: float, spectrometric_quality: float, optimistic: bool, mode: Literal["any", "strip", "block"], energy: float, plot: bool) -> tuple[float, float]:
	# decide whether to plot and where to save the plot
	if plot:
		plot_filename = f"optimal_{'optimistic' if optimistic else 'conservative'}_{signal_sensitivity*100:.0f}_{material}_{mode}_{'spectrometer' if spectrometric_quality > 0 else 'detector'}_response_to_{energy:.1f}MeV.pdf"
	else:
		plot_filename = None
	# if there's no PSD, don't bother having separate designs for the optimistic and conservative cases because they should be basically the same
	if material.startswith("EJ"):
		optimistic_design = optimistic
	else:
		optimistic_design = False
	width, length, depth, lower_threshold, upper_threshold, _, _ = optimize_detector(
		material, foil_material, signal_sensitivity, spectrometric_quality, optimistic_design, mode, energy,
	)
	return evaluate_detector(
		material, width, length, depth, lower_threshold, upper_threshold, foil_material, energy,
		optimistic=optimistic, plot_filename=plot_filename,
	)


def plot_detector_concept(
		material, signal_sensitivity, incident_energies,
		optimistic_background_levels, conservative_background_levels, count_rates):
	fig, axs = plt.subplots(nrows=2, ncols=1, sharex="all", gridspec_kw=dict(hspace=0), figsize=(5.0, 5.0))

	for mode, color, label in [("spectrometer", "#dfa11a", "Spectroscopic detector"), ("detector", "#3382d7", "Counting detector")]:
		axs[0].plot(incident_energies, count_rates[mode] - ELECTRON_RATE, color, label=label)
	axs[0].plot(
		spectrum_energy - 0.255, ELECTRON_RATE*spectrum/spectrum.max(),
		color="k", linewidth=1.5, linestyle="dashed", label="Signal")
	axs[0].grid()
	axs[0].legend()
	axs[0].set_yscale("log")
	axs[0].set_ylim(ELECTRON_RATE/3, median(count_rates["spectrometer"])*3)
	axs[0].set_ylabel("Total counts (s⁻¹)")
	axs[0].xaxis.set_ticks_position("none")

	for mode, color in [("spectrometer", "#dfa11a"), ("detector", "#3382d7")]:
		axs[1].fill_between(
			incident_energies,
			ELECTRON_RATE*optimistic_background_levels[mode],
			ELECTRON_RATE*conservative_background_levels[mode],
			facecolor=color, edgecolor="none", alpha=1/4)
	for mode, color, label in [("spectrometer", "#dfa11a", "Spectroscopic detector"), ("detector", "#3382d7", "Counting detector")]:
		axs[1].plot(
			incident_energies,
			ELECTRON_RATE*conservative_background_levels[mode],
			color, linewidth=1, label=label)
		axs[1].plot(
			incident_energies,
			ELECTRON_RATE*optimistic_background_levels[mode],
			color, linewidth=1)
	axs[1].plot(
		spectrum_energy - 0.255,
		ELECTRON_RATE*signal_sensitivity*spectrum/spectrum.max(),
		color="k", linewidth=1.5, linestyle="dashed", label="Signal")
	axs[1].grid()
	axs[1].legend()
	axs[1].set_yscale("log")
	axs[1].set_ylim(ELECTRON_RATE*signal_sensitivity/1000, ELECTRON_RATE*nanmax(conservative_background_levels["spectrometer"])*3)
	axs[1].set_ylabel("Thresholded counts (s⁻¹)")
	axs[1].set_xlim(10, 18)
	axs[1].set_xlabel("Electron energy (MeV)")

	fig.tight_layout()
	fig.savefig(f"figures/comparison-{material}-{signal_sensitivity*100:.0f}.pdf")

	fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5.0, 3.0))

	signal_levels = interp(incident_energies, spectrum_energy - .255, signal_sensitivity*spectrum/spectrum.max())
	for mode, color in [("spectrometer", "#dfa11a"), ("detector", "#3382d7")]:
		ax.fill_between(
			incident_energies,
			signal_levels/optimistic_background_levels[mode],
			signal_levels/conservative_background_levels[mode],
			facecolor=color, edgecolor="none", alpha=1/4)
	for mode, color, label in [("spectrometer", "#dfa11a", "Large detector"), ("detector", "#3382d7", "Strip detector")]:
		ax.plot(
			incident_energies,
			signal_levels/conservative_background_levels[mode],
			color, linewidth=1, label=label)
		ax.plot(
			incident_energies,
			signal_levels/optimistic_background_levels[mode],
			color, linewidth=1)
	ax.grid()
	ax.legend()
	ax.set_yscale("log")
	ax.set_ylim(1e-2, 1e+2)
	ax.set_ylabel("Signal/background")
	ax.set_xlim(10, 18)
	ax.set_xlabel("Electron energy (MeV)")

	fig.tight_layout()
	fig.savefig(f"figures/comparison-{material}-{signal_sensitivity*100:.0f}-sbr.pdf")


def evaluate_detector(material: str, width: float, length: float, depth: float, lower_threshold: float, upper_threshold: float, foil_material: str, incident_energy: float, optimistic: bool, plot_filename: Optional[str] = None) -> tuple[float, float]:
	""" calculate the range of possible background levels (per signal particle) and the total count rate of this detector """
	num_background_particles = round(10_000_000/(width*depth*length)**(1/3))
	background = calculate_background_sensitivity(
		material, width, length, depth, lower_threshold, upper_threshold, foil_material, incident_energy,
		include_photons=True, include_neutrons=not optimistic, include_crosstalk=not optimistic,
		num_background_particles=num_background_particles,
		use_percentiles=False)
	count_rate = ELECTRON_RATE*(1 + calculate_background_sensitivity(
		material, width, length, depth, IGNORABLE_PULSE_HEIGHT, inf, foil_material, incident_energy,
		include_photons=True, include_neutrons=True, include_crosstalk=True,
		num_background_particles=num_background_particles,
		use_percentiles=False))

	if plot_filename is not None:
		logging.debug("plotting the histogram for a detector...")
		plot_responses(
			Detector(
				material, width, length, depth,
				lower_threshold=lower_threshold, upper_threshold=upper_threshold,
			),
			num_background_particles=num_background_particles,
			incident_energy=incident_energy,
			filename=plot_filename,
		)
		logging.info(f"{width:.1f} cm × {depth:.1f} cm detector: B/S = {background:.2g}; total signal rate = {count_rate:.2g} cps")

	return background, count_rate


if __name__ == "__main__" or __name__ == "__mp_main__":
	os.makedirs("results", exist_ok=True)
	logging.basicConfig(
		level=logging.DEBUG, filename="results/compare.log", encoding="utf-8",
		datefmt="%m-%d %H:%M:%S", format="%(asctime)s %(process)-05d %(levelname)-5.5s %(message)s")
	logging.getLogger().addHandler(logging.StreamHandler())
	logging.getLogger("filelock").setLevel(logging.WARNING)
	logging.getLogger("matplotlib").setLevel(logging.WARNING)
	logging.getLogger("PIL").setLevel(logging.WARNING)

if __name__ == "__main__":
	parser = ArgumentParser(
		description="Optimize a set of detector designs for all electron energies at some materials"
	)
	parser.add_argument(
		"--foil-material", type=str, default="aluminum",
		choices=["aluminum", "tin", "tungsten", "gold", "uranium"])
	parser.add_argument("--make-plots", action="store_true")
	args = parser.parse_args()
	compare(["EJ-276D", "quartz", "PMMA", "LaBr3", "BGO"], args.foil_material, args.make_plots)
