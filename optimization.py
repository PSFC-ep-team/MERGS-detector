import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import logging
from time import time
from typing import Callable, Literal, Optional, Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from numpy import array, linspace, savetxt, loadtxt, sqrt, concatenate, diff, interp, \
	quantile, nanmax, percentile, inf, nan, histogram, log, isnan
from scipy import optimize
from scipy.special import erf

from data import MATERIAL_DATA, ELEMENT_MASSES
from detector import calculate_sensitivity, Detector, calculate_response
from simulation import Beam, Spectrum


plt.rcParams["font.size"] = 11

FOCAL_PLANE_HEIGHT = 10  # cm
ELECTRON_RATE = 2.87e+10*2.4e-5*1.0e-4/10  # particle/channel/s

data = loadtxt("data/background-spectrum.csv", skiprows=1, delimiter=",", quotechar='"')
BACKGROUND_BIN_WIDTHS = data[:, 1] - data[:, 0]
BACKGROUND_NEUTRON_SPECTRUM = Spectrum(
	"scattered neuts", (data[:, 0] + data[:, 1])/2, data[:, 2])
BACKGROUND_PHOTON_SPECTRUM = Spectrum(
	"scattered phots", (data[:, 0] + data[:, 1])/2, data[:, 4])
NEUTRON_FLUX_RATE = 3e4  # n/cm²/s
PHOTON_FLUX_RATE = 5e3 # γ/cm²/s


def plot_pareto_fronts(materials: list[str], styles: dict[str, dict[str, Any]], foil_material: str, spectrometric: bool):
	os.makedirs("figures", exist_ok=True)

	fronts = {}
	for material in materials:
		if spectrometric and material == "silicon":
			logging.warning("Silicon strips cannot be a spectrometer")
			continue
		fronts[material] = {}
		for optimistic in [False, True]:
			fronts[material][optimistic] = array(find_pareto_front(
				material, foil_material, optimistic, spectrometric))

	# plot the pareto fronts of performance
	logging.info("Generating final plots...")
	plt.figure(figsize=(4.0, 4.0))
	for material in fronts.keys():
		plt.plot(
			concatenate([[0], fronts[material][False][:, 5]]),
			concatenate([[0], fronts[material][False][:, 6]]),
			label=material, **styles[material])
		plt.plot(
			concatenate([[0], fronts[material][True][:, 5]]),
			concatenate([[0], fronts[material][True][:, 6]]),
			**styles[material])
		plt.fill_betweenx(
			concatenate([[0], fronts[material][False][:, 5]]),
			concatenate([[0], fronts[material][False][:, 6]]),
			concatenate([[0], fronts[material][True][:, 6]]),
			alpha=1/4, edgecolor="none", **styles[material])
		plt.grid()
		plt.xlim(0, 10)
		plt.ylim(0, 1)
		plt.xlabel("Background sensitivity (counts per signal electron)")
		plt.ylabel("Signal sensitivity")
		plt.legend()
		plt.tight_layout()
		plt.savefig(f"figures/pareto_{'optimistic' if optimistic else 'conservative'}_{'spectrometer' if spectrometric else 'detector'}.pdf")

		# plot the actual design variables
		fig, axs = plt.subplots(3, 1, sharex=True, gridspec_kw=dict(hspace=0))
		for material in fronts.keys():
			axs[0].plot(fronts[material][optimistic][:, 6], fronts[material][optimistic][:, 0], label=material, **styles[material])
			axs[1].plot(fronts[material][optimistic][:, 6], fronts[material][optimistic][:, 2], **styles[material])
			axs[2].plot(fronts[material][optimistic][:, 6], fronts[material][optimistic][:, 3], **styles[material])
			axs[2].plot(fronts[material][optimistic][:, 6], fronts[material][optimistic][:, 4], **styles[material])
		axs[0].legend()
		axs[0].grid()
		axs[0].set_ylabel("Width (cm)")
		axs[0].set_ylim(0, None)
		axs[1].grid()
		axs[1].set_ylabel("Depth (cm)")
		axs[1].set_ylim(0, None)
		axs[2].grid()
		axs[2].set_ylabel("Thresholds (MeV)")
		axs[2].set_ylim(0, 16.5)
		axs[2].set_xlabel("Signal sensitivity")
		axs[2].set_xlim(0, 1)
		fig.tight_layout()
		plt.savefig(f"figures/pareto_parameters_{'optimistic' if optimistic else 'conservative'}_{'spectrometer' if spectrometric else 'detector'}.pdf")

	# plot the response histograms
	for material in fronts.keys():
		i = len(fronts[material][False])//2
		width, length, depth, lower_threshold, upper_threshold, _, _ = fronts[material][False][i, :]
		if not isnan(width):
			plot_responses(Detector(material, width, length, depth, lower_threshold=lower_threshold, upper_threshold=upper_threshold, foil_material=foil_material), incident_energy=16.5)

	# plot the background data
	plt.figure(figsize=(4.0, 2.5))
	plt.grid()
	vmax = 0
	for spectrum, color, label in [(BACKGROUND_PHOTON_SPECTRUM, "tab:green", "Photons"), (BACKGROUND_NEUTRON_SPECTRUM, "tab:gray", "Neutrons")]:
		x = spectrum.energies
		y = spectrum.probabilities/100/BACKGROUND_BIN_WIDTHS
		plt.plot(x, y, color, zorder=2, label=label)
		vmax = max(vmax, y[x > 1].max())
	plt.legend()
	plt.ylim(0, vmax*1.1)
	plt.ylabel("Spectrum (MeV⁻¹·cm⁻²·s⁻¹)")
	plt.xlim(0, 16.5)
	plt.xlabel("Energy (MeV)")
	plt.tight_layout()
	plt.savefig(f"figures/background.pdf")

	logging.info("done!")

def plot_responses(detector: Detector, incident_energy: float, num_background_particles=5_000_000, filename: Optional[str] = None):
	""" plot the response of a given detector design to all three kinds of radiation """
	num_electrons, num_neutrons, num_photons = 1_000_000, num_background_particles, num_background_particles

	electron_beam = Beam("electron", tight_spectrum(incident_energy), width=detector.width, height=FOCAL_PLANE_HEIGHT, shape="rectangular")
	electron_response, crosstalk_response = calculate_response(detector, electron_beam, num_particles=num_electrons)
	electron_weight = ELECTRON_RATE/num_electrons

	neutron_beam = Beam("neutron", BACKGROUND_NEUTRON_SPECTRUM, width=3*detector.width, height=detector.length, shape="rectangular")
	neutron_response, _ = calculate_response(detector, neutron_beam, num_particles=num_neutrons)
	neutron_weight = NEUTRON_FLUX_RATE*3*detector.width*detector.length/num_neutrons

	photon_beam = Beam("photon", BACKGROUND_PHOTON_SPECTRUM, width=3*detector.width, height=detector.length, shape="rectangular")
	photon_response, _ = calculate_response(detector, photon_beam, num_particles=num_photons)
	photon_weight = PHOTON_FLUX_RATE*3*detector.width*detector.length/num_photons

	material_data = MATERIAL_DATA[detector.material_name]
	molar_background_rate = material_data["background"]  # Bq/molecule
	molar_mass = sum(ELEMENT_MASSES[symbol]*abundance for symbol, abundance in material_data["elements"].items())  # Da/molecule
	mass = detector.width*detector.length*detector.depth*material_data["density"]  # g
	intrinsic_weight = mass/(molar_mass*1.661e-24)*molar_background_rate  # Bq
	intrinsic_response = array([0.1])

	energy_bins = linspace(0.01, min(18.01, 1.5*detector.upper_threshold), 86)
	plt.figure(figsize=(4.0, 2.5))
	# plot the histograms
	counts = {}
	particles = [
		(intrinsic_response, intrinsic_weight, "tab:red", "Intrinsic"),
		(electron_response, electron_weight, "tab:blue", "Signal"),
		(crosstalk_response, electron_weight, "tab:cyan", "Cross-talk"),
		(photon_response, photon_weight, "tab:green", "Photons"),
		(neutron_response, neutron_weight, "tab:gray", "Neutrons"),
	]
	for response, weight, color, label in particles[::-1]:
		counts[label] = weight*histogram(response, energy_bins)[0]/diff(energy_bins)
		plt.stairs(counts[label], energy_bins, fill=True, color=color, alpha=1/4, label=label)
	for response, weight, color, label in particles[::-1]:
		plt.stairs(counts[label], energy_bins, fill=False, color=color, alpha=1)
	# plot the thresholds
	plt.axvline(detector.lower_threshold, linestyle="--", color="k")
	plt.axvline(detector.upper_threshold, linestyle="--", color="k")
	# plot the energy uncertainty at each threshold
	efficiency = MATERIAL_DATA[detector.material_name]["efficiency"]
	vmax = max(count[energy_bins[1:] >= detector.lower_threshold*2/3].max() for count in counts.values())
	plt.errorbar(
		detector.lower_threshold, min(vmax*2/3, counts["Signal"].max()),
		xerr=sqrt(detector.lower_threshold/efficiency), color="k", capsize=5)
	plt.errorbar(
		detector.upper_threshold, min(vmax*2/3, counts["Signal"].max()),
		xerr=sqrt(detector.upper_threshold/efficiency), color="k", capsize=5)
	# adjust the axes
	plt.xlim(0, min(1.5*detector.upper_threshold, 18))
	if counts["Signal"].max() < vmax/10:
		plt.yscale("symlog", linthresh=counts["Signal"].max(), linscale=1/log(10))
		# plt.gca().yaxis.set_major_locator(MultipleLocator(5))  # TODO write my own symlog locator
		plt.gca().yaxis.set_major_formatter("{x:.0f}")
	plt.ylim(0, vmax*1.05)
	plt.xlabel("Deposited energy (MeV)")
	plt.ylabel("Counts (MeV⁻¹·s⁻¹)")
	plt.tight_layout()
	if filename is None:
		filename = f"{detector.material_name}_{detector.width:.1f}cmx{detector.length:.1f}cmx{detector.depth:.1f}cm_{detector.foil_material}_response"
	plt.savefig(f"figures/{filename}.pdf")
	logging.info(f"Saved response plot to figures/{filename}.pdf")


def find_pareto_front(material: str, foil_material: str, optimistic: bool, spectrometric: bool) -> list[tuple[float, float, float, float, float, float, float]]:
	"""
	find the pareto front of designs with high sensitivity to signal and low sensitivity to background
	:param material: the material out of which the detector is made
	:param foil_material: the material to put around each channel
	:param optimistic: whether we assume we can use pulse shape discrimination and coincidence subtraction
	:param spectrometric: whether to require that most electrons be fully stopped
	:return: a bunch of designs specified by their width (cm), length (cm), depth (cm),
	         lower threshold (MeV), upper threshold (MeV),
	         background sensitivity, and signal sensitivity
	"""
	os.makedirs("results", exist_ok=True)

	logging.info(f"starting {'optimistic' if optimistic else 'conservative'} pareto front calculation for a {material} {'spectrometer' if spectrometric else 'detector'}...")
	signal_sensitivities = 1 - linspace(1, 0, 9)[1:-1]**2
	num_processes = min(len(signal_sensitivities), os.cpu_count())
	logging.debug(f"running on {num_processes} parallel processes")
	results = []
	with ProcessPoolExecutor(max_workers=num_processes) as executor:
		for sensitivity in signal_sensitivities:
			results.append(executor.submit(
				optimize_detector,
				material, foil_material, sensitivity, 1/3 if spectrometric else 0, optimistic, "any", 16.5,
			))
		designs = []
		for result in results:
			try:
				designs.append(result.result(timeout=1800))
			except RuntimeError:
				designs.append([nan, nan, nan, nan, nan, inf, inf])
			except TimeoutError:
				logging.warning("I think this thread may have crashed?  I'm really sorry; I don't know what to do about that.")
				designs.append([nan, nan, nan, nan, nan, inf, inf])
	logging.debug(f"closing out {num_processes} parallel processes")
	return designs


def optimize_detector(material: str, foil_material: str, signal_sensitivity: float, spectroscopic_quality: float, optimistic: bool, mode: Literal["block", "strip", "any"], incident_energy: float) -> tuple[float, float, float, float, float, float, float]:
	"""
	get the optimal dimensions and thresholds for a detector of the given material with at least the given signal sensitivity
	:param material: the name of the active volume material
	:param foil_material: the name of the material to wrap around the active volume
	:param signal_sensitivity: the required fraction of signal electrons that generate pulses within the thresholds
	:param spectroscopic_quality: the required fraction of electrons that we stop completely or almost completely
	:param optimistic: whether we assume we can use pulse shape discrimination and coincidence subtraction
	:param mode: which set of free parameters and constraints to use.  one of:
	             - "block" – a large chunky detector designed to fully stop the electrons, which will probably not get much spacial information
	             - "strip" – a tiny detector designed to forsake spectral information and minimize background
	             - "any" – it will pick whichever one has the best backgroud performance
	:param incident_energy: the electron energy being optimized for (MeV)
	:return: the width (cm), the length (cm), the depth (cm), the lower threshold (MeV), the upper threshold (MeV), the achieved background sensitivity (per signal electron), and the achieved signal sensitivity
	"""
	os.makedirs("results/detectors", exist_ok=True)

	filename = f"results/detectors/optimal_{'optimistic' if optimistic else 'conservative'}_{signal_sensitivity*100:.0f}pc_{incident_energy:.0f}MeV_{material}_w_{foil_material[:4]}_{mode}_{spectroscopic_quality*100:.0f}.txt"

	try:
		with open(filename) as file:
			if file.read() == "FAILURE":
				raise RuntimeError("we already tried and failed to optimize this one.")
		with open(filename) as file:
			detector = json.load(file)
		material, foil_material = detector["material"], detector["foil material"]
		width, length, depth = detector["width (cm)"], detector["length (cm)"], detector["depth (cm)"]
		lower_threshold, upper_threshold = detector["lower threshold (MeV)"], detector["upper threshold (MeV)"]
		background_sensitivity, signal_sensitivity = detector["background sensitivity"], detector["signal sensitivity"]
		logging.debug("loaded a cached optimized detector")

	except FileNotFoundError:
		coincidence_counting = optimistic
		pulse_shape_discrimination = optimistic and material.startswith("EJ-2")
		if mode == "any":
			solutions = []
			for new_mode in ["block", "strip"]:
				try:
					solutions.append(optimize_detector(material, foil_material, signal_sensitivity, spectroscopic_quality, optimistic, new_mode, incident_energy))
				except RuntimeError:
					pass
			if len(solutions) == 0:
				raise RuntimeError("all of the optimizations failed.")
			else:
				return min(solutions, key=lambda solution: solution[-2])

		else:
			logging.debug(f"commencing a new {'optimistic' if optimistic else 'conservative'} {material} {mode} optimization for {signal_sensitivity:.0%} sensitivity and {spectroscopic_quality:.0%} spectrometry for {incident_energy:.1f} MeV electrons")
			start_time = time()
			try:
				if mode == "block":
					if material == "silicon":
						raise RuntimeError("silicon detectors can't be manufactured that thick.")

					# do a quick test to see if this is possible
					best_possible_energy_deposition = calculate_thresholds(
						material, 10, FOCAL_PLANE_HEIGHT + 10, 10, foil_material, incident_energy, 100*(1 - spectroscopic_quality))[0]
					if best_possible_energy_deposition < incident_energy - .6:
						raise RuntimeError(f"Actually, {material} cannot possibly achieve {spectroscopic_quality:.0%} spectrometry for {incident_energy:.1f} MeV electrons")

					# optimize with fixed thresholds
					lower_percentile, upper_percentile = 100*(1 - signal_sensitivity), 100
					result = optimize.minimize(
						lambda x: detector_quality(
							material, x[0], x[1], x[2], lower_percentile, upper_percentile, foil_material, incident_energy,
							pulse_shape_discrimination, coincidence_counting),  # find the lowest background sensitivity
						constraints=[optimize.NonlinearConstraint(
							lambda x: calculate_thresholds(
								material, x[0], x[1], x[2], foil_material, incident_energy, 100*(1 - spectroscopic_quality))[0],
							lb=incident_energy - .6, ub=inf,
						)] if spectroscopic_quality > 0 else [],
						x0=[4.0, 14.0, 6.0],
						bounds=[
							(0.5, 10.0),
							(FOCAL_PLANE_HEIGHT, FOCAL_PLANE_HEIGHT + 10.0),
							(0.1, 10.0),
						],
						method="cobyqa",
						options=dict(
							initial_tr_radius=0.5,
							final_tr_radius=1.e-4,
						),
					)
					width, length, depth = result.x

				elif mode == "strip":
					if spectroscopic_quality > 0:
						raise RuntimeError("we can't make a spectrometer this thin; no way")
					# optimize with fixed dimensions
					width, length, depth = 0.5, 10.0, 0.05 if material == "silicon" else 0.1
					result = optimize.minimize_scalar(
						lambda x: detector_quality(
							material, width, length, depth, x, x + 100*signal_sensitivity, foil_material, incident_energy,
							pulse_shape_discrimination=pulse_shape_discrimination,
							coincidence_counting=coincidence_counting),  # find the lowest background sensitivity
						bounds=(0., 100.*(1 - signal_sensitivity)),
						options=dict(
							xatol=1.e-4,
						),
					)
					lower_percentile = result.x
					upper_percentile = lower_percentile + 100*signal_sensitivity

				else:
					raise ValueError(f"undefined mode, {mode!r}; what _is_ that?")

				end_time = time()
				if not result.success:
					raise RuntimeError(f"after {result.nfev} steps ({(end_time - start_time)/3600:.2g} hours), {result.message}")
				else:
					logging.info(f"after {result.nfev} steps ({(end_time - start_time)/3600:.2g} hours), we found an optimal {'optimistic' if optimistic else 'conservative'} {mode} that achieves {signal_sensitivity:.3g} for signal and {result.fun:.3g} for background")

			except RuntimeError as e:
				logging.info(f"we failed to find a {'optimistic' if optimistic else 'conservative'} {mode} that achieves signal sensitivity {signal_sensitivity:.3g}; {e}")
				with open(filename, "w") as file:
					file.write("FAILURE")
				raise

		lower_threshold, upper_threshold = calculate_thresholds(material, width, length, depth, foil_material, incident_energy, lower_percentile, upper_percentile)
		background_sensitivity = result.fun

		with open(filename, "w") as file:
			json.dump({
				"material": material,
				"width (cm)": width,
				"length (cm)": length,
				"depth (cm)": depth,
				"lower threshold (MeV)": lower_threshold,
				"upper threshold (MeV)": upper_threshold,
				"foil material": foil_material,
				"incident energy (MeV)": incident_energy,
				"background sensitivity": background_sensitivity,
				"signal sensitivity": signal_sensitivity,
			}, file, indent="\t")

	return width, length, depth, lower_threshold, upper_threshold, background_sensitivity, signal_sensitivity


def detector_quality(
		material: str, width: float, length: float, depth: float,
		lower_percentile: float, upper_percentile: float,
		foil_material: str, incident_energy: float,
		pulse_shape_discrimination: bool, coincidence_counting: bool,
):
	"""
	an objective function to use in the optimization.  it weighs both the signal-to-background ratio and the effect of pileup.
	"""
	background_sensitivity, count_rate = calculate_background_sensitivity(
		material, width, length, depth, lower_percentile, upper_percentile, use_percentiles=True,
		foil_material=foil_material, incident_energy=incident_energy,
		pulse_shape_discrimination=pulse_shape_discrimination,
		coincidence_counting=coincidence_counting,
	)
	return background_sensitivity + count_rate/50_000


def calculate_thresholds(
		material: str, width: float, length: float, depth: float, foil_material: str, incident_energy: float,
		*percentile_values: float, num_particles=1_000_000,
) -> tuple[float, ...]:
	"""
	the thresholds that achieve the given percentiles
	"""
	cache_keys = []
	thresholds = []
	for i, percentile_value in enumerate(percentile_values):
		cache_keys.append(f"{material}, {width:.12g}, {length:.12g}, {depth:.12g}, "
		                  f"{incident_energy:.12g}, {percentile_value:.12g}, thresholds")
		threshold = None
		# first, try to load it from the cache
		try:
			with open("results/cache.txt", mode="r") as file:
				for line in file.readlines():
					input_string, output_string = line.split(" -> ")
					if input_string == cache_keys[i]:
						threshold = float(output_string)
						break
		except FileNotFoundError:
			pass
		thresholds.append(threshold)

	if not any(threshold is None for threshold in thresholds):
		return tuple(thresholds)

	width = max(0.001, width)
	depth = max(0.001, depth)
	detector = Detector(
		material=material, width=width, length=length, depth=depth, foil_material=foil_material)
	beam = Beam("electron", tight_spectrum(incident_energy), width=width, height=FOCAL_PLANE_HEIGHT, shape="rectangular")
	energies, _ = calculate_response(detector, beam, num_particles=num_particles)
	efficiency = MATERIAL_DATA[material]["efficiency"]

	def fraction_below(threshold):
		energy_uncertainty = sqrt(energies/efficiency)
		score = (threshold - energies)/energy_uncertainty
		probability_below = 1/2 + 1/2*erf(score/sqrt(2))  # approximate the Poisson distribution as Gaussian so that it's continuus
		return probability_below.sum()/energies.size

	for i, percentile_value in enumerate(percentile_values):
		if thresholds[i] is None:
			threshold = find_root(
				lambda threshold: 100*fraction_below(threshold) - percentile_value,
				bracket=(0.0, incident_energy + 1.0),
				x0=percentile(energies, percentile_value),
			)
			thresholds[i] = threshold

			os.makedirs("results", exist_ok=True)
			with open("results/cache.txt", mode="a") as file:
				file.write(f"{cache_keys[i]} -> {threshold}\n")

	return tuple(thresholds)


def calculate_background_sensitivity(
		material: str, width: float, length: float, depth: float, lower_percentile: float, upper_percentile: float,
		foil_material: str, incident_energy: float,
		pulse_shape_discrimination: bool, coincidence_counting: bool,
		use_percentiles=True, num_electrons=1_000_000, num_background_particles=5_000_000,
) -> tuple[float, float]:
	"""
	the background sensitivity of this detector assuming ambient neutrons and photons with a 1/E² spectrum,
	expressed as the number of background counts per incident signal electron, and
	the total unthresholded count rate this detector would see per second
	"""
	width = max(0.001, width)
	depth = max(0.001, depth)
	if use_percentiles:
		lower_threshold, upper_threshold = calculate_thresholds(
			material, width, length, depth, foil_material, incident_energy, lower_percentile, upper_percentile,
			num_particles=num_electrons)
	else:
		lower_threshold, upper_threshold = lower_percentile, upper_percentile
	detector = Detector(
		material=material, width=width, length=length, depth=depth, foil_material=foil_material,
		lower_threshold=lower_threshold, upper_threshold=upper_threshold)

	total_count_rate = ELECTRON_RATE
	total_detection_rate = 0.
	total_detection_rate_var = 0.

	# cross-talk
	electron_beam = Beam("electron", tight_spectrum(incident_energy), width=width, height=FOCAL_PLANE_HEIGHT, shape="rectangular")
	_, _, crosstalk_sensitivity, crosstalk_sensitivity_unc = calculate_sensitivity(
		detector.without_thresholds(), electron_beam, num_particles=num_electrons, use_cache=True)
	total_count_rate += ELECTRON_RATE*crosstalk_sensitivity
	if not coincidence_counting:
		_, _, crosstalk_sensitivity, crosstalk_sensitivity_unc = calculate_sensitivity(
			detector, electron_beam, num_particles=num_electrons, use_cache=True)
		total_detection_rate += ELECTRON_RATE*crosstalk_sensitivity
		total_detection_rate_var += (ELECTRON_RATE*crosstalk_sensitivity_unc)**2

	# background radiation
	for particle, flux_rate, spectrum, discrimination in [("neutron", NEUTRON_FLUX_RATE, BACKGROUND_NEUTRON_SPECTRUM, pulse_shape_discrimination), ("photon", PHOTON_FLUX_RATE, BACKGROUND_PHOTON_SPECTRUM, False)]:
		width_buffer = min(width, depth, 2.0)
		background_beam = Beam(particle, spectrum, width=width + 2*width_buffer, height=length, shape="rectangular")
		background_sensitivity, background_sensitivity_unc, _, _ = calculate_sensitivity(
			detector.without_thresholds(), background_beam, num_particles=num_background_particles, use_cache=True)
		total_count_rate += flux_rate*(width + 2*width_buffer)*length*background_sensitivity
		if not discrimination:
			background_sensitivity, background_sensitivity_unc, _, _ = calculate_sensitivity(
				detector, background_beam, num_particles=num_background_particles, use_cache=True)
			total_detection_rate += flux_rate*(width + 2*width_buffer)*length*background_sensitivity
			total_detection_rate_var += (flux_rate*(width + 2*width_buffer)*length*background_sensitivity_unc)**2

	# intrinsic background
	molar_background_rate = MATERIAL_DATA[material]["background"]  # Bq/molecule
	molar_mass = sum(ELEMENT_MASSES[symbol]*abundance for symbol, abundance in MATERIAL_DATA[material]["elements"].items())  # Da/molecule
	mass = width*length*depth*MATERIAL_DATA[material]["density"]  # g
	total_detection_rate += mass/(molar_mass*1.661e-24)*molar_background_rate  # Bq

	total_detection_rate_unc = sqrt(total_detection_rate_var)
	if total_detection_rate_unc > max(.10*total_detection_rate, .10*ELECTRON_RATE):
		logging.warning(
			f"when calculating the sensitivity of a {detector.width:.2g}×{detector.length:.2g}×{detector.depth:.2g} cm "
			f"{detector.material_name} detector to background, counting only particles between "
			f"{detector.lower_threshold:.2g} and {detector.upper_threshold:.2g} MeV, we got an unacceptably "
			f"uncertain anser of {total_detection_rate:.3g} ± {total_detection_rate_unc:.3g}.")

	return total_detection_rate/ELECTRON_RATE, total_count_rate


def tight_spectrum(central_energy: float, width=0.3) -> Spectrum:
	lower_bound, upper_bound = central_energy - width/2, central_energy + width/2
	return Spectrum(f"{lower_bound:.1f}–{upper_bound:.1f}", array([lower_bound, upper_bound]), array([1., 1.]))


def find_root(f: Callable[[float], float], bracket: tuple[float, float], x0: float, **kwargs) -> float:
	"""
	it's like Scipy's quadratic Brent root-finding algorithm but it takes an initial gess,
	and returns the bounds if it seems out of bounds.
	and it assumes that the function is monotonicly increasing.
	"""
	if bracket[0] >= bracket[1]:
		raise ValueError(f"the bounds must be ascending, not {bracket}.")
	if x0 < bracket[0] or x0 > bracket[1]:
		raise ValueError(f"the initial gess {x0} is not in the feasible range {bracket}.")
	# check the bounds to make sure there's actually a root in this bracket
	left, right = bracket
	if f(left) >= 0:
		return left
	if f(right) <= 0:
		return right
	# shift x0 a bit if it's redundant with one of the bounds
	if x0 < 0.99*left + 0.01*right:
		x0 = 0.99*left + 0.01*right
	elif x0 > 0.01*left + 0.99*right:
		x0 = 0.01*left + 0.99*right
	# change one of the bounds to x0 to incorporate the initial gess into the search
	y0 = f(x0)
	if y0 < 0:
		left = x0
	elif y0 > 0:
		right = x0
	else:
		return x0
	# run Scipy's Brent algorithm
	solution = optimize.root_scalar(f, bracket=(left, right), **kwargs)
	if not solution.converged:
		logging.warning(f"root_scalar did not converge; it returned a result of {solution.flag}")
	return solution.root


def test_plot_responses():
	plot_responses(Detector("EJ-276D", width=2, length=10, depth=5, lower_threshold=5, upper_threshold=17), incident_energy=16.5)


if __name__ == "__main__" or __name__ == "__mp_main__":
	os.makedirs("results", exist_ok=True)
	logging.basicConfig(
		level=logging.DEBUG, filename="results/pareto.log", encoding="utf-8",
		datefmt="%m-%d %H:%M:%S", format="%(asctime)s %(process)-05d %(levelname)-5.5s %(message)s")
	logging.getLogger().addHandler(logging.StreamHandler())
	logging.getLogger("filelock").setLevel(logging.WARNING)
	logging.getLogger("matplotlib").setLevel(logging.WARNING)
	logging.getLogger("PIL").setLevel(logging.WARNING)

if __name__ == "__main__":
	parser = argparse.ArgumentParser(
		description="Find a Pareto front of optimal spectrometer designs for different materials")
	parser.add_argument(
		"--materials", type=str,
		help="Comma-separated list of materials to try")
	parser.add_argument(
		"--foil-material", type=str, default="aluminum",
		choices=["aluminum", "tin", "tungsten", "gold", "uranium"],
		help="The name of the material to wrap around each channel")
	parser.add_argument("--require-spectrometry", action="store_true")
	args = parser.parse_args()

	plot_pareto_fronts(
		args.materials.split(","),
		{
			"EJ-276D": dict(color="C2", linestyle=";"),
			"EJ-100": dict(color="C2", linestyle=":"),
			"LaBr3": dict(color="C3", linestyle="-"),
			"LaCl3": dict(color="C3", linestyle="--"),
			"BGO": dict(color="C3", linestyle=";"),
			"LYSO": dict(color="C3", linestyle=":"),
			"quartz": dict(color="C0", linestyle="-"),
			"PMMA": dict(color="C0", linestyle="--"),
			"silicon": dict(color="C1", linestyle="-"),
		},
		args.foil_material,
		args.require_spectrometry,
	)
	plt.show()
