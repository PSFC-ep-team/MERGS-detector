""" a formalism for rectangular detectors with simple energy thresholding """

from __future__ import annotations

import os

from numpy import inf, array, isclose, histogram, linspace, zeros_like, genfromtxt, exp, sqrt, concatenate, quantile, unique, interp, diff
import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from data import MATERIAL_DATA
from simulation import Beam, simulate, Solid, Spectrum


VERBINSKI_DATA = genfromtxt("data/verbinski_light_yields.csv", names=True, delimiter=",")


def calculate_sensitivity(detector: Detector, beam: Beam, num_particles=10000, use_cache=False, skip_undetectable_tracks=True) -> tuple[float, float, float, float]:
	"""
	calculate the fraction of these incident particles that are detected by this detector and by adjacent detectors
	:return: the direct sensitivity, the direct sensitivity uncertainty, the cross-talk sensitivity, and the cross-talk sensitivity uncertainty
	"""
	cache_key = (f"{detector.material_name}, {detector.width:.12g}, {detector.depth:.12g}, "
	             f"{detector.lower_threshold:.12g}, {detector.upper_threshold:.12g}, "
	             f"{beam.particle_name}, {beam.energy}, {beam.diameter:.12g}, "
	             f"{beam.width:.12g}, {beam.height:.12g}, {beam.distance:.12g}, {beam.shape}")
	if use_cache:
		# first, try to load it from the cache
		try:
			with open("results/cache.txt", mode="r") as file:
				for line in file.readlines():
					input_string, output_string = line.split(" -> ")
					if input_string == cache_key:
						results = output_string.split(",")
						return tuple(float(x) for x in results)
		except FileNotFoundError:
			pass

	efficiency = MATERIAL_DATA[detector.material_name]["efficiency"]

	# truncate the spectrum to save time, since nothing lower than the lower threshold matters
	if type(beam.energy) is Spectrum:
		if skip_undetectable_tracks:
			lower_error = sqrt(max(0, detector.lower_threshold)/efficiency)
			lower_cutoff = min(detector.lower_threshold, quantile(beam.energy.energies, .99, weights=beam.energy.probabilities, method="inverted_cdf")) - 10*lower_error
			truncated_spectrum, simulated_fraction = beam.energy.truncate(lower_cutoff)
			beam = Beam(beam.particle_name, truncated_spectrum, beam.shape, beam.diameter, beam.width, beam.height, beam.x, beam.y, beam.distance)
		else:
			simulated_fraction = 1
	else:
		if detector.lower_threshold > beam.energy:
			return 0, 0, 0, 0
		simulated_fraction = 1

	# do the simulation
	energy_deposited_directly, energy_deposited_indirectly = calculate_response(detector, beam, num_particles)

	sensitivity, sensitivity_error = [], []
	for energy_deposited in [energy_deposited_directly, energy_deposited_indirectly]:
		# determine the energy resolution
		energy_uncertainty = sqrt(energy_deposited/efficiency)

		# calculate the sensitivity to signal
		lower_score = (detector.lower_threshold - energy_deposited)/energy_uncertainty
		upper_score = (detector.upper_threshold - energy_deposited)/energy_uncertainty
		probability_detected = 1/2*(erf(upper_score/sqrt(2)) - erf(lower_score/sqrt(2)))  # approximate the Poisson distribution as Gaussian so that it's continuus
		sensitivity.append(
			probability_detected.sum()/num_particles*simulated_fraction)
		sensitivity_error.append(
			sqrt(
				((probability_detected**2).sum()/num_particles - (probability_detected.sum()/num_particles)**2)/
				(num_particles - 1)
			)*simulated_fraction)

	direct_sensitivity, cross_sensitivity = sensitivity
	direct_sensitivity_error, cross_sensitivity_error = sensitivity_error

	if use_cache:
		os.makedirs("results", exist_ok=True)
		with open("results/cache.txt", mode="a") as file:
			file.write(f"{cache_key} -> {direct_sensitivity}, {direct_sensitivity_error}, {cross_sensitivity}, {cross_sensitivity_error}\n")

	return direct_sensitivity, direct_sensitivity_error, cross_sensitivity, cross_sensitivity_error


def calculate_response(detector: Detector, beam: Beam, num_particles=10000) -> tuple[NDArray, NDArray]:
	""" run a simulation for this detector and extract the total light output from each interacting particle in both this and adjacent detectors """
	solids = []
	# instantiate three adjacent detectors
	for x in [-detector.width - detector.separation, 0, detector.width + detector.separation]:
		solids.append(Solid("box", x_position=x, x=detector.width, y=detector.length, z=detector.depth))
	# instantiate some thin foil between them
	if detector.separation != 0:
		for x in [-detector.width/2 - detector.separation/2, detector.width/2 + detector.separation/2]:
			solids.append(Solid("box", x_position=x, x=detector.separation, y=detector.length, z=detector.depth, material="aluminum"))

	# run the simulation
	entries = simulate(
		detector.material_name,
		solids,
		beam,
		num_particles,
		full_output=True)

	# discard useless rows
	entries = entries[entries["E_depositedMeV"] > 0]
	# no one talks about positrons but since no one talks about it I think that means they have to be the same as electrons?
	entries["ParticleName"][entries["ParticleName"] == "e+"] = "e-"

	# sort particles by detector
	responses = []
	present_particles = list(set(entries["ParticleName"]))
	for detector_index in range(3):
		probabilities = []
		response = []
		for particle in present_particles:
			local_entries = entries[(entries["detector"] == detector_index) & (entries["ParticleName"] == particle)]
			interacting_events = local_entries["EventID"][diff(concatenate([[-1], local_entries["EventID"]])) > 0]
			energy_deposited = histogram(
				local_entries["EventID"],
				weights=local_entries["E_depositedMeV"],
				bins=concatenate([interacting_events, [inf]]))[0]
			light_yield = calculate_light_yield(
				energy_deposited, particle, detector.material_name)
			light_yield = light_yield[light_yield > 0]
			response.append(light_yield)
			probabilities.append(light_yield.size/num_particles)
		# check to make sure we're not ignoring important synergies
		for i in range(len(probabilities)):
			for j in range(i):
				if probabilities[i]*probabilities[j] > .01:
					raise ValueError(f"this response function contains significant components from both {present_particles[i]} ({probabilities[i]:.1%}) and {present_particles[j]} ({probabilities[j]:.1%}), so I don't know how to calculate the light yield of compound pulses.")
		responses.append(concatenate(response))

	return responses[1], concatenate([responses[0], responses[2]])  # combine the two adjacent detectors when you return


def calculate_light_yield(deposited_energy: float | NDArray, particle: str, material: str) -> float | NDArray:
	"""
	calculate the pulse height in MeVee from this particle depositing energy in this material
	:param deposited_energy: the amount of energy transfered to the material (MeV)
	:param particle: the type of particle
	:param material: the medium in which energy is being deposited
	:return: the amount of light produced (MeVee)
	"""
	if particle == "e-":
		# by definition
		return deposited_energy
	elif particle == "e+":
		# assume positrons behave the same as electrons?
		return calculate_light_yield(deposited_energy, "e-", material)
	elif material == "silicon":
		# not a scintillator; based on released charge carriers
		return deposited_energy
	elif material in ["quartz", "PMMA"]:
		raise NotImplementedError("I don't know how light yield in cherenkov detectors works")
	elif material == "EJ-276D" and particle == "proton":
		# Ngo et al, Nucl Inst Method Phys Res A 1051 (2023), 168216
		return 0.73*deposited_energy - 3.5*(1 - exp(-0.20*deposited_energy))
	elif material == "EJ-276D":
		# assume EJ-276D is similar to EJ-301
		return calculate_light_yield(deposited_energy, particle, "EJ-301")
	elif material == "EJ-301" and particle in ["proton", "carbon", "alpha"]:
		# Verbinski et al, Nucl Inst Method 65 (1968), p 8--25
		return interp(deposited_energy, VERBINSKI_DATA["energy"], VERBINSKI_DATA[particle])*(2*1.28**2/(2*1.28 + 0.510999))
	elif material == "EJ-301" and particle == "deuteron":
		# Di Fulvio et al (2016)
		deposited_energy = 9/8*deposited_energy
		return 0.61*deposited_energy - 3.13*(1 - np.exp(-0.16*deposited_energy))
	elif material == "EJ-100":
		# assume EJ-100 is similar to EJ-276
		return calculate_light_yield(deposited_energy, particle, "EJ-276D")
	elif particle in ["deuteron", "triton"]:
		# assume deuterons and tritons have similar curves to protons
		return calculate_light_yield(deposited_energy, "proton", material)
	elif particle == "alpha":
		# this is a _very_ rough estimate based on John Ball's graph for xylene
		return calculate_light_yield(deposited_energy/2, "proton", material)
	elif np.all(deposited_energy <= 0.05):
		# negligible
		return zeros_like(deposited_energy)
	elif particle[-1] == "9" or particle[-2] in "0123456789":
		# heavy ions (which I'm defining as 9 or heavier) are negligible per John Ball
		return zeros_like(deposited_energy)
	elif particle in ["neutron", "gamma"]:
		# sometimes neutrons and photons deposit energy thru absorption and photoionization, in which case the energy is probably actually in a low-energy heavy ion so probably doesn't generate light, right?
		return zeros_like(deposited_energy)
	elif material in ["LaBr3", "LYSO"] and particle == "proton":
		# no one knows??? I guess it must not be important... assuming max light yield is the most conservative
		return deposited_energy
	else:
		raise ValueError(f"I don't know the light yield curve for {particle}s in {material}")


class Detector:
	def __init__(self, material: str, width: float, length: float, depth: float, separation=0, lower_threshold=0., upper_threshold=inf):
		"""
		a single channel of an electron detector
		:param material: the name of the detection material
		:param width: the scale of the detector in the dispersive direction (cm)
		:param length: the scale of the detector in the nondispersive direction (cm)
		:param depth: the scale of the detector in the beam direction (cm)
		:param separation: the amount of aluminum to put between adjacent detectors (cm)
		:param lower_threshold: the minimum amount of energy in a pulse to be detected (MeV)
		:param upper_threshold: the maximum amount of energy in a pulse to be detected (MeV)
		"""
		if lower_threshold > upper_threshold:
			raise ValueError("These thresholds don't make any logical sense.")
		self.material_name = material
		self.density = MATERIAL_DATA[material]["density"]  # g/cm³
		self.elements = MATERIAL_DATA[material]["elements"]
		self.width = width
		self.length = length
		self.depth = depth
		self.separation = separation
		self.lower_threshold = lower_threshold
		self.upper_threshold = upper_threshold


def test_spectral_truncation():
	detector = Detector("EJ-276D", 5.0, 10.0, 10.0, lower_threshold=18)
	spectrum = Spectrum("uniform", array([10., 20.]), array([1., 1.]))
	num_particles = 1_000_000
	pure_sensitivity, _, _, _ = calculate_sensitivity(
		detector, Beam("electron", spectrum),
		num_particles=num_particles, skip_undetectable_tracks=False)
	clever_sensitivity, _, _, _ = calculate_sensitivity(
		detector, Beam("electron", spectrum),
		num_particles=num_particles, skip_undetectable_tracks=True)
	assert isclose(pure_sensitivity, clever_sensitivity, rtol=0.005)


def test_light_yield():
	import matplotlib.pyplot as plt

	energy = linspace(0, 20, 201)

	plt.figure(figsize=(4, 3))
	plt.plot(energy, calculate_light_yield(energy, "proton", "EJ-301"), label="Protons")
	plt.plot(energy, calculate_light_yield(energy, "alpha", "EJ-301"), label="Alphas")
	plt.plot(energy, calculate_light_yield(energy, "carbon", "EJ-301"), label="Carbons")
	plt.plot(energy, calculate_light_yield(energy, "e-", "EJ-301"), "k--", label="Electrons")
	plt.legend()
	plt.xlabel("Energy (MeV)")
	plt.ylabel("Light output (MeVee)")
	plt.xlim(0, 20)
	plt.ylim(0, 20)
	plt.tight_layout()
	plt.savefig("figures/test_light_yield_ball_thesis_comparison.pdf")

	plt.figure(figsize=(4, 3))
	plt.plot(energy, calculate_light_yield(energy, "proton", "EJ-301"), label="EJ-301")
	plt.plot(energy, calculate_light_yield(energy, "proton", "EJ-276D"), label="EJ-276D")
	plt.legend()
	plt.xlabel("Energy (MeV)")
	plt.ylabel("Light output (MeVee)")
	plt.xlim(0, 20)
	plt.ylim(0, 20)
	plt.tight_layout()
	plt.savefig("figures/test_light_yield_organic_comparison.pdf")

	plt.close("all")


def test_response_functions():
	import matplotlib.pyplot as plt

	energy_bins = linspace(0, 20, 101)

	for material in ["EJ-276D", "LaBr3"]:
		plt.figure()
		for energy, particle in [(14.05, "neutron"), (16.75, "photon")]:
			plt.hist(
				calculate_response(
					Detector(material, 5, 5, 5),
					Beam(particle, energy),
					num_particles=100_000,
				)[0],
				bins=energy_bins,
				alpha=0.5,
				label=particle.capitalize() + "s"
			)
		plt.legend()
		plt.xlabel("Pulse height (MeVee)")
		plt.xlim(0, 20)
		plt.ylim(0, 4_000)
		plt.tight_layout()
		plt.savefig(f"figures/test_response_function_of_{material}.pdf")

	plt.close("all")
