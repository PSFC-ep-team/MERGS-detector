""" a formalism for rectangular detectors with simple energy thresholding """

from __future__ import annotations

import os
import re

from numpy import inf, array, isclose, histogram, linspace, empty, zeros_like, genfromtxt, exp, sqrt, concatenate, \
	quantile, unique, interp, diff
import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from data import MATERIAL_DATA, PARTICLE_NAMES, ELEMENT_NAMES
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

	# estimate the resolution parameters
	efficiency = MATERIAL_DATA[detector.material_name]["efficiency"]
	if MATERIAL_DATA[detector.material_name]["information_carrier"] == "photon":
		efficiency *= .10  # assume only 10% of photons are measured if it's a scintillator or cherenkov detector
	α = 0.05 if MATERIAL_DATA[detector.material_name]["information_carrier"] == "photon" else 0
	β = sqrt(1/efficiency)
	resolution = lambda light_yield: light_yield * sqrt(α**2 + β**2/light_yield)

	# truncate the spectrum to save time, since nothing lower than the lower threshold matters
	if type(beam.energy) is Spectrum:
		if skip_undetectable_tracks:
			lower_error = resolution(max(0, detector.lower_threshold))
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
	direct_light_yield, indirect_light_yield = calculate_response(detector, beam, num_particles)  # MeVee

	sensitivity, sensitivity_error = [], []
	for light_yield in [direct_light_yield, indirect_light_yield]:
		# determine the energy resolution
		energy_uncertainty = resolution(light_yield)  # MeVee

		# calculate the sensitivity to signal
		lower_score = (detector.lower_threshold - light_yield)/energy_uncertainty
		upper_score = (detector.upper_threshold - light_yield)/energy_uncertainty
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
	for x in [-detector.width, 0, detector.width]:
		solids.append(Solid(
			"box", x_position=x,
			x=detector.width - detector.foil_thickness, y=detector.length, z=detector.depth))
	# instantiate some thin foil around them
	if detector.foil_thickness != 0:
		for x in [-3*detector.width/2, -detector.width/2, detector.width/2, 3*detector.width/2]:
			solids.append(Solid(
				"box", x_position=x,
				x=detector.foil_thickness, y=detector.length, z=detector.depth, material=detector.foil_material))
		for y in [-detector.length/2 - detector.foil_thickness/2, detector.length/2 + detector.foil_thickness/2]:
			solids.append(Solid(
				"box", y_position=y,
				x=3*detector.width + detector.foil_thickness, y=detector.foil_thickness, z=detector.depth, material=detector.foil_material))
		solids.append(Solid(
			"box", z_position=detector.depth/2 + detector.foil_thickness/2,
			x=3*detector.width + detector.foil_thickness, y=detector.length + 2*detector.foil_thickness, z=detector.foil_thickness, material=detector.foil_material))

	# run the simulation
	entries = simulate(
		detector.material_name,
		solids,
		beam,
		num_particles,
		full_output=True)

	# discard useless rows
	entries = entries.Filter("E_deposited > 0")

	# sort particles by detector
	responses = []
	for detector_index in range(3):
		local_entries = entries.Filter(f"channel == {detector_index}")
		local_particle_ids = local_entries.AsNumpy(["ParticleID"])["ParticleID"]
		local_light_yield = empty(local_entries.Count().GetValue())
		for particle_id in unique(local_particle_ids):
			relevant_entries = local_entries.Filter(f"ParticleID == {particle_id}")  # do the light yield curve for each particle species
			local_light_yield[local_particle_ids == particle_id] = calculate_light_yield(
				relevant_entries.AsNumpy(["E_deposited"])["E_deposited"],
				PARTICLE_NAMES[particle_id],
				detector.material_name)
		local_event_ids = local_entries.AsNumpy(["EventID"])["EventID"]
		light_yield = histogram(
			local_event_ids,
			weights=local_light_yield,
			bins=concatenate([unique(local_event_ids), [inf]]))[0]
		light_yield = light_yield[light_yield > 0]
		responses.append(light_yield)

	return responses[1], concatenate([responses[0], responses[2]])  # combine the two adjacent detectors when you return


def calculate_light_yield(deposited_energy: float | NDArray, particle: str, material: str) -> float | NDArray:
	"""
	calculate the pulse height in MeVee from this particle depositing energy in this material
	:param deposited_energy: the amount of energy transfered to the material (MeV)
	:param particle: the type of particle
	:param material: the medium in which energy is being deposited
	:return: the amount of light produced (MeVee)
	"""
	if material == "silicon":
		# not a scintillator; based on released charge carriers
		return deposited_energy
	elif particle == "electron":
		# by definition
		return deposited_energy
	elif particle == "antielectron":
		# assume positrons behave the same as electrons?
		return calculate_light_yield(deposited_energy, "electron", material)
	elif material in ["quartz", "PMMA"]:
		# anything other than a positron or electron is too heavy to give off Cherenkov radiation
		return 0
	elif material == "EJ-276D" and particle == "proton":
		# Ngo et al, Nucl Inst Method Phys Res A 1051 (2023), 168216
		return 0.73*deposited_energy - 3.5*(1 - exp(-0.20*deposited_energy))
	elif material == "EJ-276D":
		# assume EJ-276D is similar to EJ-301
		return calculate_light_yield(deposited_energy, particle, "EJ-301")
	elif material == "EJ-301" and particle in ["proton", "alpha"]:
		# Verbinski et al, Nucl Inst Method 65 (1968), p 8--25
		Na22_edge = 2*1.28**2/(2*1.28 + 0.510999)
		return interp(deposited_energy, VERBINSKI_DATA["energy"], VERBINSKI_DATA[particle])*Na22_edge
	elif material == "EJ-301" and re.fullmatch(r"C[0-9]+\**", particle):
		# Verbinski et al, Nucl Inst Method 65 (1968), p 8--25
		Na22_edge = 2*1.28**2/(2*1.28 + 0.510999)
		return interp(deposited_energy, VERBINSKI_DATA["energy"], VERBINSKI_DATA["carbon"])*Na22_edge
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
	elif re.fullmatch(r"[A-Z][a-z]?[0-9]+\**", particle):
		# other ions can be guestimated by this Bethe-Bloch-inspired formula
		a_str, z_str = re.fullmatch(r"([A-Z][a-z]?)([0-9]+)\**", particle).groups()
		A = ELEMENT_NAMES.index(a_str)
		Z = int(z_str)
		return calculate_light_yield(deposited_energy*16/(A*Z**2), "alpha", material)
	elif particle in ["neutron", "photon"]:
		# sometimes neutrons and photons deposit energy thru absorption and photoionization, in which case the energy is probably actually in a low-energy heavy ion so probably doesn't generate light, right?
		return zeros_like(deposited_energy)
	elif material in ["NaI", "LaBr3", "LaCl3", "BGO", "LYSO"] and particle == "proton":
		# no one knows??? I guess it must not be important... assuming max light yield is the most conservative
		return deposited_energy
	else:
		raise ValueError(f"I don't know the light yield curve for {particle}s in {material}")


class Detector:
	def __init__(self, material: str, width: float, length: float, depth: float, foil_material="aluminum", foil_thickness=0.02, lower_threshold=0., upper_threshold=inf):
		"""
		a single channel of an electron detector
		:param material: the name of the detection material
		:param width: the scale of the detector in the dispersive direction (cm)
		:param length: the scale of the detector in the nondispersive direction (cm)
		:param depth: the scale of the detector in the beam direction (cm)
		:param foil_material: the type of foil to put between adjacent detectors
		:param foil_thickness: the amount of foil to put between adjacent detectors (cm)
		:param lower_threshold: the minimum amount of energy in a pulse to be detected (MeV)
		:param upper_threshold: the maximum amount of energy in a pulse to be detected (MeV)
		"""
		if lower_threshold > upper_threshold:
			raise ValueError("These thresholds don't make any logical sense.")
		self.material_name = material
		self.density = MATERIAL_DATA[material]["density"]  # g/cm³
		self.width = width
		self.length = length
		self.depth = depth
		self.foil_material = foil_material
		self.foil_thickness = foil_thickness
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
	plt.plot(energy, calculate_light_yield(energy, "C12", "EJ-301"), label="Carbons")
	plt.plot(energy, calculate_light_yield(energy, "electron", "EJ-301"), "k--", label="Electrons")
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


if __name__ == "__main__":
	import matplotlib.pyplot as plt

	os.makedirs("figures", exist_ok=True)

	energy_bins = linspace(0, 20, 41)

	for material, l_CSDA, r_Moliere in [
		("EJ-276D", 5.0, 1.9), ("EJ-100", 5.2, 2.0),
		("quartz", 3.1, 1.2), ("PMMA", 6.4, 1.8),
		("silicon", 0.06, 0.1),
		("LaBr3", 1.6, 2.3), ("LaCl3", 2.1, 2.2), ("BGO", 1.2, 2.0), ("NaI", 2.2, 2.6), ("LYSO", 1.2, 2.0),
	]:
		plt.figure(figsize=(4.0, 3.0))
		for energy, particle, color in [(14.05, "neutron", "gray"), (10, "photon", "green"), (16.75, "electron", "blue")]:
			response = histogram(
				calculate_response(
					Detector(material, 2*r_Moliere, 2*r_Moliere, 1.5*l_CSDA),
					Beam(particle, energy),
					num_particles=10_000,
				)[0],
				bins=energy_bins,
			)[0]/10_000
			plt.stairs(
				response, energy_bins,
				color="tab:" + color,
				linewidth=1.5,
				label=f"{energy:.1f} MeV {particle.capitalize()}s",
			)
		plt.grid()
		plt.legend()
		plt.yscale("log")
		plt.xlabel("Pulse height (MeVee)")
		plt.ylabel("Response (probability/bin)")
		plt.xlim(0, 18)
		plt.ylim(1e-3, 1)
		plt.tight_layout()
		plt.savefig(f"figures/response_function_of_{material}.pdf")

	plt.close("all")
