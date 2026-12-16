""" a function to facilitate building simple Grasshopper input decks """

from __future__ import annotations

import filecmp
import os
import shutil
import subprocess
from typing import Literal
import xml.etree.ElementTree as xml

from numpy import savetxt, concatenate, sin, cos, array, stack, interp, isclose, hypot, count_nonzero, diff, \
	unique, nonzero
from numpy.typing import NDArray
from ROOT import RDataFrame
from scipy import integrate

from data import PARTICLE_DATA, MATERIAL_DATA, ELEMENT_MASSES, ELEMENT_NAMES, PARTICLE_NAMES


def simulate(detector_material: str, solids: list[Solid], beam: Beam, num_particles: int, debug_mode=False, full_output=False) -> RDataFrame:
	"""
	run a Geant4 simulation of a beam of these particles hitting a detector.
	:return: the track data from Grasshopper
	"""
	run_dir = f"run/proc{os.getpid()}"
	os.makedirs(run_dir, exist_ok=True)

	# start by instantiating the input deck
	input_deck = xml.Element("gdml", {
		"xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
		"xsi:noNamespaceSchemaLocation": os.path.expanduser("~/grasshopper/schema/gdml.xsd"),
	})
	materials = xml.SubElement(input_deck, "materials")
	definitions = xml.SubElement(input_deck, "define")
	solid_group = xml.SubElement(input_deck, "solids")
	structure = xml.SubElement(input_deck, "structure")
	setup = xml.SubElement(input_deck, "setup", name="Default", version="1.0")

	# first apply detector_material to every detector solid
	for solid in solids:
		if solid.material == "detector":
			solid.material = detector_material

	# specify the materials
	for material in {solid.material for solid in solids}:
		density = MATERIAL_DATA[material]["density"]
		elements = MATERIAL_DATA[material]["elements"]
		for element in elements.keys() | {"N"}:
			element_info = xml.SubElement(
				materials, "element", Z=f"{ELEMENT_NAMES.index(element)}", name=element)
			xml.SubElement(
				element_info, "atom", value=f"{ELEMENT_MASSES[element]}", unit="g/mole")
		material_info = xml.SubElement(
			materials, "material", name=material, state="solid")
		xml.SubElement(material_info, "D", value=f"{density}", unit="g/cm3")
		for element, abundance in elements.items():
			xml.SubElement(material_info, "composite", ref=element, n=f"{abundance}")
	material_info = xml.SubElement(
		materials, "material", name="vacuum", state="gas")
	xml.SubElement(material_info, "D", value="0", unit="g/cm3")
	xml.SubElement(material_info, "composite", ref="N", n="1.0")

	# specify output settings
	xml.SubElement(definitions, "constant", name="TextOutputOn", value="0")
	xml.SubElement(definitions, "constant", name="BriefOutputOn", value="0")
	xml.SubElement(definitions, "constant", name="VRMLvisualizationOn", value="1" if debug_mode else "0")
	xml.SubElement(definitions, "constant", name="EventsToAccumulate", value="100" if debug_mode else "0")
	# specify particle selections
	xml.SubElement(definitions, "constant", name="LightProducingParticle", value="0")
	xml.SubElement(definitions, "constant", name="LowEnergyCutoff", value="0")
	xml.SubElement(definitions, "constant", name="KeepOnlyMainParticle", value="0")
	xml.SubElement(definitions, "quantity",
	               name="ProductionLowLimit", type="threshold", value="1", unit="keV")
	# specify output filters
	xml.SubElement(definitions, "constant", name="SaveSurfaceHitTrack", value="0")
	xml.SubElement(definitions, "constant", name="SaveTrackInfo", value="1" if full_output else "0")
	xml.SubElement(definitions, "constant", name="SaveEdepositedTotalEntry", value="0" if full_output else "1")
	# specify the bean
	xml.SubElement(definitions, "constant", name="RandomGenSeed", value="69")
	xml.SubElement(definitions, "constant", name="EventsToRun", value=f"{num_particles}")
	xml.SubElement(definitions, "constant", name="ParticleNumber", value=f"{beam.number}")
	xml.SubElement(definitions, "quantity",
	               name="BeamOffsetX", type="coordinate", value=f"{beam.x}", unit="cm")
	xml.SubElement(definitions, "quantity",
	               name="BeamOffsetY", type="coordinate", value=f"{beam.y}", unit="cm")
	if beam.shape == "circular":
		xml.SubElement(definitions, "quantity",
		               name="BeamOffsetZ", type="coordinate", value=f"{-beam.distance}", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamSize", type="length", value=f"{beam.diameter/2}", unit="cm")
	elif beam.shape == "rectangular":
		xml.SubElement(definitions, "quantity",
		               name="BeamOffsetZ", type="coordinate", value=f"{-beam.distance}", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamWidth", type="length", value=f"{beam.width}", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamHeight", type="length", value=f"{beam.height}", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamSize", type="length", value="-4", unit="mm")
	elif beam.shape == "ambient":
		xml.SubElement(definitions, "quantity",
		               name="WorldRadius", type="length", value=f"{beam.distance}", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamOffsetZ", type="coordinate", value="0", unit="cm")
		xml.SubElement(definitions, "quantity",
		               name="BeamSize", type="length", value="-3", unit="mm")
	else:
		raise ValueError(f"what is {beam.shape}")
	if type(beam.energy) is Spectrum:
		savetxt(f"{run_dir}/input_spectrum.txt", stack([beam.energy.energies, beam.energy.probabilities], axis=1))
		xml.SubElement(definitions, "quantity",
		               name="BeamEnergy", type="energy", value="-1", unit="MeV")
		definitions.append(xml.Comment(f'quantity name="BeamSpectrumName" value="{beam.energy.name}"'))
	else:
		try:
			os.remove(f"{run_dir}/input_spectrum.txt")
		except FileNotFoundError:
			pass
		xml.SubElement(definitions, "quantity",
		               name="BeamEnergy", type="energy", value=f"{beam.energy}", unit="MeV")

	# specify the geometry
	for i, solid in enumerate(solids):
		xml.SubElement(solid_group, solid.kind, name=f"solid{i}",
		               lunit="cm", **{key: f"{value}" for key, value in solid.kwargs.items()})
	xml.SubElement(solid_group, "box", name="infinite_void",
	               x="100", y="100", z="100", lunit="cm")

	# fill in the remaining information
	for i, solid in enumerate(solids):
		volume = xml.SubElement(structure, "volume", name=f"solid{i}_log")
		xml.SubElement(volume, "materialref", ref=solid.material)
		xml.SubElement(volume, "solidref", ref=f"solid{i}")
	world_volume = xml.SubElement(structure, "volume", name="world_log")
	xml.SubElement(world_volume, "materialref", ref="vacuum")
	xml.SubElement(world_volume, "solidref", ref="infinite_void")
	for i, solid in enumerate(solids):
		name = f"det_phys{i}" if solid.material == detector_material else f"body{i}"
		volume_specification = xml.SubElement(world_volume, "physvol", name=name)
		xml.SubElement(volume_specification, "volumeref", ref=f"solid{i}_log")
		xml.SubElement(
			volume_specification, "position", name=f"solid{i}_pos", unit="cm",
			x=f"{solid.x_position}", y=f"{solid.y_position}", z=f"{solid.z_position}")
		if solid.x_rotation != 0 or solid.y_rotation != 0 or solid.z_rotation != 0:
			xml.SubElement(
				volume_specification, "rotation", name=f"solid{i}_rot", unit="deg",
				x=f"{solid.x_rotation}", y=f"{solid.y_rotation}", z=f"{solid.z_rotation}")

	# and then whatever this is
	xml.SubElement(setup, "world", ref="world_log")

	# write to disc
	tree = xml.ElementTree(input_deck)
	xml.indent(tree)
	tree.write(f"{run_dir}/new_input.gdml", xml_declaration=True, encoding="UTF-8")

	# check if this is the same as the last run
	try:
		same_as_it_ever_was = filecmp.cmp(f"{run_dir}/new_input.gdml", f"{run_dir}/input.gdml", shallow=False)
	except FileNotFoundError:
		same_as_it_ever_was = False
	# if not...
	if not same_as_it_ever_was:
		# overwrite previus input
		shutil.move(f"{run_dir}/new_input.gdml", f"{run_dir}/input.gdml")

		# clear previus output
		try:
			os.remove(f"{run_dir}/output.root")
		except FileNotFoundError:
			pass

		# call the executable
		print(f"Simulating {num_particles} {beam.particle_name}s...", end=" ")
		subprocess.run(["grasshopper", "input.gdml", "output.root"], cwd=run_dir, stdout=subprocess.DEVNULL)
		print(f"done!")

	# read the output
	try:
		output_data = RDataFrame("tree", f"{run_dir}/output.root")
	except FileNotFoundError:
		raise RuntimeError("Geant4 failed to run.")

	# convert mm to cm
	if output_data.Count().GetValue() > 0:
		output_data = output_data.Redefine("x_incident", "x_incident/10")
		output_data = output_data.Redefine("y_incident", "y_incident/10")
		output_data = output_data.Redefine("z_incident", "z_incident/10")

	# the VRML file adds a bunch of additional particles for some reason so please remove those now
	if debug_mode and output_data.Count().GetValue() > 1:
		event_ids = output_data.AsNumpy(["EventID"])["EventID"]
		breakpoints = nonzero(diff(event_ids) < 0)[0] + 1
		if breakpoints.size > 1:
			raise ValueError("the event IDs are all messed up; I only expected to find one place where they regress.")
		elif breakpoints.size == 0:
			pass  # it's possible that enuff tracks will be missing that we don't see this, and that's fine
		else:
			output_data = output_data.Range(int(breakpoints[0]), 0)

	return output_data


def rotation_matrix(θ):
	return array([
		[cos(θ), sin(θ)],
		[-sin(θ), cos(θ)],
	])


class Solid:
	def __init__(
			self, kind: str, material="detector",
			x_position=0., y_position=0., z_position=0.,
			x_rotation=0., y_rotation=0., z_rotation=0., **kwargs: float):
		self.kind = kind
		self.material = material
		self.x_position = x_position
		self.y_position = y_position
		self.z_position = z_position
		self.x_rotation = x_rotation
		self.y_rotation = y_rotation
		self.z_rotation = z_rotation
		self.kwargs = kwargs


class Beam:
	def __init__(
			self, particle: str, energy: float | Spectrum,
			shape: Literal["circular", "rectangular", "ambient"] = "circular",
			diameter=0.0, width=0.0, height=0.0, x=0.0, y=0.0, distance=10.0,):
		"""
		a type of radiation
		:param particle: the name of the particle
		:param energy: the energy of each particle (MeV)
		:param shape: either "circular", "rectangular", or "ambient"
		:param diameter: the diameter of the beam if circular (cm)
		:param width: the width of the beam if rectangular (cm)
		:param height: the height of the beam if rectangular (cm)
		:param x: the x-coordinate of the center of the beam
		:param y: the y-coordinate of the center of the beam
		:param distance: the z-distance of the source from the origin, or the radius of the ambient source
		"""
		self.particle_name = particle
		self.rest_mass = PARTICLE_DATA[particle]["rest_mass"]  # MeV/c²
		self.charge = PARTICLE_DATA[particle]["charge"]  # e
		self.number = reverse_lookup(PARTICLE_NAMES, particle)
		self.energy = energy
		self.diameter = diameter
		self.shape = shape
		self.width = width
		self.height = height
		self.x = x
		self.y = y
		self.distance = distance
		if shape != "circular" and diameter != 0:
			raise ValueError("you can't pass a diameter unless the source is circular")
		elif shape != "rectangular" and (width != 0 or height != 0):
			raise ValueError("you can't pass a width or height unless the source is rectangular")


class Spectrum:
	def __init__(self, name: str, energies: NDArray, probabilities: NDArray):
		if any(diff(energies) < 0):
			raise ValueError("spectrum energies must be monotonicly increasing.")
		if energies[-1] == energies[0]:
			raise ValueError("the spectrum must have some extent or it's not really normalizable")
		if any(probabilities < 0):
			raise ValueError("probability density cannot be negative")
		if not any(probabilities > 0):
			raise ValueError("this spectrum is unnormalizable")
		self.name = name
		self.energies = energies
		self.probabilities = probabilities

	def __str__(self):
		return self.name

	def truncate(self, lower_bound: float) -> tuple[Spectrum, float]:
		""" cut off the part of the spectrum below lower_bound, and return the factor by which this changes the normalization """
		if lower_bound <= self.energies[0]:
			return self, 1.0
		elif lower_bound >= self.energies[-1]:
			raise ValueError("you're trying to truncate the whole spectrum away.  that would make an unnormalizable spectrum.")
		total_sum = integrate.trapezoid(self.probabilities, self.energies)
		above_lower_bound = self.energies > lower_bound
		p_bound = interp(lower_bound, self.energies, self.probabilities)
		if p_bound == 0 and all(self.probabilities[above_lower_bound] == 0):
			raise ValueError("the specified lower bound is above the highest nonzero part of the spectrum, so the truncated spectrum would have no mass")
		new_energies = concatenate([[lower_bound], self.energies[above_lower_bound]])
		new_probabilities = concatenate([[p_bound], self.probabilities[above_lower_bound]])
		truncated_sum = integrate.trapezoid(new_probabilities, new_energies)
		new_spectrum = Spectrum(f"{self.name} above {lower_bound} MeV", new_energies, new_probabilities)
		return new_spectrum, truncated_sum/total_sum


def reverse_lookup(d, value):
	for this_key, this_value in d.items():
		if this_value == value:
			return this_key
	raise KeyError(f"{value!r} does not appear in this dictionary")



def test_simulation():
	uniform_spectrum = Spectrum("uniform", array([0., 14.]), array([1., 1.]))
	simple_box = Solid("box", x=2, y=2, z=2, x_position=1.0)
	num_particles = 10_000
	tracks = simulate(
		"silicon", [simple_box],
		Beam("proton", uniform_spectrum, diameter=2),
		num_particles=num_particles, full_output=True
	).AsNumpy([
		"EventID", "E_beam", "x_incident", "y_incident", "theta",
	])
	tracks["r_incident"] = hypot(tracks["x_incident"], tracks["y_incident"])

	incident = unique(tracks["EventID"], return_index=True)[1]
	assert isclose(len(incident), num_particles/2, atol=200)
	assert all(tracks["x_incident"][incident] >= 0)
	assert all(tracks["r_incident"][incident] <= 1. + 1e-7)
	assert all(tracks["E_beam"][incident] <= 14.)
	assert isclose(count_nonzero(tracks["E_beam"][incident] > 10.), len(incident)*2/7, atol=100)
	assert all(tracks["theta"][incident] == 0)


def test_rectangular_beam():
	simple_box = Solid("box", x=2, y=2, z=2)
	num_particles = 10_000
	tracks = simulate(
		"silicon", [simple_box],
		Beam("proton", energy=14, shape="rectangular", width=2, height=2),
		num_particles=num_particles, full_output=True)
	incident_indices = unique(tracks.AsNumpy(["EventID"])["EventID"])
	assert len(incident_indices) == num_particles


def test_spectrum():
	whole_spectrum = Spectrum(
		"test",
		array([5., 15., 20.]),
		array([1.0, 0.0, 0.0]),
	)
	truncated_spectrum, truncated_fraction = whole_spectrum.truncate(10.)
	assert isclose(truncated_fraction, 1/4)
	assert all(isclose(truncated_spectrum.energies, [10., 15., 20.]))
	assert all(isclose(truncated_spectrum.probabilities, [0.5, 0.0, 0.0]))
