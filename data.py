ELEMENT_NAMES = [
	"n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
	"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
	"Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
	"Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
	"Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
	"Bk", "Cf", "Es"
]

ELEMENT_MASSES = {
	"H": 1.008,
	"C": 12.001,
	"N": 14.007,
	"O": 15.999,
	"Na": 22.990,
	"Cl": 35.45,
	"Al": 26.982,
	"Si": 28.086,
	"Ge": 72.630,
	"Br": 79.904,
	"Y": 88.906,
	"Sn": 118.71,
	"I": 126.90,
	"La": 138.91,
	"Lu": 174.97,
	"W": 183.84,
	"Au": 196.97,
	"Bi": 208.98,
	"U": 238.03,
}

def infer_nucleus_name(key: int) -> str:
	if key//10000000 == 100:
		return f"{ELEMENT_NAMES[key//10000%1000]}{key//10%1000}{'*'*key%10}"
	else:
		raise ValueError(f"I don't think {key} is a nucleus")

PARTICLE_NAMES = {
	11: "electron",
	22: "photon",
	2112: "neutron",
	2212: "proton",
	1000010020: "deuteron",
	1000010030: "triton",
	1000020040: "alpha",
}
for Z in range(len(ELEMENT_NAMES)):
	for A in range(400):
		for I in range(10):
			key = 1000000000 + Z*10000 + A*10 + I
			if key not in PARTICLE_NAMES:
				PARTICLE_NAMES[key] = f"{ELEMENT_NAMES[Z]}{A}{'*'*I}"
for key, name in list(PARTICLE_NAMES.items()):
	PARTICLE_NAMES[-key] = "anti" + name

PARTICLE_DATA = {
	"electron": {
		"rest_mass": 0.511,
		"charge": -1,
	},
	"proton": {
		"rest_mass": 938.272,
		"charge": +1,
	},
	"deuteron": {
		"rest_mass": 1876.124,
		"charge": +1,
	},
	"neutron": {
		"rest_mass": 939.565,
		"charge": 0,
	},
	"photon": {
		"rest_mass": 0,
		"charge": 0,
	},
}

MATERIAL_DATA = {
	"NaI": {
		"density": 3.67,  # g/cm³
		"efficiency": 38_000,  # photons/MeVee
		"information_carrier": "photon",
		"background": 0,  # Bq/molecule
		"elements": {
			"Na": 1,
			"I": 1,
		}
	},
	"LaBr3": {
		"density": 5.06,  # g/cm³
		"efficiency": 63_000.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 1*.00089/(1.03e11*365.25*24*60**2),  # Bq/molecule
		"elements": {
			"La": 1,
			"Br": 3,
		},
	},
	"LaCl3": {
		"density": 3.84,  # g/cm³
		"efficiency": 49_000.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 1*.00089/(1.03e11*365.25*24*60**2),  # Bq/molecule
		"elements": {
			"La": 1,
			"Cl": 3,
		},
	},
	"BGO": {
		"density": 7.13,  # g/cm³
		"efficiency": 9_000,  # photons/MeVee
		"information_carrier": "photon",
		"background": 18*.02599/(3.701e10*365.25*24*60**2),  # Bq/molecule
		"elements": {
			"Bi": 4,
			"Ge": 3,
			"O": 12,
		}
	},
	"LYSO": {
		"density": 7.1,  # g/cm³
		"efficiency": 33_200.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 18*.02599/(3.701e10*365.25*24*60**2),  # Bq/molecule
		"elements": {
			"Lu": 18,
			"Y": 2,
			"Si": 10,
			"O": 50,
		},
	},
	"EJ-276": {
		"density": 1.096,  # g/cm³
		"efficiency": 8_600.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 0,
		"elements": {
			"C": 4906,
			"H": 4546,
		},
	},
	"EJ-276D": {
		"density": 1.099,  # g/cm³
		"efficiency": 8_600.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 0,
		"elements": {
			"C": 4944,
			"H": 4647,
		},
	},
	"EJ-100": {
		"density": 1.03,  # g/cm³
		"efficiency": 10_000.,  # photons/MeVee
		"information_carrier": "photon",
		"background": 0,
		"elements": {
			"C": 468,
			"H": 516,
		},
	},
	"PMMA": {
		"density": 1.18,  # g/cm³
		"efficiency": 100.,  # assuming that 1‰ of the electron's energy goes into 10 eV Cherenkov photons
		"information_carrier": "photon",
		"background": 0,
		"elements": {
			"C": 5,
			"H": 8,
			"O": 2,
		},
	},
	"quartz": {
		"density": 2.65,  # g/cm³
		"efficiency": 100.,  # assuming that 1‰ of the electron's energy goes into 10 eV Cherenkov photons
		"information_carrier": "photon",
		"background": 0,
		"elements": {
			"Si": 1,
			"O": 2,
		},
	},
	"silicon": {
		"density": 2.329,  # g/cm³
		"efficiency": 276_000.,  # based on the work function of silicon
		"information_carrier": "electron/hole",
		"background": 0,
		"elements": {
			"Si": 1,
		},
	},
	"aluminum": {
		"density": 2.699,  # g/cm³
		"elements": {
			"Al": 1,
		},
	},
	"tin": {
		"density": 7.310,  # g/cm³
		"elements": {
			"Sn": 1,
		},
	},
	"tungsten": {
		"density": 19.254,  # g/cm³
		"elements": {
			"W": 1,
		},
	},
	"gold": {
		"density": 19.283,  # g/cm³
		"elements": {
			"Au": 1,
		},
	},
	"uranium": {
		"density": 19.050,  # g/cm³
		"elements": {
			"U": 1,
		},
	},
}
