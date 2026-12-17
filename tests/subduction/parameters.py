from functools import partial

import firedrake as fd
import numpy as np
from scipy.constants import g, mega, year, zero_Celsius
from ufl.core.operator import Operator


def buoyancy_number(density_contrast: float) -> float:
    """Expresses a density contrast as a fraction of the thermal buoyancy.

    Args:
      density_contrast:
        The density difference with the mantle, in kg/m3

    Returns:
      The contrast scaled by the mantle density, the thermal expansion coefficient, and
      the temperature drop across the domain, that is the buoyancy it exerts relative to
      the thermal one
    """
    return density_contrast / rho["mantle"] / alpha / (T_pot - T_surf)


def heat_production(
    depth: float | fd.Function | Operator,
) -> float | fd.Function | Operator:
    """Volumetric radiogenic heat production of the continental crust, in W/m3.

    Decays exponentially with depth over the length `d`, from `rho_H0` at the surface.
    Keeping the production inside the crust is the responsibility of the caller.

    Args:
      depth:
        The depth below the surface, in the units of `domain_dims`

    Returns:
      The heat production at that depth
    """
    return rho_H0 * fd.exp(-depth * distance_scale / d)


def temperature_scaling(
    temperature: float | fd.Function | Operator, dimensional: bool = True
) -> float | fd.Function | Operator:
    """Converts temperatures to and from the units the model integrates.

    A dimensionless model works with the fraction of `T_pot - T_surf` above `T_surf`.
    `dimensional` states which way the conversion goes, and is ignored when the model is
    itself dimensional, the two units then coinciding.

    Args:
      temperature:
        The temperature to convert
      dimensional:
        Whether `temperature` is dimensional, and therefore to be normalised, the
        alternative being a dimensionless temperature to render dimensional

    Returns:
      The converted temperature
    """
    if dimensional and dimensionless:
        return (temperature - T_surf) / (T_pot - T_surf)
    elif not dimensionless:
        return temperature
    else:
        return temperature * (T_pot - T_surf) + T_surf


# Switches
dimensionless = True
free_surface = True
mesh_generation = "gmsh"

# Spatial parameters
domain_height = 2.9e6
domain_aspect_ratio = 8.0 / 2.9
distance_scale = domain_height if dimensionless else 1.0
domain_dims = (
    domain_aspect_ratio * domain_height / distance_scale,
    domain_height / distance_scale,
)
depth_lower_mantle = 6.6e5 / distance_scale

# Mesh parameters (Firedrake)
mesh_elements = (400, 150)
# Mesh parameters (Gmsh)
mesh_layers = {
    "thickness": [x / distance_scale for x in [2.24e6, 5.8e5, 8e4]],
    "vertical_resolution": [x / distance_scale for x in [8e4, 2e4, 8e3]],
    "horizontal_resolution": 1.5e4 / distance_scale,
}

# Material phases
materials = (
    "mantle",
    "weak layer",
    "upper crust",
    "lower crust",
    "lithosphere",
)

# Physical parameters
rho = {
    "mantle": 3.37e3,
    "weak layer": 3.3e3,
    "upper crust": 2.8e3,
    "lower crust": 3e3,
    "lithosphere": 3.34e3,
}
if free_surface:
    rho_water = 1e3
    rho_air = 0.0
    # The density of the medium above the free surface, per phase: the surface feels
    # whatever stands over it, so a phase states the water it sits under or the air it
    # stands in. The ocean covers the plates and the continent stands in air, while a
    # phase that never reaches the surface states either one, since no point of the
    # surface reads it. Stating `rho_water` for every phase states one exterior density,
    # which is what a single contrast for the whole surface states
    outside_density = {
        "mantle": rho_water,
        "weak layer": rho_water,
        "upper crust": rho_air,
        "lower crust": rho_air,
        "lithosphere": rho_air,
    }
alpha = 3e-5
kappa = 6e-7
cp = 1.2e3
T_surf = zero_Celsius
T_pot = T_surf + 1.35e3
adiab_grad = alpha * g * T_pot / cp
# Thermal conductivity of the mantle, in W/m/K, taken from the diffusivity the energy
# equation integrates, so that conduction, the geotherm, and the radiogenic heating
# describe the same material. One value stands for every phase, the crust being thin.
k = rho["mantle"] * cp * kappa

# Non-dimensional scales
reference_viscosity = 1e22
reference_time = domain_height**2 / kappa
scales = {
    "Deformation mechanism": 1.0,
    "Density": rho["mantle"],
    "Deviatoric stress (second invariant)": reference_viscosity / reference_time,
    "Free surface": domain_height,
    **{f"Level set ({material})": 1.0 for material in materials[1:]},
    "Pressure": reference_viscosity / reference_time,
    "Rayleigh number (compositional)": 1.0,
    "Radiogenic heating": k * (T_pot - T_surf) / domain_height**2,
    "Strain-rate (second invariant)": 1.0 / reference_time,
    "Temperature": partial(temperature_scaling, dimensional=False),
    "Velocity": domain_height / reference_time,
    "Viscosity": reference_viscosity,
}
if not dimensionless:  # The fields are dimensional, so the output requires no scaling
    scales = dict.fromkeys(scales, 1.0)

# Non-dimensional numbers
viscosity_scale = reference_viscosity if dimensionless else 1.0
if dimensionless:
    Ra = (rho["mantle"] * alpha * (T_pot - T_surf) * g * domain_height**3) / (
        reference_viscosity * kappa
    )
    B = {
        material: buoyancy_number(rho[material] - rho["mantle"])
        for material in materials
    }

    if free_surface:
        BFS = {
            material: buoyancy_number(rho["mantle"] - outside_density[material])
            for material in materials
        }
else:
    delta_rho = {material: rho[material] - rho["mantle"] for material in materials}
    if free_surface:
        delta_rho_fs = {
            material: rho["mantle"] - outside_density[material]
            for material in materials
        }

# Temporal parameters
time_scale = reference_time if dimensionless else 1.0
myr_to_seconds = mega * year / time_scale
time_end = 50.0 * myr_to_seconds
time_step = 1e11 / time_scale

# Rheology
plastic_deformation = True
# Partition of the strain rate between the mechanisms of a phase, inside the viscosity
# expression: the stress the mechanisms share, which a Newton solve reaches at every
# node in a handful of iterations
partition_tolerance = 1e-5  # Change of the log stress that settles a node
partition_iterations = 8  # Newton iterations the partition unrolls
# Whether every step states the share of the domain a partition left unsettled. The
# tolerance settles a node and the budget stops the iteration regardless, so a node the
# budget exhausts carries the viscosity of the iterate it reached: this states how much
# of the domain such a node covers, and logs nothing where every node settles
partition_check = True
# Warm-up of the initial solves, which start from a velocity of zero where the creep
# laws hold the viscosity at its cap. The first solve takes `reference_viscosity` and
# the ones that follow take the viscosity the previous iterate implies, which leaves
# each of them linear in the iterate, and the Newton solve then starts from the flow
# they leave
picard_iterations = 20  # Lagged iterations to run at most, 0 to skip the warm-up
picard_tolerance = 1e-2  # Relative change of the velocity that ends the iterations
# The bounds the viscosity is clipped to, in Pa s, which keep the solves off the
# degenerate viscosities the creep laws reach far outside their calibration. One pair
# serves every phase and is stated once: a bound stated as a number applies to all of
# them, and the level sets do not enter it. A bound stated per phase is blended over the
# phases instead, and then has to state one for every phase, which `material_properties`
# checks
eta_bounds = {"minimum": 1e18, "maximum": 1e25}
# The friction law of each phase. Yielding is confined to the top few hundred
# kilometres, the yield strength growing with pressure while the deviatoric stress falls
# away, so the phases need no lower-mantle entry: a law there would state a strength the
# criterion never reaches, while yielding, wherever it happens, reads the law of the
# phase that yields
plastic_deformation_params = {
    "mantle": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.25},
    "weak layer": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.015},
    "upper crust": {"surf_strength": 2e7, "max_strength": 1e10, "friction_coeff": 0.1},
    "lower crust": {"surf_strength": 2e7, "max_strength": 1e10, "friction_coeff": 0.1},
    "lithosphere": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.15},
}
viscous_creep_params = {
    "upper": {
        "mantle": {
            "diffusion": {
                "prefactor": 2e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 2e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-143,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "weak layer": {
            "diffusion": {
                "prefactor": 2e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 2e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-143,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "upper crust": {
            "dislocation": {
                "prefactor": 9e-28,
                "n": 4.0,
                "act_nrg": 2.2e5,
                "act_vol": 0.0,
            }
        },
        "lower crust": {
            "dislocation": {
                "prefactor": 3e-22,
                "n": 4.7,
                "act_nrg": 4.9e5,
                "act_vol": 0.0,
            }
        },
        "lithosphere": {
            "diffusion": {
                "prefactor": 2e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 2e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-143,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
    },
    # The lower mantle creeps by one set of laws whatever the phase, so they are stated
    # once, keyed by mechanism rather than by material: `rheology` reads a mantle keyed
    # that way as the laws of every material, evaluates them once, and the level sets do
    # not enter them. A mantle keyed by material, as the upper one is, states the
    # laws of each phase and has to state one for every phase, while a mantle that
    # mixes the two ways is rejected rather than read as either
    "lower": {
        "diffusion": {"prefactor": 4e-17, "n": 1.0, "act_nrg": 2e5, "act_vol": 1.5e-6}
    },
}
def_mech_tags = {
    "diffusion": 0,
    "dislocation": 1,
    "Peierls": 2,
    "plastic": 3,
    "minimum": 4,
    "maximum": 5,
}

# Fields whose values are categories rather than quantities. The output states its
# triangles at the degree of the highest field in the file, the velocity being of degree
# two, so a continuous tag is read between its vertices, where the tags either side of
# it interpolate into one that names no mechanism. Each of these takes the discontinuous
# space of degree zero instead, where a cell holds one tag and every point the output
# states it at carries that tag
discrete_fields = ("Deformation mechanism",)

# Adaptivity
initial_adapt_loops = 3
adapt_calls = 3
metric_parameters = {  # For further information: `set_parameters` in animate/metric.py
    "dm_plex_metric": {
        "target_complexity": 200_000,  # Metric complexity, analogous to cell count
        "h_min": 2e3 / distance_scale,  # Minimum metric magnitude (i.e. cell size)
        "h_max": 5e5 / distance_scale,  # Maximum metric magnitude (i.e. cell size)
        "a_max": 5.0,  # Maximum metric anisotropy (cell aspect ratio)
        "p": np.inf,  # Metric normalisation order
        "gradation_factor": 1.5,  # Maximum variation in length between adjacent edges
    }
}
metric_fields = {
    **{
        f"Level set ({material})": {"scale": 1.0, "log": False}
        for material in materials[1:]
    },
    "Strain-rate (second invariant)": {"scale": 1.0, "log": True},
    "Temperature": {"scale": 1.0, "log": False},
    "Velocity": {"scale": [1.0, 1.0], "log": [False, False]},
    "Viscosity": {"scale": 1.0, "log": False},
}

# Solvers
# MUMPS settings that keep its root node sequential, off ScaLAPACK, whose MKL BLACS
# crashes against OpenMPI 4.0.7 here, and its analysis sequential as well. Each solver
# reads them under its own options prefix, so every MUMPS solver needs them
mumps_options = {"mat_mumps_icntl_13": 1, "mat_mumps_icntl_28": 1}

# Time loop
subcycles = 1
# Time steps a block states before the mesh is adapted, which is also the span the
# remesh report of `adaptive_subduction_debug` closes
iterations = 16
# The equation the level sets reinitialise with, the gradient it reads, and the number
# of advection steps between two reinitialisations: `parameswaran` integrates Eq. 17 of
# Parameswaran and Mandal (2023) as a reaction, `scls_dg` the flux of Eqs 19 and 21 of
# Shervani-Tabar and Vasilyev (2018), one conservation law across the cell faces whose
# pseudo-time step follows the interface thickness, and which extruded meshes cannot
# take; `projected` reads the gradient projected onto continuous elements at every
# pseudo-step, `local` the gradient of the cell the level set lives in, which needs no
# solve
reinitialisation = {
    "formulation": "parameswaran",
    "gradient": "projected",
    "frequency": 3,
}
checkpoint_frequency = 2.0 * myr_to_seconds
output_frequency = 0.4 * myr_to_seconds
# Span of the top boundary the surface velocity is differenced over to locate the
# trench: the plate boundary converges over tens of kilometres, while neighbouring
# vertices sit a few apart, so their difference states the discretisation rather
# than the flow
trench_span = 5e4 / distance_scale

# Restart checkpoint to resume from, or None to start from the initial condition. A
# checkpoint carries its mesh, its solutions, and the state a restart resumes from,
# since `AdaptiveSimulation.write_checkpoint` records the model time, the time step, and
# the time loop iteration in attributes of the file. One written before it did cannot
# resume a run. The checkpoint must sit outside `checkpoints`, which a run recreates,
# hence the `restart` directory of the example below
restart = None  # e.g. "restart/checkpoint_5.h5"

# Field initialisation
overriding_plate = "continent"
age_plate = 100.0 * myr_to_seconds
age_overriding = 20.0 * myr_to_seconds
# Distance between the right boundary and the end of the overriding-plate phases, that
# is the crust and the lithosphere of `layer_depths`: they span the trench to
# `domain_dims[0] - overriding_plate_margin`, and the background phase fills the strip
# beyond. Zero extends them to the right boundary
overriding_plate_margin = 0.0 / distance_scale
# Width over which the continental geotherm passes to the ocean at the edge of the
# overriding plate, which ends `overriding_plate_margin` short of the right boundary and
# which the background phase fills beyond. The ocean that takes over there is a plate of
# `age_overriding`, which states `T_surf` at the surface and `T_pot` at the base of the
# lithosphere as the geotherm does, so the passage vanishes at both ends and states its
# contrast across the middle of the lithosphere alone, where the plate's own cooling
# runs up to half the temperature range hotter than the geotherm. That contrast is
# stated over this width rather than across the cell either side of the edge, which the
# `smoothing_wavelength` of 4 km the initial temperature is smoothed over cannot
# resolve. The geotherm holds to this width of the edge and reaches the ocean at it,
# over 25 cells at `h_min`. A margin of zero leaves no edge inside the domain and no
# taper, and the width must fit inside the continent, that is between the trench and the
# edge
overriding_plate_taper_width = 5e4 / distance_scale  # 50 km
layer_depths = {
    "upper crust": 2.5e4 / distance_scale,
    "lower crust": 4e4 / distance_scale,
    "lithosphere": 1.5e5 / distance_scale,
}
# The phases carrying radiogenic heating, that is the crust, as opposed to the
# lithosphere beneath it
crustal_phases = tuple(phase for phase in layer_depths if "crust" in phase)
# The heat production of the crust at the surface, in W/m3, and the length it decays
# over with depth. The energy equation reads it through `heat_production`, which leaves
# the phases that carry it to the caller
d = 9e3
rho_H0 = 6e-6
trench_coords = (domain_dims[0] / 2.0, domain_dims[1])
weak_layer_thickness = 6e3 / distance_scale
ann_outer_radius = 2.5e5 / distance_scale
ann_centre = (trench_coords[0], trench_coords[1] - ann_outer_radius)
slab_tip_angle = np.deg2rad(90.0)
smoothing_wavelength = 2.0 * metric_parameters["dm_plex_metric"]["h_min"]
