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
    "mantle": 3.3e3,
    "weak layer": 3.3e3,
    "upper crust": 3.3e3,
    "lower crust": 3.3e3,
    "lithosphere": 3.3e3,
}
if free_surface:
    rho_water = 1e3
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
        BFS = buoyancy_number(rho["mantle"] - rho_water)
else:
    delta_rho = {material: rho[material] - rho["mantle"] for material in materials}

# Temporal parameters
time_scale = reference_time if dimensionless else 1.0
myr_to_seconds = mega * year / time_scale
time_end = 50.0 * myr_to_seconds
time_step = 1e11 / time_scale

# Rheology
plastic_deformation = True
# Partition of the strain rate between the mechanisms of a phase, inside the viscosity
# expression. "symbolic" relaxes it with a fixed number of sweeps, "newton" solves the
# stress the mechanisms share, which reaches every node in a handful of iterations
partition = "newton"
partition_sweeps = 10  # Sweeps the "symbolic" formulation relaxes the partition over
partition_tolerance = 1e-5  # Change of the log stress that settles a node
partition_iterations = 8  # Newton iterations the "newton" formulation unrolls
# Warm-up of the initial solves, which start from a velocity of zero where the creep
# laws hold the viscosity at its cap. The first solve takes `reference_viscosity` and
# the ones that follow take the viscosity the previous iterate implies, which leaves
# each of them linear in the iterate, and the Newton solve then starts from the flow
# they leave
picard_iterations = 8  # Lagged iterations to run at most, 0 to skip the warm-up
picard_tolerance = 5e-2  # Relative change of the velocity that ends the iterations
eta_bounds = {
    "minimum": {
        "mantle": 1e18,
        "weak layer": 1e18,
        "upper crust": 1e18,
        "lower crust": 1e18,
        "lithosphere": 1e18,
    },
    "maximum": {
        "mantle": 1e25,
        "weak layer": 1e25,
        "upper crust": 1e25,
        "lower crust": 1e25,
        "lithosphere": 1e25,
    },
}
plastic_deformation_params = {
    "mantle": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.25},
    "weak layer": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.015},
    "upper crust": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.25},
    "lower crust": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.25},
    "lithosphere": {"surf_strength": 2e6, "max_strength": 1e10, "friction_coeff": 0.25},
}
viscous_creep_params = {
    "upper": {
        "mantle": {
            "diffusion": {
                "prefactor": 1.5e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 1.5e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-145,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "weak layer": {
            "diffusion": {
                "prefactor": 1.5e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 1.5e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-145,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "upper crust": {
            "diffusion": {
                "prefactor": 1.5e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 1.5e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-145,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "lower crust": {
            "diffusion": {
                "prefactor": 1.5e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 1.5e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-145,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
        "lithosphere": {
            "diffusion": {
                "prefactor": 1.5e-11,
                "n": 1.0,
                "act_nrg": 3e5,
                "act_vol": 4e-6,
            },
            "dislocation": {
                "prefactor": 1.5e-17,
                "n": 3.5,
                "act_nrg": 5.4e5,
                "act_vol": 1.2e-5,
            },
            "Peierls": {
                "prefactor": 1e-145,
                "n": 20.0,
                "act_nrg": 5.4e5,
                "act_vol": 1e-5,
            },
        },
    },
    "lower": {
        "mantle": {
            "diffusion": {
                "prefactor": 3.3e-17,
                "n": 1.0,
                "act_nrg": 2e5,
                "act_vol": 1.5e-6,
            }
        },
        "weak layer": {
            "diffusion": {
                "prefactor": 3.3e-17,
                "n": 1.0,
                "act_nrg": 2e5,
                "act_vol": 1.5e-6,
            }
        },
        "upper crust": {
            "diffusion": {
                "prefactor": 3.3e-17,
                "n": 1.0,
                "act_nrg": 2e5,
                "act_vol": 1.5e-6,
            }
        },
        "lower crust": {
            "diffusion": {
                "prefactor": 3.3e-17,
                "n": 1.0,
                "act_nrg": 2e5,
                "act_vol": 1.5e-6,
            }
        },
        "lithosphere": {
            "diffusion": {
                "prefactor": 3.3e-17,
                "n": 1.0,
                "act_nrg": 2e5,
                "act_vol": 1.5e-6,
            }
        },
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

# Fields whose values are categories rather than quantities. Interpolated into a
# continuous space, two neighbouring tags average at the vertex they share and read as a
# third, which names a mechanism that governs neither cell, and interpolated from a
# discontinuous space of degree one into the higher-degree space the output states them
# in, a tag runs outside the range of the tags beside it. Each of these takes the
# discontinuous space of degree zero instead, where a cell holds its own tag alone and
# that tag is the one the output states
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
overriding_plate = "ocean"
age_plate = 100.0 * myr_to_seconds
age_overriding = 20.0 * myr_to_seconds
layer_depths = {
    "upper crust": 2.5e4 / distance_scale,
    "lower crust": 4e4 / distance_scale,
    "lithosphere": 1.5e5 / distance_scale,
}
# The phases carrying radiogenic heating, that is the crust, as opposed to the
# lithosphere beneath it
crustal_phases = tuple(phase for phase in layer_depths if "crust" in phase)
d = 9e3
rho_H0 = 0.0  # 6e-6
trench_coords = (domain_dims[0] / 2.0, domain_dims[1])
weak_layer_thickness = 6e3 / distance_scale
ann_outer_radius = 2.5e5 / distance_scale
ann_centre = (trench_coords[0], trench_coords[1] - ann_outer_radius)
slab_tip_angle = np.deg2rad(77.0)
smoothing_wavelength = 2.0 * metric_parameters["dm_plex_metric"]["h_min"]
