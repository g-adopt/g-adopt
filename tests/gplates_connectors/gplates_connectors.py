"""Evaluate the gplates factory connectors on a real plate reconstruction.

One run builds one gtrack producer on the Muller 2022 SE v1.2 reconstruction,
wraps it in a PointCloudSource, and pairs it with the indicator and geotherm
outputs of the matching factory. Both fields are evaluated through
GplatesScalarFunction at each age in TEST_AGES.

The mesh is a cubed-sphere surface mesh with degree-2 coordinates, extruded
radially into six layers of different thickness: thin layers near the surface,
where the lithosphere is, and thick layers deeper down (see LAYER_HEIGHTS).
The fields live on CG2. This is the mesh and space the gplates demos use.

Both fields read the same source, and the lithosphere producer can only step
forward in geological time, towards younger ages. The script therefore moves
to each age once and updates both fields there before it moves to the next
age.

Each row of the output file holds one field at one age: the field name, the
age, the volume integral, the top-surface integral, and the minimum and
maximum. On several ranks each rank holds part of the mesh. The integrals are
assembled over the whole mesh, and the minimum and maximum are combined across
the ranks with allreduce, so every number is the global value and is the same
for any number of ranks.

Usage:
    python3 gplates_connectors.py --source lithosphere --output lithosphere.dat
"""

import argparse
from pathlib import Path

import firedrake as fd
import h5py
import numpy as np
from mpi4py import MPI

from gadopt import ParameterLog
from gadopt.gplates import (
    GplatesScalarFunction,
    LithosphereConnectorFactory,
    PlateModelFiles,
    PointCloudSource,
    PolygonConnectorFactory,
    ensure_reconstruction,
    pyGplatesConnector,
)
from gtrack import (
    LithosphereCloudConfig,
    LithosphereCloudSource,
    PolygonIndicatorConfig,
    PolygonIndicatorSource,
)
from gtrack.config import TracerConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
GPLATES_GLOBAL = REPO_ROOT / "demos/mantle_convection/gplates_global"
GPLATES_FIELDS = REPO_ROOT / "demos/mantle_convection/gplates_fields"
CONTINENTAL_DATA = GPLATES_FIELDS / "continental_lithospheric_thickness_mesh.h5"
CRATON_SHAPEFILE = GPLATES_FIELDS / "Craton_Boundaries_Inferred.shp"

# Oldest age, in Ma, that this case reconstructs, and the cloud sizes of the
# producers. The plate model itself reaches 1 Ga.
OLDEST_AGE = 120
LITH_TRACKER_POINT_COUNT = 2000
POLYGON_BACKGROUND_POINT_COUNT = 3000
POLYGON_SCALAR_INPUT_POINT_COUNT = 3000

# Ages, in Ma, at which both fields are evaluated and written out.
TEST_AGES = (100, 50, 0)

# Radial layer heights, from the core-mantle boundary (radius 1.208) to the
# surface (radius 2.208). The mesh is non-dimensional: the mantle depth of
# 2890 km is one unit (MeshConfig.depth_scale), so a depth in km divided by
# 2890 gives mesh units. A lithosphere 100 km thick has its base 0.035 units
# below the surface.
#
# The layers are thin near the surface so that several nodes fall inside the
# lithosphere. With the CG2 node in the middle of each layer, the nodes from
# the surface down sit at 0, 14, 29, 58, 87, 145, 202, 318, 434, 795, 1156,
# 2023 and 2890 km depth. The base of the lithosphere, from 0 km at a ridge to
# about 200 km under a craton, falls between these nodes and moves as the
# plates move, so the integrals change with age. With four uniform layers of
# 0.25 units, the first node below the surface would be 361 km deep: the
# indicator would be 1 at the surface and 0 at every node below it at every
# age, and the test could not detect a change in the reconstruction.
LAYER_HEIGHTS = (0.60, 0.25, 0.08, 0.04, 0.02, 0.01)


def half_space_cooling(age_myr):
    """Return the oceanic lithosphere thickness in km for a seafloor age in Myr."""
    # 3.15576e13 s in one million Julian years.
    age_sec = np.maximum(age_myr, 0.0) * 3.15576e13
    return np.minimum(2.32 * np.sqrt(1e-6 * age_sec) / 1e3, 150.0)


def load_continental_data():
    """Return the present-day continental thickness as (lat, lon) points and values."""
    if not CONTINENTAL_DATA.exists():
        raise FileNotFoundError(
            f"Continental thickness data missing at {CONTINENTAL_DATA}. Download "
            "https://data.gadopt.org/demos/continental_lithospheric_thickness_mesh.h5 there."
        )
    with h5py.File(CONTINENTAL_DATA, "r") as f:
        lonlat = f["lonlat"][:]
        values = f["values"][:]
    return np.column_stack([lonlat[:, 1], lonlat[:, 0]]), values


def make_mesh():
    """Return the extruded mesh: 386 CG2 nodes on each of 13 levels, 5018 in all."""
    mesh2d = fd.CubedSphereMesh(radius=1.208, refinement_level=2, degree=2)
    mesh = fd.ExtrudedMesh(
        mesh2d,
        layers=len(LAYER_HEIGHTS),
        layer_height=np.array(LAYER_HEIGHTS, dtype=float),
        extrusion_type="radial",
    )
    mesh.cartesian = False
    return mesh


def make_producer(source, plate_model, plate_files):
    """Return the gtrack producer for one source name."""
    if source == "lithosphere":
        return LithosphereCloudSource(
            rotation_files=plate_model.rotation_filenames,
            topology_files=plate_model.topology_filenames,
            continental_polygons=plate_files.continental_polygons,
            static_polygons=plate_files.static_polygons,
            continental_data=load_continental_data(),
            oceanic_thickness_from_age=half_space_cooling,
            plate_model_max_age_ma=OLDEST_AGE,
            config=LithosphereCloudConfig(
                tracer=TracerConfig(tracker_point_count=LITH_TRACKER_POINT_COUNT),
            ),
        )
    if not CRATON_SHAPEFILE.exists():
        raise FileNotFoundError(
            f"Craton shapefile missing at {CRATON_SHAPEFILE}. Download the .shp, "
            ".shx, .dbf and .prj parts of Craton_Boundaries_Inferred from "
            "https://data.gadopt.org/demos/ there."
        )
    return PolygonIndicatorSource(
        rotation_files=plate_model.rotation_filenames,
        topology_files=plate_model.topology_filenames,
        polygons=str(CRATON_SHAPEFILE),
        static_polygons=plate_files.static_polygons,
        # A scalar thickness, so scalar_input_point_count sets the number of
        # seed points inside the polygons.
        thickness_data=200.0,
        config=PolygonIndicatorConfig(
            background_point_count=POLYGON_BACKGROUND_POINT_COUNT,
            scalar_input_point_count=POLYGON_SCALAR_INPUT_POINT_COUNT,
        ),
    )


def reduce(f):
    """Return the volume and surface integrals and the global extrema of ``f``."""
    comm = f.function_space().mesh().comm
    owned = f.dat.data_ro
    return (
        fd.assemble(f * fd.dx),
        fd.assemble(f * fd.ds_t),
        comm.allreduce(owned.min(initial=np.inf), op=MPI.MIN),
        comm.allreduce(owned.max(initial=-np.inf), op=MPI.MAX),
    )


def run(source, mesh):
    """Walk both fields of one source through TEST_AGES on ``mesh``.

    Returns:
      Rows of (field name, age, volume, surface, minimum, maximum).
    """
    files = ensure_reconstruction("Muller 2022 SE v1.2", GPLATES_GLOBAL)

    plate_model = pyGplatesConnector(
        rotation_filenames=files["rotation_filenames"],
        topology_filenames=files["topology_filenames"],
        oldest_age=OLDEST_AGE,
    )
    plate_files = PlateModelFiles(
        continental_polygons=files.get("continental_polygons"),
        static_polygons=files.get("static_polygons"),
    )

    factory_class = {
        "lithosphere": LithosphereConnectorFactory,
        "polygon": PolygonConnectorFactory,
    }[source]
    factory = factory_class()
    factory.source = PointCloudSource(
        make_producer(source, plate_model, plate_files), plate_model
    )
    factory.create_indicator_output()
    factory.create_geotherm_output()

    Q = fd.FunctionSpace(mesh, "CG", 2)
    fields = {
        "indicator": GplatesScalarFunction(Q, indicator_connector=factory.indicator),
        "geotherm": GplatesScalarFunction(Q, indicator_connector=factory.geotherm),
    }

    rows = []
    for age in TEST_AGES:
        ndtime = plate_model.age2ndtime(float(age))
        for name, field in fields.items():
            field.update_plate_reconstruction(ndtime)
            rows.append((name, age, *reduce(field)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["lithosphere", "polygon"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    mesh = make_mesh()
    plog = ParameterLog(args.output, mesh)
    plog.log_str("field age volume surface min max")
    for name, age, *values in run(args.source, mesh):
        plog.log_str(f"{name} {age} " + " ".join(f"{v:.12e}" for v in values))
    plog.close()
