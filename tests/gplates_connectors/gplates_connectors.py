"""Evaluate the gplates factory connectors on a real plate reconstruction.

One run builds one gtrack producer on the Muller 2022 SE v1.2 reconstruction,
wraps it in a PointCloudSource, and pairs it with the indicator and geotherm
outputs of the matching factory. Both fields are evaluated through
GplatesScalarFunction on a small radially graded extruded mesh at each age in
TEST_AGES. The two fields advance in lockstep, because the lithosphere producer
walks forward in geological time and cannot return to an age it has passed.

Each row of the output file holds one field at one age: the field name, the
age, the volume integral, the top-surface integral, and the global minimum and
maximum. All four numbers are reduced over the communicator, so they do not
depend on the mesh partition.

Usage:
    python3 gplates_connectors.py --source lithosphere --output lithosphere.dat
"""

import argparse
from pathlib import Path

import firedrake as fd
import h5py
import numpy as np
from mpi4py import MPI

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

# Ages, in Ma, at which the fields are reduced.
TEST_AGES = (100, 50, 0)

# Radial layer heights, from the core-mantle boundary to the surface, in mesh
# units that sum to 1.
#
# The indicators are one-sided steps whose base follows a lithosphere about
# 100 km thick, which is 0.035 in mesh units. With four uniform layers of 0.25
# no node falls inside the lithosphere: the field is exactly 1 at the surface
# node and exactly 0 at the next node down at every age, and the integrals do
# not change with the reconstruction. These heights put nodes at about 0, 29,
# 87 and 202 km depth, around the base, so the integrals change with age.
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
    """Return the radially graded extruded mesh, about 2700 CG1 nodes."""
    mesh2d = fd.IcosahedralSphereMesh(radius=1.208, refinement_level=2, degree=1)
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


def run(source):
    """Walk both fields of one source through TEST_AGES.

    Returns:
      Rows of (field name, age, volume, surface, minimum, maximum).
    """
    # One rank downloads the reconstruction, so two ranks never extract it into
    # the same directory at once.
    files = None
    if MPI.COMM_WORLD.rank == 0:
        files = ensure_reconstruction("Muller 2022 SE v1.2", GPLATES_GLOBAL)
    files = MPI.COMM_WORLD.bcast(files, root=0)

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

    Q = fd.FunctionSpace(make_mesh(), "CG", 1)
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


def write(rows, path):
    """Write the rows as whitespace-separated columns under a header line."""
    with open(path, "w") as f:
        f.write("field age volume surface min max\n")
        for name, age, *values in rows:
            f.write(f"{name} {age} " + " ".join(f"{v:.12e}" for v in values) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["lithosphere", "polygon"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = run(args.source)
    if MPI.COMM_WORLD.rank == 0:
        write(rows, args.output)
