"""Case definition for the gplates connector regression on a real reconstruction.

Each step drives one gtrack producer through the indicator and geotherm outputs
of its factory and writes the reduced fields to a `.dat` file. The two-rank
lithosphere step checks that the broadcast of the source cloud and the
allreduced reductions give the serial numbers.
"""

# Step name: (producer, cores). The test compares every step with the serial
# reference of its producer.
RUNS = {
    "lithosphere": ("lithosphere", 1),
    "polygon": ("polygon", 1),
    "lithosphere-np2": ("lithosphere", 2),
}

steps = {
    name: {
        "entrypoint": "gplates_connectors.py",
        "args": f"--source {source} --output {name}.dat",
        "cores": cores,
        "outputs": [f"{name}.dat"],
    }
    for name, (source, cores) in RUNS.items()
}

pytest = "local"
