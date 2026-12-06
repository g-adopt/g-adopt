"""Tests of the standard-library and numpy parts of ``lateral_error.py``."""

import numpy as np
import pytest

from lateral_error import coordinate_permutation


def grid(n=5):
    x, z = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    return np.column_stack([x.ravel(), z.ravel()])


def test_permutation_maps_values():
    target = grid()
    perm = np.random.default_rng(0).permutation(len(target))
    source = target[perm]
    values = np.arange(len(target), dtype=float)
    index = coordinate_permutation(source, target)
    assert np.array_equal(source[index], target)
    # A field given on the source numbering lands on the right target nodes.
    field_on_source = values[perm]
    assert np.array_equal(field_on_source[index], values)


def test_identity():
    target = grid()
    assert np.array_equal(coordinate_permutation(target, target), np.arange(len(target)))


def test_refuses_other_meshes():
    with pytest.raises(ValueError):
        coordinate_permutation(grid(5), grid(5) + 1e-6)
    with pytest.raises(ValueError):
        coordinate_permutation(grid(5), grid(4))
