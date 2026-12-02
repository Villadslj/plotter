import numpy as np
import pytest

from openmc_plotter import render3d as rd
from openmc_plotter import voxels


def cells_and_materials(x, y, z):
    """Cell and material IDs of a small model, -2 outside of it

    Cell 1 (material 10) fills x < 0, y < 0, cell 2 (void) fills y > 0 and
    cell 3 (material 10) fills x > 0, y < 0, z > 0.
    """
    x, y, z = np.broadcast_arrays(x, y, z)
    cell = np.full(x.shape, -2)
    material = np.full(x.shape, -2)
    for c, m, inside in ((1, 10, (x < 0) & (y < 0)), (2, -1, y > 0),
                         (3, 10, (x > 0) & (y < 0) & (z > 0))):
        cell[inside] = c
        material[inside] = m
    return cell, material


def slice_plot(origin, width, pixels, ids=cells_and_materials):
    """Image of a slice plot in the xy-plane, row 0 at the top"""
    nx, ny = pixels
    x = origin[0] - width[0] / 2 + (np.arange(nx) + 0.5) * width[0] / nx
    y = origin[1] + width[1] / 2 - (np.arange(ny) + 0.5) * width[1] / ny
    cell, material = ids(x[None, :], y[:, None], origin[2])
    data = np.zeros((ny, nx, 3), dtype=np.int32)
    data[..., 0] = cell
    data[..., 2] = material
    return data


class SliceDataLib:
    def __init__(self, ids=cells_and_materials):
        self.ids = ids

    def slice_data(self, origin, width, basis, pixels, include_properties):
        assert basis == 'xy' and not include_properties
        return slice_plot(origin, width, pixels, self.ids), None


class IdMapLib:
    def id_map(self, view):
        assert view.basis == 'xy'
        return slice_plot(view.origin, (view.width, view.height),
                          (view.h_res, view.v_res))


def voxel_centers(grid):
    nx, ny, nz = grid.shape
    size = grid.voxel_size
    axes = [grid.lower_left[i] + (np.arange(n) + 0.5) * size[i]
            for i, n in enumerate((nx, ny, nz))]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
    return x, y, z


def test_grid_shape_keeps_voxels_close_to_cubes():
    assert voxels.grid_shape((-2, -1, -1), (2, 1, 1), 4) == (4, 2, 2)
    assert voxels.grid_shape((0, 0, 0), (100, 1, 0), 10) == (10, 1, 1)
    assert voxels.grid_shape((0, 0, 0), (0, 0, 0), 10) == (1, 1, 1)
    assert voxels.estimate_bytes((-1, -1, -1), (1, 1, 1), 128) == \
        2 * 128 ** 3


@pytest.mark.parametrize('lib', [SliceDataLib(), IdMapLib()])
def test_voxelize_samples_voxel_centers(lib):
    progress = []
    grid = voxels.voxelize((-2, -1, -1), (2, 1, 1), 8, lib=lib,
                           progress=lambda *args: progress.append(args),
                           key=('model', 8))
    assert grid.shape == (8, 4, 4)
    assert grid.data.shape == (4, 4, 8) and grid.data.dtype == np.uint16
    assert grid.key == ('model', 8)
    assert progress == [(k, 4) for k in range(1, 5)]

    cell, material = cells_and_materials(*voxel_centers(grid))
    np.testing.assert_array_equal(grid.pairs[grid.data, 0], cell)
    np.testing.assert_array_equal(grid.pairs[grid.data, 1], material)
    # Points outside of the geometry are empty
    assert np.all((grid.data == voxels.EMPTY) == (cell == -2))
    assert sorted(map(tuple, grid.pairs[1:].tolist())) == \
        [(1, 10), (2, -1), (3, 10)]

    assert grid.domain_at((-1.5, -0.5, 0.1), 'cell') == 1
    assert grid.domain_at((1.5, 0.5, 0.1), 'material') == -1
    assert grid.domain_at((1.5, -0.5, -0.5), 'cell') is None
    assert grid.domain_at((5.0, 0.0, 0.0), 'cell') is None


def test_voxelize_can_be_cancelled():
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(voxels.VoxelizeCancelled):
        voxels.voxelize((-2, -1, -1), (2, 1, 1), 8, lib=SliceDataLib(),
                        cancelled=cancelled)
    with pytest.raises(ValueError):
        voxels.voxelize((-np.inf, -1, -1), (2, 1, 1), 8, lib=SliceDataLib())


def test_voxelize_widens_indices_for_many_domains():
    def unique_cells(x, y, z):
        x, y = np.broadcast_arrays(x, y)
        cell = (np.floor(x).astype(int) + 300 * np.floor(y).astype(int))
        return cell, cell + 7

    grid = voxels.voxelize((0, 0, 0), (300, 300, 1), 300,
                           lib=SliceDataLib(unique_cells))
    assert grid.shape == (300, 300, 1)
    assert grid.data.dtype == np.uint32
    assert len(grid.pairs) == 300 * 300 + 1
    expected = np.arange(300)[None, :] + 300 * np.arange(300)[:, None]
    np.testing.assert_array_equal(grid.pairs[grid.data[0], 0], expected)
    np.testing.assert_array_equal(grid.pairs[grid.data[0], 1], expected + 7)


def test_domain_tables_for_cells_and_materials():
    pairs = np.array([[-2, -2], [1, 10], [2, -1], [3, 10]])
    styles = {1: ((255, 0, 0), 1.0), 3: ((0, 0, 255), 0.5),
              10: ((1, 2, 3), 0.25)}

    cells = voxels.domain_tables(pairs, 'cell', styles)
    np.testing.assert_array_equal(cells.domain_index, [0, 1, 2, 3])
    np.testing.assert_array_equal(cells.domain_ids, [rd.MISS_ID, 1, 2, 3])
    np.testing.assert_allclose(cells.colors, [
        [0, 0, 0, 0], [255, 0, 0, 1.0], [*voxels.DEFAULT_COLOR, 1.0],
        [0, 0, 255, 0.5]])

    # Void and points outside of the geometry are not drawn
    materials = voxels.domain_tables(pairs, 'material', styles)
    np.testing.assert_array_equal(materials.domain_index, [0, 1, 0, 1])
    np.testing.assert_array_equal(materials.domain_ids, [rd.MISS_ID, 10])
    np.testing.assert_allclose(materials.colors, [
        [0, 0, 0, 0], [1, 2, 3, 0.25], [0, 0, 0, 0], [1, 2, 3, 0.25]])


def test_format_bytes():
    assert voxels.format_bytes(512) == '512 B'
    assert voxels.format_bytes(2048) == '2.0 KB'
    assert voxels.format_bytes(32 * 1024 ** 2) == '32.0 MB'
    assert voxels.format_bytes(3 * 1024 ** 3) == '3.0 GB'
