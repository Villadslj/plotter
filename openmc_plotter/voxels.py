"""Voxel approximation of the model for the GPU preview of the 3D view

The GPU preview (:mod:`openmc_plotter.gpu3d`) ray-marches a regular grid of
voxels instead of tracing rays through the CSG geometry. The grid is sampled
with OpenMC's slice plots, one slice per layer of voxels, and stores a compact
index per voxel. Each index refers to a unique combination of cell and
material IDs, so the same grid can be colored by cell or by material and
restyled without sampling the geometry again.

This module does not depend on Qt.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np

from .render3d import MISS_ID

# Voxel index of points outside of the geometry
EMPTY = 0
# Cell and material IDs reported by OpenMC's slice plots
NOT_FOUND = -2
VOID_MATERIAL = -1

VOXEL_RESOLUTIONS = (128, 192, 256, 384, 512)
DEFAULT_RESOLUTION = 256
# Color of domains without a style, as used by OpenMC's ray tracer
DEFAULT_COLOR = (200, 200, 200)


class VoxelizeCancelled(Exception):
    """Raised when a voxel grid is no longer needed while it is built"""


def grid_shape(lower_left, upper_right, resolution):
    """Number of voxels along x, y and z for a box

    The longest side of the box is divided into ``resolution`` voxels and the
    other sides into a proportional number, so that voxels are close to
    cubes.

    Returns
    -------
    tuple of int
        (nx, ny, nz)
    """
    resolution = max(1, int(resolution))
    extent = np.subtract(np.asarray(upper_right, float),
                         np.asarray(lower_left, float))
    extent = np.where(np.isfinite(extent) & (extent > 0.0), extent, 0.0)
    longest = float(extent.max())
    if longest <= 0.0:
        return (1, 1, 1)
    n = np.rint(extent / longest * resolution)
    return tuple(int(x) for x in np.clip(n, 1, resolution))


def estimate_bytes(lower_left, upper_right, resolution):
    """Approximate memory in bytes of the voxel grid of a box"""
    nx, ny, nz = grid_shape(lower_left, upper_right, resolution)
    return 2 * nx * ny * nz


@dataclass
class VoxelGrid:
    """Voxels of a box with indices into a table of (cell, material) pairs

    Attributes
    ----------
    lower_left, upper_right : numpy.ndarray
        Corners of the box
    data : numpy.ndarray
        Pair index of every voxel with shape (nz, ny, nx), so that x varies
        fastest. :data:`EMPTY` (0) marks voxels outside of the geometry.
    pairs : numpy.ndarray
        Cell and material ID of every pair index with shape (N, 2). Row 0
        belongs to :data:`EMPTY`.
    key : tuple
        Identifies the model, box and resolution the grid was built for
    seconds : float
        Time it took to build the grid
    """
    lower_left: np.ndarray
    upper_right: np.ndarray
    data: np.ndarray
    pairs: np.ndarray
    key: tuple = field(default_factory=tuple)
    seconds: float = 0.0

    @property
    def shape(self):
        """Number of voxels along x, y and z"""
        nz, ny, nx = self.data.shape
        return (nx, ny, nz)

    @property
    def voxel_size(self):
        return (np.asarray(self.upper_right, float) -
                np.asarray(self.lower_left, float)) / np.array(self.shape)

    @property
    def nbytes(self):
        return int(self.data.nbytes)

    def domain_at(self, point, color_by):
        """Domain ID of the voxel containing a point, None if outside"""
        index = np.floor((np.asarray(point, float) - self.lower_left) /
                         self.voxel_size).astype(int)
        if np.any(index < 0) or np.any(index >= np.array(self.shape)):
            return None
        pair = int(self.data[index[2], index[1], index[0]])
        if pair == EMPTY:
            return None
        return int(self.pairs[pair, 0 if color_by == 'cell' else 1])


class _PairTable:
    """Assigns consecutive indices to (cell, material) pairs"""

    def __init__(self):
        self._keys = np.empty(0, dtype=np.int64)
        self._indices = np.empty(0, dtype=np.int64)
        self.pairs = [(NOT_FOUND, NOT_FOUND)]

    def __len__(self):
        return len(self.pairs)

    def map(self, cells, materials):
        """Pair indices of arrays of cell and material IDs"""
        cells = np.asarray(cells, dtype=np.int64)
        materials = np.asarray(materials, dtype=np.int64)
        out = np.zeros(cells.shape, dtype=np.int64)
        found = cells >= 0
        if not found.any():
            return out
        keys = (cells[found] << 32) | (materials[found] & 0xFFFFFFFF)
        unique, inverse = np.unique(keys, return_inverse=True)
        indices = np.empty(unique.shape, dtype=np.int64)
        if len(self._keys):
            pos = np.minimum(np.searchsorted(self._keys, unique),
                             len(self._keys) - 1)
            known = self._keys[pos] == unique
            indices[known] = self._indices[pos[known]]
        else:
            known = np.zeros(unique.shape, dtype=bool)
        new = unique[~known]
        if new.size:
            start = len(self.pairs)
            new_indices = np.arange(start, start + new.size, dtype=np.int64)
            indices[~known] = new_indices
            for key in new.tolist():
                self.pairs.append((key >> 32, _signed32(key & 0xFFFFFFFF)))
            keys_all = np.concatenate([self._keys, new])
            indices_all = np.concatenate([self._indices, new_indices])
            order = np.argsort(keys_all, kind='stable')
            self._keys = keys_all[order]
            self._indices = indices_all[order]
        out[found] = indices[inverse.reshape(-1)]
        return out

    def array(self):
        return np.array(self.pairs, dtype=np.int32).reshape(-1, 2)


def _signed32(value):
    return value - (1 << 32) if value >= (1 << 31) else value


def _slice_ids(lib, origin, width, pixels):
    """Cell and material IDs of a slice in the xy-plane

    Returns an array with shape (ny, nx, 2) whose row 0 is at the lowest y.
    """
    slice_data = getattr(lib, 'slice_data', None)
    data = None
    if slice_data is not None:
        try:
            out = slice_data(origin, width=width, basis='xy', pixels=pixels,
                             include_properties=False)
        except TypeError:
            out = None
        if out is not None:
            data = out[0] if isinstance(out, tuple) else out
    if data is None:
        view = SimpleNamespace(origin=tuple(origin), width=width[0],
                               height=width[1], basis='xy',
                               h_res=int(pixels[0]), v_res=int(pixels[1]),
                               level=-1, color_overlaps=False)
        data = lib.id_map(view)
    data = np.asarray(data)
    # Row 0 of a slice plot is at the top of the image, i.e. at the largest y
    return data[::-1, :, [0, 2]]


def voxelize(lower_left, upper_right, resolution, lib=None, lock=None,
             progress: Optional[Callable] = None,
             cancelled: Optional[Callable] = None, key=()):
    """Sample the geometry at the centers of a grid of voxels

    Parameters
    ----------
    lower_left, upper_right : iterable of float
        Finite corners of the box to sample
    resolution : int
        Number of voxels along the longest side of the box
    lib : module, optional
        Module providing ``slice_data`` or ``id_map``. Defaults to
        :mod:`openmc.lib`.
    lock : threading.RLock, optional
        Held while each slice is sampled
    progress : callable, optional
        Called with the number of finished slices and the total number
    cancelled : callable, optional
        Returns True if the grid is no longer needed. Checked before each
        slice.
    key : tuple
        Stored in :attr:`VoxelGrid.key`

    Returns
    -------
    VoxelGrid

    Raises
    ------
    VoxelizeCancelled
        If ``cancelled`` returned True
    """
    if lib is None:
        import openmc.lib as lib
    start = time.perf_counter()
    ll = np.asarray(lower_left, dtype=float).reshape(3)
    ur = np.asarray(upper_right, dtype=float).reshape(3)
    if not (np.all(np.isfinite(ll)) and np.all(np.isfinite(ur))):
        raise ValueError('The voxel grid needs a finite box')
    ur = np.maximum(ur, ll)
    nx, ny, nz = grid_shape(ll, ur, resolution)
    size = (ur - ll) / np.array((nx, ny, nz))
    # Sides of zero length are sampled in their middle
    size = np.where(size > 0.0, size, 1e-6)
    center = 0.5 * (ll + ur)
    width = (float(size[0] * nx), float(size[1] * ny))

    table = _PairTable()
    data = np.zeros((nz, ny, nx), dtype=np.uint16)
    for k in range(nz):
        if cancelled is not None and cancelled():
            raise VoxelizeCancelled()
        z = float(ll[2] + (k + 0.5) * size[2])
        origin = (float(center[0]), float(center[1]), z)
        with (lock if lock is not None else contextlib.nullcontext()):
            if cancelled is not None and cancelled():
                raise VoxelizeCancelled()
            ids = _slice_ids(lib, origin, width, (nx, ny))
        layer = table.map(ids[..., 0], ids[..., 1])
        if len(table) > np.iinfo(data.dtype).max + 1:
            data = data.astype(np.uint32)
        data[k] = layer
        if progress is not None:
            progress(k + 1, nz)
    return VoxelGrid(lower_left=ll, upper_right=ur, data=data,
                     pairs=table.array(), key=tuple(key),
                     seconds=time.perf_counter() - start)


@dataclass
class DomainTables:
    """Look-up tables from pair indices to the domains of a color mode

    Attributes
    ----------
    domain_index : numpy.ndarray
        Compact domain index of every pair. 0 means no domain: outside of the
        geometry and, when coloring by material, void.
    colors : numpy.ndarray
        Color (0-255) and opacity of every pair with shape (N, 4)
    domain_ids : numpy.ndarray
        Domain ID of every compact domain index. Index 0 maps to
        :data:`openmc_plotter.render3d.MISS_ID`.
    """
    domain_index: np.ndarray
    colors: np.ndarray
    domain_ids: np.ndarray


def domain_tables(pairs, color_by, styles):
    """Build the look-up tables of a voxel grid for a color mode

    Parameters
    ----------
    pairs : numpy.ndarray
        :attr:`VoxelGrid.pairs`
    color_by : {'cell', 'material'}
        Domain type that is shown
    styles : dict
        Mapping of domain ID to ((r, g, b), alpha) as returned by
        :func:`openmc_plotter.render3d.domain_styles`

    Returns
    -------
    DomainTables
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    ids = pairs[:, 0 if color_by == 'cell' else 1].copy()
    none = ids < 0
    none[0] = True
    unique, inverse = np.unique(ids[~none], return_inverse=True)
    domain_index = np.zeros(len(ids), dtype=np.int32)
    domain_index[~none] = inverse.reshape(-1) + 1
    domain_ids = np.concatenate([[MISS_ID], unique]).astype(np.int32)

    colors = np.zeros((len(ids), 4), dtype=np.float32)
    for i in np.flatnonzero(~none):
        rgb, alpha = styles.get(int(ids[i]), (DEFAULT_COLOR, 1.0))
        colors[i, :3] = [min(255, max(0, int(c))) for c in tuple(rgb)[:3]]
        colors[i, 3] = min(1.0, max(0.0, float(alpha)))
    return DomainTables(domain_index=domain_index, colors=colors,
                        domain_ids=domain_ids)


def format_bytes(n):
    """Human readable size of a number of bytes"""
    n = float(n)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024.0 or unit == 'GB':
            return ('{:.0f} {}' if unit == 'B' else '{:.1f} {}').format(n, unit)
        n /= 1024.0
    return '{:.1f} GB'.format(n)
