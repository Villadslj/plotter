import math

import numpy as np
import pytest

from openmc_plotter import gpu3d
from openmc_plotter import render3d as rd
from openmc_plotter import voxels

RADIUS = 0.6
STYLES = {1: ((255, 0, 0), 1.0)}
BACKGROUND = (50, 50, 50)


@pytest.fixture(scope='module')
def gpu(qapp):
    renderer = gpu3d.GpuRenderer()
    try:
        # Continuous integration only has software OpenGL
        renderer.initialize(allow_software=True)
    except gpu3d.GpuUnavailable as exc:
        pytest.skip('OpenGL is not available: {}'.format(exc))
    yield renderer
    renderer.release()


def sphere_scene(n=64):
    """Voxels of a sphere of cell 1 in an empty 2 x 2 x 2 box"""
    centers = -1.0 + (np.arange(n) + 0.5) * 2.0 / n
    z, y, x = np.meshgrid(centers, centers, centers, indexing='ij')
    data = (x**2 + y**2 + z**2 < RADIUS**2).astype(np.uint16)
    grid = voxels.VoxelGrid(lower_left=np.full(3, -1.0),
                            upper_right=np.full(3, 1.0), data=data,
                            pairs=np.array([[-2, -2], [1, 10]], np.int32))
    return grid, voxels.domain_tables(grid.pairs, 'cell', STYLES)


def trace_sphere(camera, width, height, radius=RADIUS):
    """Exact depth of the sphere at every pixel, infinite for misses"""
    depth = np.full((height, width), np.inf)
    for iy in range(height):
        for ix in range(width):
            o, d = camera.pixel_ray(ix + 0.5, iy + 0.5, width, height)
            b = float(np.dot(o, d))
            disc = b * b - (float(np.dot(o, o)) - radius**2)
            if disc > 0.0:
                depth[iy, ix] = -b - math.sqrt(disc)
    return depth


def top_camera(projection):
    return rd.Camera3D(forward=(0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0),
                       distance=5.0, projection=projection, fov=40.0,
                       ortho_width=3.0, scene_radius=1.8)


@pytest.mark.parametrize('projection', [rd.PERSPECTIVE, rd.ORTHOGRAPHIC])
def test_preview_matches_exact_geometry(gpu, projection):
    grid, tables = sphere_scene()
    camera = top_camera(projection)
    width, height = 64, 48
    request = rd.RenderRequest(width, height, camera, 'cell', STYLES,
                               background=BACKGROUND, edges=False,
                               depth_shading=False)
    result = gpu.render(request, grid, tables)
    assert result.source == 'gpu' and result.postprocessed
    assert result.image.shape == (height, width, 3)
    assert result.image.dtype == np.uint8

    expected = trace_sphere(camera, width, height)
    hit = np.isfinite(expected)
    assert set(np.unique(result.ids)) == {1, rd.MISS_ID}
    np.testing.assert_array_equal(np.isfinite(result.depth),
                                  result.ids == 1)
    # Only pixels on the silhouette may differ
    assert np.mean((result.ids == 1) != hit) < 0.03
    np.testing.assert_array_equal(result.image[0, 0], BACKGROUND)

    center = height // 2, width // 2
    assert result.ids[center] == 1
    assert result.depth[center] == pytest.approx(expected[center], abs=0.05)
    red, green, blue = (int(c) for c in result.image[center])
    assert red > 200 and green < 20 and blue < 20
    # Away from the silhouette, the smoothed voxels follow the sphere
    inner = np.isfinite(trace_sphere(camera, width, height, RADIUS - 0.1))
    assert inner.sum() > 50
    np.testing.assert_allclose(result.depth[inner], expected[inner],
                               atol=0.08)

    # The basic ray tracer has neither orthographic views nor buffers
    basic = gpu.render(request, grid, tables,
                       capability=rd.CAPABILITY_BASIC)
    assert basic.depth is None and basic.ids is None
    assert not basic.camera.is_orthographic
    assert basic.image.shape == (height, width, 3)


def test_preview_shows_cut_faces(gpu):
    grid, tables = sphere_scene()
    camera = top_camera(rd.PERSPECTIVE)
    request = rd.RenderRequest(
        32, 32, camera, 'cell', STYLES, background=BACKGROUND,
        clip_box=((-math.inf,) * 3, (math.inf, math.inf, 0.0)),
        edges=False, depth_shading=False)
    result = gpu.render(request, grid, tables)
    # The camera looks down onto the cut plane at z = 0
    assert result.ids[16, 16] == 1
    assert result.depth[16, 16] == pytest.approx(5.0, abs=1e-3)
    assert result.ids[0, 0] == rd.MISS_ID


def raw_result(camera, width=64, height=40, **effects):
    """Raw result of the ray tracer with edges, misses and lost rays"""
    x = np.arange(width)[None, :] * np.ones((height, 1))
    y = np.arange(height)[:, None] * np.ones((1, width))
    image = np.stack([3 * x, 5 * y, np.full(x.shape, 128)], axis=-1)
    depth = 10.0 + 0.05 * x
    depth[:, 40:] += 5.0
    ids = np.where(x < 20, 1, 2).astype(np.int32)
    normals = np.zeros((height, width, 3))
    normals[:20] = (0.0, 0.0, 1.0)
    normals[20:] = (0.8, 0.0, 0.6)
    depth[:5, :10] = np.inf
    ids[:5, :10] = rd.MISS_ID
    normals[:5, :10] = 0.0
    ids[30, 5] = ids[12, 50] = rd.LOST_RAY_ID
    request = rd.RenderRequest(width, height, camera, 'cell', STYLES,
                               postprocess=False, **effects)
    return rd.RenderResult(image=image.astype(np.uint8), depth=depth,
                           ids=ids, camera=camera, width=width,
                           height=height, color_by='cell',
                           capability=rd.CAPABILITY_EXTENDED,
                           postprocessed=False, normals=normals,
                           depth_stats=rd.depth_stats(depth),
                           request=request)


@pytest.mark.parametrize('projection', [rd.PERSPECTIVE, rd.ORTHOGRAPHIC])
@pytest.mark.parametrize('effects', [
    {},
    dict(edge_thickness=2, edge_sensitivity=0.8, edge_color=(10, 20, 30),
         depth_strength=0.8, background=(50, 60, 70)),
    dict(edges=False, highlight_lost_rays=False),
])
def test_post_processing_matches_numpy(gpu, projection, effects):
    camera = top_camera(projection)
    camera.ortho_width = 8.0
    expected = rd.finish_postprocess(raw_result(camera, **effects)).image

    result = raw_result(camera, **effects)
    result.depth_stats = None
    assert gpu.postprocess(result) is result
    assert result.postprocessed and result.request is None
    assert result.image.shape == expected.shape
    diff = np.abs(result.image.astype(int) - expected.astype(int)).max(-1)
    # Rounding may differ by one, edges must be the same
    assert np.count_nonzero(diff > 1) <= 0.002 * diff.size
