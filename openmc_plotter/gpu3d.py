"""GPU-accelerated preview and post-processing of the 3D view

OpenMC's ray tracer runs on the CPU, so the 3D view becomes sluggish for
complex models or large windows. This module adds two uses of the graphics
card:

* :meth:`GpuRenderer.render` ray-marches a :class:`~openmc_plotter.voxels.
  VoxelGrid` approximation of the model with OpenGL. It is fast enough to
  follow the mouse while the camera moves and supports the same camera,
  colors, opacities, cut planes, lighting and effects as the ray tracer. The
  surfaces are smoothed by interpolating the voxels, but small features of
  the model may be lost, so the preview is normally replaced by the exact
  image of the ray tracer once the view stops changing.
* :meth:`GpuRenderer.postprocess` applies the effects of
  :func:`openmc_plotter.render3d.postprocess` (depth shading, lost-ray
  highlighting and edges) to images of the ray tracer.

Rendering happens off screen in a private OpenGL 3.3 core profile context and
the images are read back as NumPy arrays, so they are displayed exactly like
the images of the ray tracer. All methods must be called from the GUI thread.
"""

from __future__ import annotations

import contextlib
import math
import time

import numpy as np

from .render3d import (CAPABILITY_EXTENDED, PERSPECTIVE, RenderResult,
                       depth_stats, to_rgb)

try:
    from PySide6.QtGui import (QGuiApplication, QOffscreenSurface,
                               QOpenGLContext, QSurfaceFormat, QVector2D,
                               QVector3D)
    from PySide6.QtOpenGL import (QOpenGLFramebufferObject,
                                  QOpenGLFramebufferObjectFormat,
                                  QOpenGLPixelTransferOptions, QOpenGLShader,
                                  QOpenGLShaderProgram, QOpenGLTexture,
                                  QOpenGLVertexArrayObject,
                                  QOpenGLVersionFunctionsFactory,
                                  QOpenGLVersionProfile)
    _QT_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - depends on the Qt build
    _QT_IMPORT_ERROR = exc

# OpenGL constants
GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02
GL_NO_ERROR = 0
GL_OUT_OF_MEMORY = 0x0505
GL_TRIANGLES = 0x0004
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_NEAREST = 0x2600
GL_SCISSOR_TEST = 0x0C11
GL_PACK_ALIGNMENT = 0x0D05
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_MAX_TEXTURE_SIZE = 0x0D33
GL_MAX_3D_TEXTURE_SIZE = 0x8073
GL_RG = 0x8227
GL_RGBA = 0x1908
GL_UNSIGNED_BYTE = 0x1401
GL_FLOAT = 0x1406
GL_RGBA8 = 0x8058
GL_RGBA32F = 0x8814
GL_RG32F = 0x8230
GL_RGBA16F = 0x881A

MIN_GL_VERSION = (3, 3)
# Width of the 2D textures holding per-pair look-up tables
LUT_WIDTH = 1024
# The ray march is split into bands of about this many pixels, so that no
# single draw call runs long enough to trigger the GPU watchdog of the OS
BAND_PIXELS = 1 << 18
# Number of samples used to estimate the depth percentiles of GPU images
DEPTH_SAMPLES = 1 << 18

_SOFTWARE_RENDERERS = ('llvmpipe', 'softpipe', 'swrast', 'software rasterizer',
                       'microsoft basic render', 'swiftshader', 'lavapipe')


def is_software_renderer(name):
    """Whether an OpenGL renderer string belongs to a CPU implementation"""
    name = (name or '').lower()
    return any(s in name for s in _SOFTWARE_RENDERERS)


class GpuError(RuntimeError):
    """Raised when the GPU fails to render an image"""


class GpuUnavailable(GpuError):
    """Raised when no suitable OpenGL implementation is available"""


VERTEX_SHADER = """#version 330 core
// Full-screen triangle generated from the vertex index
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Ray march through the voxel grid. Rows of the output are rows of the image
# from the top, i.e. gl_FragCoord.y - 0.5 is the row index of the image. The
# pixel-to-ray mapping is that of Camera3D.pixel_ray().
MARCH_SHADER = """#version 330 core
uniform usampler3D uVolume;   // pair index of every voxel
uniform sampler2D uColors;    // rgb (0-255) and alpha of every pair
uniform isampler2D uDomains;  // compact domain index of every pair
uniform vec3 uDims;
uniform vec3 uLower;
uniform vec3 uUpper;
uniform vec3 uVoxel;
uniform vec3 uEye;
uniform vec3 uForward;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec2 uSize;
uniform float uTan2;
uniform float uPixel;
uniform int uOrtho;
uniform int uClip;
uniform vec3 uClipLower;
uniform vec3 uClipUpper;
uniform int uCutFaces;
uniform vec3 uLight;
uniform float uDiffuse;
uniform vec3 uBackground;
uniform int uMaxSteps;
uniform int uOpaque;
uniform int uRefine;
uniform int uShadows;

layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oDepth;   // depth (-1 for misses), domain
layout(location = 2) out vec4 oNormal;

const int LUT_WIDTH = 1024;
const int MAX_LAYERS = 8;

ivec3 gDims;

struct Walker {
    ivec3 cell;
    ivec3 stp;
    vec3 tMax;
    vec3 tDelta;
};

float safeComp(float x) {
    return abs(x) < 1e-12 ? (x < 0.0 ? -1e-12 : 1e-12) : x;
}

vec3 safeDir(vec3 d) {
    return vec3(safeComp(d.x), safeComp(d.y), safeComp(d.z));
}

vec3 axisVec(int a) {
    return vec3(a == 0 ? 1.0 : 0.0, a == 1 ? 1.0 : 0.0, a == 2 ? 1.0 : 0.0);
}

// Entry and exit distances of a ray and a box, and the axis of entry
void slab(vec3 ro, vec3 inv, vec3 lo, vec3 hi, out float t0, out float t1,
          out int axis) {
    vec3 ta = (lo - ro) * inv;
    vec3 tb = (hi - ro) * inv;
    vec3 tn = min(ta, tb);
    vec3 tf = max(ta, tb);
    t0 = max(max(tn.x, tn.y), tn.z);
    t1 = min(min(tf.x, tf.y), tf.z);
    axis = (tn.x >= tn.y && tn.x >= tn.z) ? 0 : (tn.y >= tn.z ? 1 : 2);
}

ivec2 lut(uint pair) {
    int i = int(pair);
    return ivec2(i % LUT_WIDTH, i / LUT_WIDTH);
}

uint pairAt(ivec3 c) {
    return texelFetch(uVolume, c, 0).r;
}

int domainOf(uint pair) {
    return texelFetch(uDomains, lut(pair), 0).r;
}

vec4 colorOf(uint pair) {
    vec4 c = texelFetch(uColors, lut(pair), 0);
    if (uOpaque != 0) c.a = c.a > 0.0 ? 1.0 : 0.0;
    return c;
}

ivec3 cellAt(vec3 p) {
    return clamp(ivec3(floor((p - uLower) / uVoxel)), ivec3(0), gDims - 1);
}

Walker startWalk(vec3 ro, vec3 sd, vec3 inv, float t) {
    Walker w;
    w.cell = cellAt(ro + sd * t);
    w.stp = ivec3(sign(sd));
    vec3 boundary = uLower + (vec3(w.cell) +
                              vec3(greaterThan(sd, vec3(0.0)))) * uVoxel;
    w.tMax = (boundary - ro) * inv;
    w.tDelta = abs(uVoxel * inv);
    return w;
}

// Moves to the next voxel. Returns the axis of the crossed face and sets t to
// the distance of the crossing, or returns -1 when leaving the grid.
int stepWalk(inout Walker w, out float t) {
    int axis = w.tMax.x < w.tMax.y ? (w.tMax.x < w.tMax.z ? 0 : 2)
                                   : (w.tMax.y < w.tMax.z ? 1 : 2);
    vec3 e = axisVec(axis);
    t = dot(w.tMax, e);
    w.cell += w.stp * ivec3(e);
    w.tMax += w.tDelta * e;
    if (any(lessThan(w.cell, ivec3(0))) ||
        any(greaterThanEqual(w.cell, gDims))) return -1;
    return axis;
}

// Indicator function of a domain, interpolated between voxel centers. Voxels
// beyond the grid repeat the voxels on its faces.
float field(vec3 p, int dom) {
    vec3 g = (p - uLower) / uVoxel - 0.5;
    ivec3 i0 = ivec3(floor(g));
    vec3 f = g - vec3(i0);
    float v = 0.0;
    for (int k = 0; k < 8; ++k) {
        ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        ivec3 c = clamp(i0 + o, ivec3(0), gDims - 1);
        if (domainOf(pairAt(c)) != dom) continue;
        vec3 w = mix(1.0 - f, f, vec3(o));
        v += w.x * w.y * w.z;
    }
    return v;
}

// Distance at which a ray crosses the smoothed surface of a domain between
// lo and hi, or t if the crossing is not found
float refineHit(vec3 ro, vec3 rd, float t, float lo, float hi, int dom) {
    if (!(hi > lo) || field(ro + rd * lo, dom) >= 0.5) return t;
    float a = lo;
    float stepSize = (hi - lo) / 6.0;
    for (int k = 1; k <= 6; ++k) {
        float b = lo + stepSize * float(k);
        if (field(ro + rd * b, dom) >= 0.5) {
            for (int j = 0; j < 5; ++j) {
                float m = 0.5 * (a + b);
                if (field(ro + rd * m, dom) >= 0.5) b = m; else a = m;
            }
            return b;
        }
        a = b;
    }
    return t;
}

// Normal of the smoothed surface of a domain, facing the ray
vec3 smoothNormal(vec3 p, int dom, vec3 rd, vec3 faceNormal) {
    vec3 h = 0.75 * uVoxel;
    vec3 g = vec3(
        field(p + vec3(h.x, 0.0, 0.0), dom) - field(p - vec3(h.x, 0.0, 0.0), dom),
        field(p + vec3(0.0, h.y, 0.0), dom) - field(p - vec3(0.0, h.y, 0.0), dom),
        field(p + vec3(0.0, 0.0, h.z), dom) - field(p - vec3(0.0, 0.0, h.z), dom))
        / (2.0 * h);
    float len = length(g);
    if (len * min(h.x, min(h.y, h.z)) < 1e-3) return faceNormal;
    vec3 n = -g / len;
    return dot(n, rd) < 0.0 ? n : faceNormal;
}

// Whether an opaque domain other than dom lies between o and the light
bool shadowed(vec3 o, int dom) {
    vec3 d = uLight - o;
    float dist = length(d);
    if (!(dist > 0.0)) return false;
    vec3 rd = d / dist;
    vec3 sd = safeDir(rd);
    vec3 inv = 1.0 / sd;
    float t0, t1, c0, c1;
    int a;
    slab(o, inv, uLower, uUpper, t0, t1, a);
    t0 = max(t0, 0.0);
    t1 = min(t1, dist);
    if (uClip != 0) {
        slab(o, inv, uClipLower, uClipUpper, c0, c1, a);
        t0 = max(t0, c0);
        t1 = min(t1, c1);
    }
    if (!(t0 < t1)) return false;
    float eps = 1e-4 * min(uVoxel.x, min(uVoxel.y, uVoxel.z));
    Walker w = startWalk(o, sd, inv, t0 + eps);
    int cur = domainOf(pairAt(w.cell));
    float t;
    for (int i = 0; i < uMaxSteps; ++i) {
        if (stepWalk(w, t) < 0 || t >= t1) break;
        uint pair = pairAt(w.cell);
        int next = domainOf(pair);
        if (next != cur) {
            if (next != 0 && next != dom && colorOf(pair).a >= 0.999)
                return true;
            cur = next;
        }
    }
    return false;
}

void main() {
    gDims = ivec3(uDims + 0.5);
    vec2 px = gl_FragCoord.xy - 0.5;
    vec3 ro, rd;
    if (uOrtho != 0) {
        float a = (px.x - 0.5 * uSize.x) * uPixel;
        float b = (0.5 * uSize.y - px.y) * uPixel;
        ro = uEye + a * uRight + b * uUp;
        rd = uForward;
    } else {
        float a = (px.x - 0.5 * uSize.x) * uTan2 / uSize.x;
        float b = (0.5 * uSize.y - px.y) * uTan2 / uSize.x;
        ro = uEye;
        rd = normalize(uForward + a * uRight + b * uUp);
    }
    vec3 sd = safeDir(rd);
    vec3 inv = 1.0 / sd;
    float v0, v1, c0 = -1e30, c1 = 1e30;
    int va, ca = 0;
    slab(ro, inv, uLower, uUpper, v0, v1, va);
    if (uClip != 0) slab(ro, inv, uClipLower, uClipUpper, c0, c1, ca);
    float tStart = max(0.0, max(v0, c0));
    float tEnd = min(v1, c1);

    vec3 acc = vec3(0.0);
    float alpha = 0.0;
    bool hit = false;
    float firstDepth = -1.0;
    float firstDomain = 0.0;
    vec3 firstNormal = vec3(0.0);

    if (tStart < tEnd) {
        float vmin = min(uVoxel.x, min(uVoxel.y, uVoxel.z));
        float vmax = max(uVoxel.x, max(uVoxel.y, uVoxel.z));
        Walker w = startWalk(ro, sd, inv, tStart + 1e-4 * vmin);
        int prev;
        int axis = -1;
        bool cutFace = false;
        if (tStart > 0.0 && uClip != 0 && c0 > v0) {
            // The ray enters the model through a cut plane
            if (uCutFaces != 0) {
                prev = -1;
                axis = ca;
                cutFace = true;
            } else {
                prev = domainOf(pairAt(w.cell));
            }
        } else if (tStart > 0.0) {
            prev = 0;
            axis = va;
        } else {
            // The camera is inside the model
            prev = domainOf(pairAt(w.cell));
        }
        float t = tStart;
        int layers = 0;
        for (int i = 0; i < uMaxSteps; ++i) {
            uint pair = pairAt(w.cell);
            int dom = domainOf(pair);
            if (dom != prev) {
                vec4 col = colorOf(pair);
                if (dom != 0 && col.a > 0.0 && axis >= 0) {
                    vec3 n = -float(w.stp[axis]) * axisVec(axis);
                    float th = t;
                    if (uRefine != 0 && !cutFace) {
                        th = refineHit(ro, rd, t, max(tStart, t - vmax),
                                       min(tEnd, t + vmax), dom);
                        n = smoothNormal(ro + rd * th, dom, rd, n);
                    }
                    vec3 p = ro + rd * th;
                    float lambert = max(0.0, dot(n, normalize(uLight - p)));
                    if (uShadows != 0 && lambert > 0.0 && col.a >= 0.999 &&
                        shadowed(p + n * vmax, dom)) lambert = 0.0;
                    vec3 shaded = col.rgb * (uDiffuse + (1.0 - uDiffuse) * lambert);
                    acc += (1.0 - alpha) * col.a * shaded;
                    alpha += (1.0 - alpha) * col.a;
                    if (!hit) {
                        hit = true;
                        firstDepth = th;
                        firstDomain = float(dom);
                        firstNormal = n;
                    }
                    layers++;
                    if (alpha >= 0.999 || layers >= MAX_LAYERS) break;
                }
                prev = dom;
            }
            cutFace = false;
            axis = stepWalk(w, t);
            if (axis < 0 || t >= tEnd) break;
        }
    }
    oColor = vec4((acc + (1.0 - alpha) * uBackground) / 255.0, 1.0);
    oDepth = vec4(hit ? firstDepth : -1.0, firstDomain, 0.0, 1.0);
    oNormal = vec4(firstNormal, 0.0);
}
"""

# Depth shading, lost-ray highlighting and edge detection as implemented by
# render3d.postprocess(). The alpha channel of the output holds the edge mask
# before dilation. With GPU_SOURCE defined, the inputs are the outputs of the
# ray march, otherwise the buffers of the ray tracer.
EFFECTS_SHADER = """#version 330 core
{defines}
uniform sampler2D uImage;
#ifdef GPU_SOURCE
uniform sampler2D uDepthDomain;
uniform sampler2D uNormals;
#else
uniform sampler2D uDepth;
uniform isampler2D uIds;
uniform sampler2D uNormals;
uniform int uLost;
#endif
uniform vec2 uSize;
uniform int uShade;
uniform float uFogScale;
uniform float uLo;
uniform float uHi;
uniform vec3 uBackground;
uniform int uEdges;
uniform int uUseNormals;
uniform float uFar;
uniform float uCosMax;
uniform float uFactor;
uniform int uOrtho;
uniform float uPixel;
uniform float uTan2W;

out vec4 oColor;

float depthAt(ivec2 q, out bool finite) {
#ifdef GPU_SOURCE
    float d = texelFetch(uDepthDomain, q, 0).r;
    finite = d >= 0.0;
#else
    float d = texelFetch(uDepth, q, 0).r;
    // False for infinity and NaN
    finite = d < 3.0e38 && d > -3.0e38;
#endif
    return finite ? d : uFar;
}

int idAt(ivec2 q) {
#ifdef GPU_SOURCE
    return int(texelFetch(uDepthDomain, q, 0).g + 0.5);
#else
    return texelFetch(uIds, q, 0).r;
#endif
}

vec3 normalAt(ivec2 q) {
    return texelFetch(uNormals, q, 0).xyz;
}

vec3 blend(vec3 c, vec3 other, float w) {
    return floor(clamp(c * (1.0 - w) + other * w + 0.5, 0.0, 255.0));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = ivec2(uSize + 0.5);
    vec3 c = floor(texelFetch(uImage, p, 0).rgb * 255.0 + 0.5);
    bool fp;
    float dp = depthAt(p, fp);
    if (uShade != 0 && fp) {
        float fog = uFogScale * clamp((dp - uLo) / (uHi - uLo), 0.0, 1.0);
        c = blend(c, uBackground, fog);
    }
#ifndef GPU_SOURCE
    if (uLost != 0 && texelFetch(uIds, p, 0).r == -2) {
        c = blend(c, vec3(255.0, 0.0, 255.0), 0.65);
    }
#endif
    float edge = 0.0;
    if (uEdges != 0) {
        int ip = idAt(p);
        vec3 np = normalAt(p);
        bool vp = uUseNormals != 0 && any(notEqual(np, vec3(0.0)));
        // Only the nearer pixel of a pair of neighbors is marked, the first
        // pixel of the pair if both are at the same depth
        for (int k = 0; k < 4; ++k) {
            ivec2 off = k == 0 ? ivec2(1, 0) : k == 1 ? ivec2(-1, 0)
                      : k == 2 ? ivec2(0, 1) : ivec2(0, -1);
            ivec2 q = p + off;
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size)))
                continue;
            bool fq;
            float dq = depthAt(q, fq);
            bool nearer = (k == 0 || k == 2) ? dp <= dq : dp < dq;
            if (!nearer) continue;
            bool flag = idAt(q) != ip;
            if (!flag && vp) {
                vec3 nq = normalAt(q);
                flag = any(notEqual(nq, vec3(0.0))) && dot(np, nq) < uCosMax;
            }
            if (flag) {
                edge = 1.0;
                break;
            }
        }
        if (edge == 0.0 && fp) {
            // A positive second difference marks the near side of a step
            float threshold = uFactor * (uOrtho != 0 ? uPixel : dp * uTan2W);
            bool f1, f2;
            if (p.x > 0 && p.x < size.x - 1) {
                float d2 = depthAt(p - ivec2(1, 0), f1) +
                           depthAt(p + ivec2(1, 0), f2) - 2.0 * dp;
                if (d2 > threshold) edge = 1.0;
            }
            if (p.y > 0 && p.y < size.y - 1) {
                float d2 = depthAt(p - ivec2(0, 1), f1) +
                           depthAt(p + ivec2(0, 1), f2) - 2.0 * dp;
                if (d2 > threshold) edge = 1.0;
            }
        }
    }
    oColor = vec4(c / 255.0, edge);
}
"""

# Grows the edge mask by a number of pixels and blends in the edge color as
# render3d.dilate() and render3d.apply_edges()
OUTLINE_SHADER = """#version 330 core
uniform sampler2D uSource;
uniform vec2 uSize;
uniform int uRadius;
uniform vec3 uEdgeColor;

out vec4 oColor;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = ivec2(uSize + 0.5);
    vec4 s = texelFetch(uSource, p, 0);
    vec3 c = floor(s.rgb * 255.0 + 0.5);
    bool edge = s.a > 0.5;
    for (int dy = -uRadius; dy <= uRadius && !edge; ++dy) {
        int rx = uRadius - abs(dy);
        for (int dx = -rx; dx <= rx; ++dx) {
            ivec2 q = p + ivec2(dx, dy);
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size)))
                continue;
            if (texelFetch(uSource, q, 0).a > 0.5) {
                edge = true;
                break;
            }
        }
    }
    if (edge) c = floor(clamp(c * 0.15 + uEdgeColor * 0.85 + 0.5, 0.0, 255.0));
    oColor = vec4(c / 255.0, 1.0);
}
"""


def _set_uniform(program, name, value):
    if isinstance(value, (bool, int, np.integer, np.bool_)):
        program.setUniformValue1i(name, int(value))
    elif isinstance(value, (float, np.floating)):
        program.setUniformValue1f(name, float(value))
    else:
        v = [float(x) for x in value]
        if len(v) == 2:
            program.setUniformValue(name, QVector2D(*v))
        elif len(v) == 3:
            program.setUniformValue(name, QVector3D(*v))
        else:
            raise ValueError('Unsupported uniform {}'.format(name))


def _clip_vectors(clip_box):
    """Finite bounds of a clip box for the shader"""
    big = 1e20

    def bound(x, default):
        x = float(x)
        return default if math.isnan(x) else min(big, max(-big, x))

    lower, upper = clip_box
    return ([bound(x, -big) for x in lower], [bound(x, big) for x in upper])


def _int(value):
    if isinstance(value, (list, tuple)):
        value = value[0]
    return int(value)


def _text(value):
    if isinstance(value, bytes):
        value = value.decode('utf-8', 'replace')
    return str(value or '')


class GpuRenderer:
    """Renders previews of the 3D view and post-processes images with OpenGL

    :meth:`initialize` must succeed before the other methods are used. Any
    method may raise :class:`GpuError`, after which the caller should fall
    back to the CPU.
    """

    def __init__(self):
        self._ctx = None
        self._surface = None
        self._gl = None
        self._vao = None
        self._programs = {}
        self._transfer = None
        # (grid, texture) and (tables, colors texture, domains texture)
        self._volume = None
        self._luts = None
        # Name -> ((width, height), framebuffer object)
        self._targets = {}
        self.renderer = ''
        self.vendor = ''
        self.version = ''
        self.software = False
        self.max_texture_size = 0
        self.max_3d_texture_size = 0

    @property
    def initialized(self):
        return self._ctx is not None

    @property
    def description(self):
        """Name of the OpenGL implementation"""
        if not self.renderer:
            return ''
        text = '{} (OpenGL {})'.format(self.renderer,
                                       self.version.split(' ')[0])
        if self.software:
            text += ', software rendering'
        return text

    # Context

    def initialize(self, allow_software=False):
        """Create the OpenGL context and compile the shaders

        Parameters
        ----------
        allow_software : bool
            Whether to accept OpenGL implementations that run on the CPU,
            which are usually slower than the ray tracer

        Raises
        ------
        GpuUnavailable
            If no suitable OpenGL implementation is available
        GpuError
            If the shaders cannot be compiled
        """
        if self._ctx is not None:
            return
        if _QT_IMPORT_ERROR is not None:
            raise GpuUnavailable('Qt was built without OpenGL support: {}'
                                 .format(_QT_IMPORT_ERROR))
        if QGuiApplication.instance() is None:
            raise GpuUnavailable('No Qt application is running')
        fmt = QSurfaceFormat()
        fmt.setVersion(*MIN_GL_VERSION)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        ctx = QOpenGLContext()
        ctx.setFormat(fmt)
        if not ctx.create():
            raise GpuUnavailable('No OpenGL context could be created')
        actual = ctx.format()
        version = (actual.majorVersion(), actual.minorVersion())
        if ctx.isOpenGLES():
            raise GpuUnavailable('OpenGL ES is not supported')
        if version < MIN_GL_VERSION:
            raise GpuUnavailable(
                'OpenGL {}.{} is required but only {}.{} is available'.format(
                    *MIN_GL_VERSION, *version))
        surface = QOffscreenSurface()
        surface.setFormat(actual)
        surface.create()
        if not surface.isValid() or not ctx.makeCurrent(surface):
            surface.destroy()
            raise GpuUnavailable('The OpenGL context cannot be used')
        self._ctx = ctx
        self._surface = surface
        try:
            funcs = ctx.functions()
            self.renderer = _text(funcs.glGetString(GL_RENDERER))
            self.vendor = _text(funcs.glGetString(GL_VENDOR))
            self.version = _text(funcs.glGetString(GL_VERSION))
            self.software = is_software_renderer(self.renderer)
            if self.software and not allow_software:
                raise GpuUnavailable('Only software OpenGL is available ({})'
                                     .format(self.renderer))
            profile = QOpenGLVersionProfile()
            profile.setVersion(*MIN_GL_VERSION)
            profile.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            gl = QOpenGLVersionFunctionsFactory.get(profile, ctx)
            if gl is None or not gl.initializeOpenGLFunctions():
                raise GpuUnavailable('The OpenGL {}.{} functions are not '
                                     'available'.format(*MIN_GL_VERSION))
            self._gl = gl
            self.max_texture_size = _int(gl.glGetIntegerv(GL_MAX_TEXTURE_SIZE))
            self.max_3d_texture_size = _int(
                gl.glGetIntegerv(GL_MAX_3D_TEXTURE_SIZE))
            effects = EFFECTS_SHADER.replace('{defines}', '')
            effects_gpu = EFFECTS_SHADER.replace('{defines}',
                                                 '#define GPU_SOURCE')
            self._programs = {
                'march': self._compile('ray march', MARCH_SHADER),
                'effects': self._compile('effects', effects),
                'effects_gpu': self._compile('effects', effects_gpu),
                'outline': self._compile('outline', OUTLINE_SHADER),
            }
            vao = QOpenGLVertexArrayObject()
            if not vao.create():
                raise GpuUnavailable('Vertex array objects are not supported')
            self._vao = vao
            self._transfer = QOpenGLPixelTransferOptions()
            self._transfer.setAlignment(1)
            self._check('initializing OpenGL')
        except Exception:
            self._destroy_resources()
            ctx.doneCurrent()
            surface.destroy()
            self._ctx = self._surface = self._gl = None
            raise
        ctx.doneCurrent()

    def release(self):
        """Free all GPU resources and the OpenGL context"""
        if self._ctx is None:
            return
        try:
            if self._ctx.makeCurrent(self._surface):
                self._destroy_resources()
                self._ctx.doneCurrent()
        finally:
            self._volume = self._luts = None
            self._targets = {}
            self._programs = {}
            self._vao = None
            self._surface.destroy()
            self._ctx = self._surface = self._gl = None

    def drop_scene(self):
        """Free the voxel grid and look-up tables, e.g. after a reload"""
        if self._ctx is None:
            self._volume = self._luts = None
            return
        with self._current():
            self._drop_volume()
            self._drop_tables()

    @contextlib.contextmanager
    def _current(self):
        if self._ctx is None:
            raise GpuUnavailable('The GPU renderer is not initialized')
        if not self._ctx.makeCurrent(self._surface):
            raise GpuUnavailable('The OpenGL context was lost')
        try:
            self._clear_errors()
            yield self._gl
            self._check('rendering')
        finally:
            self._ctx.doneCurrent()

    def _clear_errors(self):
        for _ in range(16):
            if self._gl.glGetError() == GL_NO_ERROR:
                break

    def _check(self, what):
        if self._gl is None:
            return
        error = self._gl.glGetError()
        if error == GL_OUT_OF_MEMORY:
            raise GpuError('The GPU ran out of memory while {}'.format(what))
        if error != GL_NO_ERROR:
            raise GpuError('OpenGL error 0x{:04X} while {}'.format(error, what))

    def _check_size(self, width, height):
        if max(width, height) > self.max_texture_size:
            raise GpuError('Images larger than {0}x{0} pixels are not '
                           'supported by the GPU'.format(self.max_texture_size))

    def _destroy_resources(self):
        self._drop_volume()
        self._drop_tables()
        # Framebuffer objects and programs are deleted with the context
        # current when their last reference goes away
        self._targets = {}
        for program in self._programs.values():
            program.removeAllShaders()
        self._programs = {}
        if self._vao is not None:
            self._vao.destroy()
            self._vao = None

    def _compile(self, name, source):
        program = QOpenGLShaderProgram()
        ok = (program.addShaderFromSourceCode(
                  QOpenGLShader.ShaderTypeBit.Vertex, VERTEX_SHADER) and
              program.addShaderFromSourceCode(
                  QOpenGLShader.ShaderTypeBit.Fragment, source) and
              program.link())
        if not ok:
            raise GpuError('The {} shader could not be compiled: {}'
                           .format(name, program.log().strip()))
        return program

    # Resources

    def _texture(self, target, fmt, size, pixel_format, pixel_type, data):
        texture = QOpenGLTexture(target)
        texture.setFormat(fmt)
        texture.setSize(*size)
        texture.setMinMagFilters(QOpenGLTexture.Filter.Nearest,
                                 QOpenGLTexture.Filter.Nearest)
        texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        texture.allocateStorage(pixel_format, pixel_type)
        if not texture.isStorageAllocated():
            texture.destroy()
            raise GpuError('Not enough GPU memory for a texture')
        texture.setData(pixel_format, pixel_type, np.ascontiguousarray(data),
                        self._transfer)
        return texture

    def _drop_volume(self):
        if self._volume is not None:
            self._volume[1].destroy()
            self._volume = None

    def _drop_tables(self):
        if self._luts is not None:
            self._luts[1].destroy()
            self._luts[2].destroy()
            self._luts = None

    def _upload_volume(self, grid):
        if self._volume is not None and self._volume[0] is grid:
            return self._volume[1]
        self._drop_volume()
        nx, ny, nz = grid.shape
        if max(nx, ny, nz) > self.max_3d_texture_size:
            raise GpuError('The voxel grid exceeds the largest 3D texture of '
                           'the GPU ({} voxels)'.format(
                               self.max_3d_texture_size))
        T = QOpenGLTexture
        if grid.data.dtype == np.uint16:
            data = grid.data
            fmt, pixel_type = T.TextureFormat.R16U, T.PixelType.UInt16
        else:
            data = grid.data.astype(np.uint32, copy=False)
            fmt, pixel_type = T.TextureFormat.R32U, T.PixelType.UInt32
        texture = self._texture(T.Target.Target3D, fmt, (nx, ny, nz),
                                T.PixelFormat.Red_Integer, pixel_type, data)
        try:
            self._check('uploading the voxel grid')
        except Exception:
            texture.destroy()
            raise
        self._volume = (grid, texture)
        return texture

    def _upload_tables(self, tables):
        if self._luts is not None and self._luts[0] is tables:
            return self._luts[1], self._luts[2]
        self._drop_tables()
        n = len(tables.domain_index)
        rows = max(1, -(-n // LUT_WIDTH))
        if rows > self.max_texture_size:
            raise GpuError('The model has too many combinations of cells and '
                           'materials for the GPU')
        colors = np.zeros((rows * LUT_WIDTH, 4), np.float32)
        colors[:n] = tables.colors
        domains = np.zeros(rows * LUT_WIDTH, np.int32)
        domains[:n] = tables.domain_index
        T = QOpenGLTexture
        tex_colors = self._texture(
            T.Target.Target2D, T.TextureFormat.RGBA32F, (LUT_WIDTH, rows),
            T.PixelFormat.RGBA, T.PixelType.Float32,
            colors.reshape(rows, LUT_WIDTH, 4))
        try:
            tex_domains = self._texture(
                T.Target.Target2D, T.TextureFormat.R32I, (LUT_WIDTH, rows),
                T.PixelFormat.Red_Integer, T.PixelType.Int32,
                domains.reshape(rows, LUT_WIDTH))
        except Exception:
            tex_colors.destroy()
            raise
        self._luts = (tables, tex_colors, tex_domains)
        return tex_colors, tex_domains

    def _target(self, name, width, height, internal_format, extra=()):
        """Framebuffer object of a size, reused between frames"""
        entry = self._targets.get(name)
        if entry is not None and entry[0] == (width, height):
            return entry[1]
        self._targets.pop(name, None)
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setInternalTextureFormat(internal_format)
        fbo = QOpenGLFramebufferObject(width, height, fmt)
        for attachment_format in extra:
            fbo.addColorAttachment(width, height, attachment_format)
        if not fbo.isValid():
            raise GpuError('The GPU does not support the required render '
                           'targets')
        gl = self._gl
        for texture in fbo.textures():
            gl.glBindTexture(GL_TEXTURE_2D, texture)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        self._targets[name] = ((width, height), fbo)
        return fbo

    def _bind_texture(self, program, unit, name, texture):
        gl = self._gl
        gl.glActiveTexture(GL_TEXTURE0 + unit)
        if isinstance(texture, int):
            gl.glBindTexture(GL_TEXTURE_2D, texture)
        else:
            texture.bind()
        program.setUniformValue1i(name, unit)

    def _draw(self, fbo, width, height, buffers=1, bands=False):
        gl = self._gl
        fbo.bind()
        gl.glDrawBuffers(buffers, [GL_COLOR_ATTACHMENT0 + i
                                   for i in range(buffers)])
        gl.glViewport(0, 0, width, height)
        self._vao.bind()
        if bands:
            rows = max(1, BAND_PIXELS // max(1, width))
            gl.glEnable(GL_SCISSOR_TEST)
            try:
                for y in range(0, height, rows):
                    gl.glScissor(0, y, width, min(rows, height - y))
                    gl.glDrawArrays(GL_TRIANGLES, 0, 3)
                    gl.glFinish()
            finally:
                gl.glDisable(GL_SCISSOR_TEST)
        else:
            gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        self._vao.release()
        fbo.release()

    def _read(self, fbo, attachment, width, height, fmt, gl_type, channels,
              dtype):
        gl = self._gl
        fbo.bind()
        gl.glReadBuffer(GL_COLOR_ATTACHMENT0 + attachment)
        gl.glPixelStorei(GL_PACK_ALIGNMENT, 1)
        out = np.empty((height, width, channels), dtype)
        gl.glReadPixels(0, 0, width, height, fmt, gl_type, out)
        fbo.release()
        return out

    # Rendering

    def render(self, request, grid, tables, capability=CAPABILITY_EXTENDED,
               refine=True, shadows=True):
        """Render a preview of the 3D view from a voxel grid

        Parameters
        ----------
        request : openmc_plotter.render3d.RenderRequest
            Image to render
        grid : openmc_plotter.voxels.VoxelGrid
            Voxels of the model. The grid is uploaded to the GPU on first use
            and kept until another grid is passed.
        tables : openmc_plotter.voxels.DomainTables
            Colors and domains of the voxels for ``request.color_by``
        capability : str
            Capability of the ray tracer. With the basic ray tracer, previews
            are limited to the same features as the final images: perspective
            projections of opaque domains without per-pixel buffers.
        refine : bool
            Whether to smooth the surfaces between voxels
        shadows : bool
            Whether opaque surfaces cast shadows

        Returns
        -------
        openmc_plotter.render3d.RenderResult
            Post-processed image with ``source='gpu'``
        """
        start = time.perf_counter()
        extended = capability == CAPABILITY_EXTENDED
        camera = request.camera
        if camera.is_orthographic and not extended:
            camera = camera.copy()
            camera.set_projection(PERSPECTIVE)
        width = max(1, int(request.width))
        height = max(1, int(request.height))
        self._check_size(width, height)
        clip = request.clip_box if extended else None
        if clip is not None:
            clip_lower, clip_upper = _clip_vectors(clip)
        else:
            clip_lower, clip_upper = (-1e20,) * 3, (1e20,) * 3
        nx, ny, nz = grid.shape
        tan2 = 2.0 * math.tan(math.radians(camera.fov) / 2.0)
        uniforms = {
            'uDims': (nx, ny, nz),
            'uLower': grid.lower_left,
            'uUpper': grid.upper_right,
            'uVoxel': np.maximum(grid.voxel_size, 1e-6),
            'uEye': camera.eye,
            'uForward': camera.forward_vec,
            'uRight': camera.right_vec,
            'uUp': camera.up_vec,
            'uSize': (width, height),
            'uTan2': tan2,
            'uPixel': camera.ortho_width / width,
            'uOrtho': camera.is_orthographic,
            'uClip': clip is not None,
            'uClipLower': clip_lower,
            'uClipUpper': clip_upper,
            'uCutFaces': bool(request.show_cut_faces),
            'uLight': camera.light_position(request.light),
            'uDiffuse': min(1.0, max(0.0, float(request.diffuse_fraction))),
            'uBackground': to_rgb(request.background),
            'uMaxSteps': nx + ny + nz + 3,
            'uOpaque': not extended,
            'uRefine': bool(refine),
            'uShadows': bool(shadows),
        }

        depth = ids = stats = None
        with self._current():
            volume = self._upload_volume(grid)
            colors, domains = self._upload_tables(tables)
            march = self._target('march', width, height, GL_RGBA32F,
                                 (GL_RG32F, GL_RGBA16F))
            program = self._programs['march']
            program.bind()
            self._bind_texture(program, 0, 'uVolume', volume)
            self._bind_texture(program, 1, 'uColors', colors)
            self._bind_texture(program, 2, 'uDomains', domains)
            for name, value in uniforms.items():
                _set_uniform(program, name, value)
            self._draw(march, width, height, buffers=3, bands=True)
            program.release()
            self._check('ray marching')

            outputs = march.textures()
            inputs = {'uImage': outputs[0], 'uDepthDomain': outputs[1],
                      'uNormals': outputs[2]}
            effects = None
            if extended:
                raw = self._read(march, 1, width, height, GL_RG, GL_FLOAT, 2,
                                 np.float32)
                depth = raw[..., 0]
                depth = np.where(depth < 0.0, np.float32(np.inf), depth)
                index = np.rint(raw[..., 1]).astype(np.intp)
                np.clip(index, 0, len(tables.domain_ids) - 1, out=index)
                ids = tables.domain_ids[index]
                stats = depth_stats(depth, max_samples=DEPTH_SAMPLES)
                effects = request.effects()
            image = self._effects(True, inputs, effects, stats, camera,
                                  width, height, use_normals=True)

        return RenderResult(image=image, depth=depth, ids=ids, camera=camera,
                            width=width, height=height,
                            color_by=request.color_by, capability=capability,
                            final=request.final, scale=request.scale,
                            request_id=request.request_id,
                            epoch=request.epoch,
                            seconds=time.perf_counter() - start,
                            rays=width * height, source='gpu',
                            depth_stats=stats)

    def postprocess(self, result):
        """Apply the effects to a raw image of the ray tracer

        This is the GPU version of
        :func:`openmc_plotter.render3d.finish_postprocess`. The result is
        modified in place and returned.
        """
        if result.postprocessed:
            return result
        fx = result.request.effects()
        width, height = int(result.width), int(result.height)
        self._check_size(width, height)
        stats = result.depth_stats
        if stats is None:
            stats = depth_stats(result.depth)
        image = np.ascontiguousarray(np.asarray(result.image)[..., :3],
                                     dtype=np.uint8)
        depth = np.ascontiguousarray(result.depth, dtype=np.float32)
        ids = np.ascontiguousarray(result.ids, dtype=np.int32)
        normals = result.normals if fx['edges'] else None
        T = QOpenGLTexture
        with self._current():
            textures = []

            def upload(fmt, pixel_format, pixel_type, data):
                texture = self._texture(T.Target.Target2D, fmt,
                                        (width, height), pixel_format,
                                        pixel_type, data)
                textures.append(texture)
                return texture

            try:
                inputs = {
                    'uImage': upload(T.TextureFormat.RGB8_UNorm,
                                     T.PixelFormat.RGB, T.PixelType.UInt8,
                                     image),
                    'uDepth': upload(T.TextureFormat.R32F, T.PixelFormat.Red,
                                     T.PixelType.Float32, depth),
                    'uIds': upload(T.TextureFormat.R32I,
                                   T.PixelFormat.Red_Integer,
                                   T.PixelType.Int32, ids),
                }
                if normals is not None:
                    inputs['uNormals'] = upload(
                        T.TextureFormat.RGB32F, T.PixelFormat.RGB,
                        T.PixelType.Float32,
                        np.asarray(normals, dtype=np.float32))
                out = self._effects(False, inputs, fx, stats, result.camera,
                                    width, height,
                                    use_normals=normals is not None)
            finally:
                for texture in textures:
                    texture.destroy()
        result.image = out
        result.postprocessed = True
        result.normals = None
        result.request = None
        result.depth_stats = stats
        return result

    def _effects(self, gpu_source, inputs, fx, stats, camera, width, height,
                 use_normals):
        """Run the effect passes and read back the image as RGB uint8

        Without ``fx`` the image is only converted.
        """
        fx = fx or {}
        program = self._programs['effects_gpu' if gpu_source else 'effects']
        target = self._target('effects', width, height, GL_RGBA8)
        strength = min(1.0, max(0.0, float(fx.get('depth_strength', 0.0))))
        shade = (bool(fx.get('depth_shading')) and stats is not None and
                 stats.lo is not None and strength > 0.0)
        edges = bool(fx.get('edges')) and stats is not None
        sensitivity = min(1.0, max(0.0, float(fx.get('edge_sensitivity',
                                                     0.5))))
        uniforms = {
            'uSize': (width, height),
            'uShade': shade,
            'uFogScale': 0.7 * strength,
            'uLo': stats.lo if shade else 0.0,
            'uHi': stats.hi if shade else 1.0,
            'uBackground': to_rgb(fx.get('background'), (0, 0, 0)),
            'uLost': bool(fx.get('highlight_lost_rays')),
            'uEdges': edges,
            'uUseNormals': bool(use_normals),
            'uFar': stats.far if stats is not None else 1.0,
            'uCosMax': math.cos(math.radians(60.0 - 45.0 * sensitivity)),
            'uFactor': 20.0 - 18.0 * sensitivity,
            'uOrtho': camera.is_orthographic,
            'uPixel': camera.ortho_width / width,
            'uTan2W': 2.0 * math.tan(math.radians(camera.fov) / 2.0) / width,
        }
        program.bind()
        for unit, (name, texture) in enumerate(inputs.items()):
            self._bind_texture(program, unit, name, texture)
        for name, value in uniforms.items():
            _set_uniform(program, name, value)
        self._draw(target, width, height)
        program.release()

        if edges:
            outline = self._target('outline', width, height, GL_RGBA8)
            program = self._programs['outline']
            program.bind()
            self._bind_texture(program, 0, 'uSource', target.texture())
            _set_uniform(program, 'uSize', (width, height))
            _set_uniform(program, 'uRadius',
                         max(0, int(fx.get('edge_thickness', 1)) - 1))
            _set_uniform(program, 'uEdgeColor',
                         to_rgb(fx.get('edge_color'), (0, 0, 0)))
            self._draw(outline, width, height)
            program.release()
            target = outline
        rgba = self._read(target, 0, width, height, GL_RGBA,
                          GL_UNSIGNED_BYTE, 4, np.uint8)
        self._check('post-processing')
        return np.ascontiguousarray(rgba[..., :3])
