"""Bounded CUDA footprint accumulation with a verified CPU fallback.

The model retains the V4 finite spot, incident-area convention and exact
per-mirror beam inputs. CUDA accumulates independent azimuth / height tiles.
Only GPU devices assigned to this process are touched.
"""

from __future__ import annotations

import logging
import os
import queue

import numpy as np

from ..hami_v3.common import incident

LOG = logging.getLogger("hami.v5.optics")
GPU_MARGIN_KW = 0.012
MIN_FREE = 4 * 2**30
TILE = 256

KERNEL = r"""
extern "C" __global__ void flux(
 const float* __restrict__ mx, const float* __restrict__ my, const float* __restrict__ z0,
 const float* __restrict__ tx, const float* __restrict__ ty, const float* __restrict__ tz,
 const float* __restrict__ hr, const float* __restrict__ hx, const float* __restrict__ hy,
 const float* __restrict__ iv, const float* __restrict__ powR,
 const float* __restrict__ x, const float* __restrict__ y,
 const float* __restrict__ nx, const float* __restrict__ ny, const float* __restrict__ zs,
 float* output, int count, int na, int nz) {
    const int ai = blockIdx.x, zi = blockIdx.y * blockDim.y + threadIdx.y, group = blockIdx.z;
    const int lane = threadIdx.x;
    const float xg = x[ai], yg = y[ai], xn = nx[ai], yn = ny[ai];
    const float zg = zs[min(zi, nz - 1)];
    const int begin = group * 256 + lane;
    const int last = min(count, (group + 1) * 256);
    float sum = 0.f;
    for (int i = begin; i < last; i += 32) {
        const float cos = -(tx[i] * xn + ty[i] * yn);
        if (cos <= 0.f || powR[i] <= 0.f) continue;
        const float dx = xg - mx[i], dy = yg - my[i];
        const float u = hy[i] * dx - hx[i] * dy;
        const float expu = u * u * iv[i];
        if (expu > 40.f) continue;
        const float v = hr[i] * (zg - z0[i]) - tz[i] * (dx * hx[i] + dy * hy[i]);
        sum += cos * powR[i] * __expf(-expu - v * v * iv[i]);
    }
    for (int s = 16; s >= 1; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (!lane && zi < nz) output[(zi * na + ai) * gridDim.z + group] = sum;
}
"""


class Projector:
    """Validate float32 spatial error on all levels before use."""

    def __init__(self, grids):
        self.grids = grids
        self.enabled = False
        self.devices = queue.Queue()
        self.grid = {}
        self.checked = {}
        self.max_error = None
        self.usable = ()
        mode = os.getenv("HAMI_V5_GPU_OPTICS", "0")
        if mode not in ("auto", "1"):
            return
        try:
            import cupy as cp
            k = min(4, cp.cuda.runtime.getDeviceCount())
            self.cp = cp
            self.code = cp.RawKernel(KERNEL, "flux", options=("--std=c++11",))
            self.point_code = cp.RawKernel(POINT_KERNEL, "points")
            usable = []
            for d in range(k):
                with cp.cuda.Device(d):
                    free, total = cp.cuda.runtime.memGetInfo()
                    if free >= max(MIN_FREE, .30 * total):
                        cp.get_default_memory_pool().set_limit(size=384 * 2**20)
                        self.devices.put(d)
                        usable.append(d)
            self.usable = tuple(usable)
            self.enabled = bool(usable)
        except Exception:
            LOG.warning("CUDA optics not available. CPU projection unchanged", exc_info=True)

    def _grid(self, number, level):
        cp, grid = self.cp, self.grids[level]
        with cp.cuda.Device(number):
            data = self.grid.get((number, level))
            if data is None:
                _, na = grid.shape
                data = tuple(cp.asarray(x, dtype=cp.float32) for x in
                             (*grid.points[:na, :2].T, *grid.normals[:na, :2].T, grid.z))
                self.grid[number, level] = data
            return data

    def _eval(self, n, b, on, levels):
        cp = self.cp
        # Avoid wasting memory or GPU scheduling time on small deltas.
        idx = np.flatnonzero(on & (b.power > 0))
        if not len(idx):
            return tuple(np.zeros(len(self.grids[x].panel)) for x in levels)
        dx, dy, dz = np.ascontiguousarray(b.t[idx].T, dtype=np.float32)
        h = np.hypot(dx, dy)
        q = .5 / b.sigma[idx]**2
        m = np.ascontiguousarray(b.aim[idx].T, dtype=np.float32)
        g = np.ascontiguousarray(np.vstack((m, dx, dy, dz, h, dx / h, dy / h,
                                          q, b.power[idx] * q / (1000 * np.pi))), dtype=np.float32)
        with cp.cuda.Device(n):
            free, _ = cp.cuda.runtime.memGetInfo()
            if free < MIN_FREE:
                raise MemoryError("Insufficient free VRAM for another optical projection")
            values = cp.asarray(g)
            out = []
            groups = (len(idx) + TILE - 1) // TILE
            for level in levels:
                nz, na = self.grids[level].shape
                z = cp.empty((na * nz, groups), dtype=cp.float32)
                args = tuple(values[j] for j in range(len(g))) + self._grid(n, level)
                self.code((na, (nz + 7) // 8, groups), (32, 8), (*args, z,
                          np.int32(len(idx)), np.int32(na), np.int32(nz)))
                out.append(z.sum(axis=1, dtype=cp.float64).get())
            return tuple(out)

    def witness(self, grid, b, on):
        cpu = lambda: incident(b,grid,on)
        if not self.enabled or np.count_nonzero(on) < 480:
            return cpu()
        try:
            n = self.devices.get_nowait()
        except queue.Empty:
            return cpu()
        try:
            cp = self.cp
            ix = np.flatnonzero(on & (b.power>0))
            if not len(ix):
                return np.zeros(len(grid.panel))
            inv = .5 / b.sigma[ix]**2
            groups = (len(ix)+TILE-1)//TILE
            with cp.cuda.Device(n):
                arrs = tuple(cp.asarray(np.ascontiguousarray(x,dtype=float)) for x in
                             (b.aim[ix],b.t[ix],inv,b.power[ix]*inv/(np.pi*1000),grid.points,grid.normals))
                out = cp.empty((len(grid.panel),groups),dtype=cp.float64)
                self.point_code(out.shape,(32,),(*arrs,out,np.int32(len(ix))))
                values = out.sum(axis=1).get()
            if not np.isfinite(values).all():
                raise ArithmeticError("独立点通量无效")
            if (n,"points") not in self.checked:
                error = float(np.max(abs(values-cpu())))
                if error > 1.e-7:
                    raise ArithmeticError("独立点 CPU / CUDA 不一致")
                self.checked[n,"points"] = error
            return values
        except Exception:
            self.enabled = False
            LOG.warning("独立点 GPU 不可用，使用 CPU 直接投影",exc_info=True)
            return cpu()
        finally:
            self.devices.put(n)

    def project(self, b, on, levels, *, fast=True):
        cpu = lambda: tuple(incident(b, self.grids[j], on) for j in levels)
        if not self.enabled or not fast or np.count_nonzero(on) < 480:
            return cpu()
        try:
            n = self.devices.get_nowait()
        except queue.Empty:
            return cpu()
        try:
            result = self._eval(n, b, on, levels)
            pending = tuple(j for j in levels if (n, j) not in self.checked)
            if pending:
                reference = tuple(incident(b, self.grids[j], on) for j in pending)
                err = max(float(np.max(np.abs(a - result[levels.index(j)]))) for a, j in zip(reference, pending))
                self.max_error = err if self.max_error is None else max(self.max_error, err)
                if err > GPU_MARGIN_KW / 2:
                    raise ValueError("CUDA spatial comparison error " + str(err))
                self.checked.update({(n, j): err for j in pending})
            if not all(np.isfinite(q).all() for q in result):
                raise ValueError("GPU returned a non-finite optical sample")
            return result
        except Exception:
            self.enabled = False
            LOG.warning("CUDA projection guarded fallback. This and following frames use CPU", exc_info=True)
            return cpu()
        finally:
            self.devices.put(n)

# Scattered, zero-area samples cannot use the regular azimuth × z CUDA
# tiles. One warp per point × beam block. Use float64 even for the tails.
POINT_KERNEL = r"""
extern "C" __global__ void points(
 const double *a, const double *t, const double *iv, const double *power,
 const double *xyz, const double *nor, double *out, int count) {
    int j = blockIdx.x, lane = threadIdx.x, first = blockIdx.y*256;
    double sum = 0.;
    for(int i = first+lane; i < min(count,first+256); i += 32) {
        double tx=t[3*i],ty=t[3*i+1],tz=t[3*i+2];
        double c = -tx*nor[3*j]-ty*nor[3*j+1];
        if(c <= 0.) continue;
        double x=xyz[3*j]-a[3*i], y=xyz[3*j+1]-a[3*i+1], z=xyz[3*j+2]-a[3*i+2];
        double s=(x*tx+y*ty+z*tz);
        x-=s*tx; y-=s*ty; z-=s*tz;
        sum += c*power[i]*exp(-iv[i]*(x*x+y*y+z*z));
    }
    for(int s=16;s>0;s>>=1) sum+=__shfl_down_sync(0xffffffff,sum,s);
    if(!lane) out[j*gridDim.y+blockIdx.y]=sum;
}
"""
