"""Raises the frame rate of a video and cleans up and enlarges its picture, with NVIDIA's video models."""
import ctypes
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque, namedtuple
from fractions import Fraction
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOME = Path(os.environ.get("MOREFRAMES_HOME") or Path.home() / ".moreframes")
LOG = HOME / "ffmpeg.log"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
_sibling = Path(FFPROBE).with_name("ffmpeg.exe")
FFMPEG = str(_sibling) if _sibling.exists() else "ffmpeg"

# Files that only list other files (playlists, scripts) could open those, even on a stranger's network share.
ONLY = ["-format_whitelist", "mov,matroska,avi"]
STANDARD = [Fraction(n) for n in (24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 240)]
STANDARD += [f * 1000 / 1001 for f in STANDARD]
# How much red and blue count towards brightness.
SD, HD, UHD = (0.299, 0.114), (0.2126, 0.0722), (0.2627, 0.0593)
MATRICES = {"bt709": HD, "smpte170m": SD, "bt470bg": SD, "bt2020nc": UHD}
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
SNAP = 0.02  # closer than this to a real frame: use the real frame
CODECS = ("av1", "h264")
CLEAN = (0, 0.35, 0.65, 1.0)  # how strongly noise is removed: off, light, medium, strong
SIZES = {1080: "1080p", 1440: "1440p", 2160: "4K"}  # by the short side, so upright videos work too
# bytes from ffmpeg (or a pinned buffer), optional D2H ready event, GPU YUV, model input, and brightness at 90 and 720
Frame = namedtuple("Frame", "raw raw_event yuv rgb thumb detail")

_CUDA_SOURCE = rb"""
__device__ __forceinline__ float sample_bilinear(const float* __restrict__ m, int mw, int mh, float fx, float fy) {
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    if (x0 < 0) x0 = 0; else if (x0 >= mw) x0 = mw - 1;
    if (x1 < 0) x1 = 0; else if (x1 >= mw) x1 = mw - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= mh) y0 = mh - 1;
    if (y1 < 0) y1 = 0; else if (y1 >= mh) y1 = mh - 1;
    float v00 = m[y0 * mw + x0];
    float v01 = m[y0 * mw + x1];
    float v10 = m[y1 * mw + x0];
    float v11 = m[y1 * mw + x1];
    return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
}

extern "C" __global__ void yuv420_to_rgb10a2(
    const void* __restrict__ yuv_ptr,
    unsigned int* __restrict__ rgb,
    int w, int h, int is10,
    float kr, float kb, float k_cr, float k_cb, float inv_kg
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int n = w * h;
    int cw = w >> 1;
    int ch = h >> 1;
    const unsigned char* u8 = (const unsigned char*)yuv_ptr;
    const unsigned short* u16 = (const unsigned short*)yuv_ptr;
    float inv_unit = is10 ? 0.25f : 1.0f;
    float inv_219 = 1.0f / 219.0f;
    float inv_224 = 1.0f / 224.0f;

    auto load = [&](int idx) -> float {
        return (is10 ? (float)u16[idx] : (float)u8[idx]) * inv_unit;
    };

    float fx = 0.5f * (float)x - 0.25f;
    float fy = 0.5f * (float)y - 0.25f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = max(0, min(cw - 1, x0));
    x1 = max(0, min(cw - 1, x1));
    y0 = max(0, min(ch - 1, y0));
    y1 = max(0, min(ch - 1, y1));

    int u_off = n;
    int v_off = n + cw * ch;
    float u00 = (load(u_off + y0 * cw + x0) - 128.0f) * inv_224;
    float u01 = (load(u_off + y0 * cw + x1) - 128.0f) * inv_224;
    float u10 = (load(u_off + y1 * cw + x0) - 128.0f) * inv_224;
    float u11 = (load(u_off + y1 * cw + x1) - 128.0f) * inv_224;
    float cb = (1.0f - wy) * ((1.0f - wx) * u00 + wx * u01) + wy * ((1.0f - wx) * u10 + wx * u11);

    float v00 = (load(v_off + y0 * cw + x0) - 128.0f) * inv_224;
    float v01 = (load(v_off + y0 * cw + x1) - 128.0f) * inv_224;
    float v10 = (load(v_off + y1 * cw + x0) - 128.0f) * inv_224;
    float v11 = (load(v_off + y1 * cw + x1) - 128.0f) * inv_224;
    float cr = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);

    float Y = (load(y * w + x) - 16.0f) * inv_219;
    float R = Y + k_cr * cr;
    float B = Y + k_cb * cb;
    float G = (Y - kr * R - kb * B) * inv_kg;

    int ri = (int)rintf(fminf(fmaxf(R, 0.0f), 1.0f) * 1023.0f);
    int gi = (int)rintf(fminf(fmaxf(G, 0.0f), 1.0f) * 1023.0f);
    int bi = (int)rintf(fminf(fmaxf(B, 0.0f), 1.0f) * 1023.0f);
    rgb[y * w + x] = (unsigned int)ri | ((unsigned int)gi << 10) | ((unsigned int)bi << 20) | 0xC0000000u;
}

extern "C" __global__ void rgb10a2_to_yuv420(
    const unsigned int* __restrict__ rgb, int rgb_pitch,
    const void* __restrict__ orig_ptr,
    void* __restrict__ out_ptr,
    const float* __restrict__ m1, int m1w, int m1h,
    const float* __restrict__ m2, int m2w, int m2h,
    int w, int h, int is10,
    float kr, float kg, float kb, float inv_cb, float inv_cr
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cw = w >> 1;
    int ch = h >> 1;
    if (cx >= cw || cy >= ch) return;

    const unsigned char* orig_u8 = (const unsigned char*)orig_ptr;
    const unsigned short* orig_u16 = (const unsigned short*)orig_ptr;
    unsigned char* out_u8 = (unsigned char*)out_ptr;
    unsigned short* out_u16 = (unsigned short*)out_ptr;

    float unit = is10 ? 4.0f : 1.0f;
    float max_v = is10 ? 1023.0f : 255.0f;
    float inv_1023 = 1.0f / 1023.0f;
    int n = w * h;
    int x0 = cx << 1;
    int y0 = cy << 1;

    float cb_sum = 0.0f;
    float cr_sum = 0.0f;

    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        int py = y0 + dy;
        int rgb_row = py * rgb_pitch + x0;
        int y_row = py * w + x0;
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            int px = x0 + dx;
            unsigned int p = rgb[rgb_row + dx];
            float r = (float)(p & 1023u) * inv_1023;
            float g = (float)((p >> 10) & 1023u) * inv_1023;
            float b = (float)((p >> 20) & 1023u) * inv_1023;
            float Y = kr * r + kg * g + kb * b;
            cb_sum += (b - Y) * inv_cb;
            cr_sum += (r - Y) * inv_cr;
            float yv = rintf((Y * 219.0f + 16.0f) * unit);
            if (m1 != nullptr) {
                float mv = sample_bilinear(m1, m1w, m1h, ((float)px + 0.5f) * ((float)m1w / (float)w) - 0.5f,
                                                         ((float)py + 0.5f) * ((float)m1h / (float)h) - 0.5f);
                if (m2 != nullptr) {
                    float mv2 = sample_bilinear(m2, m2w, m2h, ((float)px + 0.5f) * ((float)m2w / (float)w) - 0.5f,
                                                              ((float)py + 0.5f) * ((float)m2h / (float)h) - 0.5f);
                    if (mv2 > mv) mv = mv2;
                }
                float orig = is10 ? (float)orig_u16[y_row + dx] : (float)orig_u8[y_row + dx];
                yv = rintf(orig * mv + yv * (1.0f - mv));
            }
            yv = fminf(fmaxf(yv, 0.0f), max_v);
            if (is10) out_u16[y_row + dx] = (unsigned short)yv;
            else out_u8[y_row + dx] = (unsigned char)yv;
        }
    }
    float cb = rintf(((cb_sum * 0.25f) * 224.0f + 128.0f) * unit);
    float cr = rintf(((cr_sum * 0.25f) * 224.0f + 128.0f) * unit);
    int cidx = cy * cw + cx;
    int u_idx = n + cidx;
    int v_idx = n + cw * ch + cidx;
    if (m1 != nullptr) {
        float mv = sample_bilinear(m1, m1w, m1h, ((float)cx + 0.5f) * ((float)m1w / (float)cw) - 0.5f,
                                                 ((float)cy + 0.5f) * ((float)m1h / (float)ch) - 0.5f);
        if (m2 != nullptr) {
            float mv2 = sample_bilinear(m2, m2w, m2h, ((float)cx + 0.5f) * ((float)m2w / (float)cw) - 0.5f,
                                                      ((float)cy + 0.5f) * ((float)m2h / (float)ch) - 0.5f);
            if (mv2 > mv) mv = mv2;
        }
        float orig_u = is10 ? (float)orig_u16[u_idx] : (float)orig_u8[u_idx];
        float orig_v = is10 ? (float)orig_u16[v_idx] : (float)orig_u8[v_idx];
        cb = rintf(orig_u * mv + cb * (1.0f - mv));
        cr = rintf(orig_v * mv + cr * (1.0f - mv));
    }
    cb = fminf(fmaxf(cb, 0.0f), max_v);
    cr = fminf(fmaxf(cr, 0.0f), max_v);
    if (is10) {
        out_u16[u_idx] = (unsigned short)cb;
        out_u16[v_idx] = (unsigned short)cr;
    } else {
        out_u8[u_idx] = (unsigned char)cb;
        out_u8[v_idx] = (unsigned char)cr;
    }
}

__device__ __forceinline__ int find_root(volatile int* parent, int x) {
    while (true) {
        int p = parent[x];
        if (p == x) return x;
        x = p;
    }
}

__device__ __forceinline__ void unite(volatile int* parent, int a, int b) {
    while (true) {
        a = find_root(parent, a);
        b = find_root(parent, b);
        if (a == b) return;
        if (a < b) { int t = a; a = b; b = t; }
        int old = atomicCAS((int*)&parent[b], b, a);
        if (old == b) return;
    }
}

extern "C" __global__ void ccl_init(const float* __restrict__ spots, int* __restrict__ parent, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parent[i] = (spots[i] > 0.0f) ? i : -1;
}

extern "C" __global__ void ccl_union(const float* __restrict__ spots, volatile int* parent, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    if (spots[idx] <= 0.0f) return;
    if (x + 1 < w && spots[idx + 1] > 0.0f) unite(parent, idx, idx + 1);
    if (y + 1 < h) {
        int row = idx + w;
        if (x > 0 && spots[row - 1] > 0.0f) unite(parent, idx, row - 1);
        if (spots[row] > 0.0f) unite(parent, idx, row);
        if (x + 1 < w && spots[row + 1] > 0.0f) unite(parent, idx, row + 1);
    }
}

extern "C" __global__ void ccl_flatten(volatile int* parent, float* __restrict__ labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = parent[i];
    labels[i] = (p < 0) ? 0.0f : (float)(find_root(parent, i) + 1);
}

extern "C" __global__ void calm_accum(
    const float* __restrict__ around, const float* __restrict__ share,
    float* __restrict__ sums, int* __restrict__ cnts, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int lab = (int)around[i];
    if (lab > 0) {
        atomicAdd(&sums[lab], share[i]);
        atomicAdd(&cnts[lab], 1);
    }
}

extern "C" __global__ void calm_apply(
    const float* __restrict__ spots, const float* __restrict__ labels,
    const float* __restrict__ sums, const int* __restrict__ cnts,
    float* __restrict__ out, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = spots[i];
    if (s > 0.0f) {
        int lab = (int)labels[i];
        int c = cnts[lab];
        out[i] = (c > 0 && (sums[lab] / (float)c) < 0.1f) ? s : 0.0f;
    } else {
        out[i] = 0.0f;
    }
}
"""

_kernels_lock = threading.Lock()
_kernels_state = [False, None]  # [initialized, _CudaKernels | None]


class _CudaKernels:
    """Single-pass CUDA kernels compiled once via PyTorch's bundled NVRTC."""

    def __init__(self):
        import torch
        torch.zeros(1, device="cuda")  # ensure CUDA context is active before cuModuleLoadData
        tlib = Path(torch.__file__).parent / "lib"
        dlls = sorted(p for p in tlib.glob("*nvrtc64_*.dll") if ".alt." not in p.name)
        if not dlls:
            dlls = sorted(tlib.glob("*nvrtc64_*.dll"))
        if not dlls:
            raise RuntimeError("nvrtc not found")
        nvrtc = ctypes.CDLL(str(dlls[0]))
        cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")

        nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                                             ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

        prog = ctypes.c_void_p()
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _CUDA_SOURCE, b"moreframes.cu", 0, None, None) != 0:
            raise RuntimeError("nvrtcCreateProgram failed")
        try:
            opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_80", b"--fmad=false")
            if nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
                raise RuntimeError("nvrtcCompileProgram failed")
            ptx_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx = ctypes.create_string_buffer(ptx_sz.value)
            nvrtc.nvrtcGetPTX(prog, ptx)
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        mod = ctypes.c_void_p()
        if cuda.cuModuleLoadData(ctypes.byref(mod), ptx) != 0:
            raise RuntimeError("cuModuleLoadData failed")
        self._cuda, self._mod, self._fns = cuda, mod, {}
        for name in (b"yuv420_to_rgb10a2", b"rgb10a2_to_yuv420",
                     b"ccl_init", b"ccl_union", b"ccl_flatten", b"calm_accum", b"calm_apply"):
            fn = ctypes.c_void_p()
            if cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name) != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed")
            self._fns[name.decode()] = fn

    def _launch(self, name, grid, block, *values):
        import torch
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        args = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        if self._cuda.cuLaunchKernel(self._fns[name], grid[0], grid[1], 1, block[0], block[1], 1, 0, stream, args, None) != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed")

    def to_rgb(self, yuv, out, w, h, is10, kr, kb):
        self._launch(
            "yuv420_to_rgb10a2", ((w + 15) // 16, (h + 15) // 16), (16, 16),
            ctypes.c_uint64(yuv.data_ptr()), ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(is10),
            ctypes.c_float(kr), ctypes.c_float(kb),
            ctypes.c_float(2 * (1 - kr)), ctypes.c_float(2 * (1 - kb)), ctypes.c_float(1 / (1 - kr - kb)),
        )

    def to_yuv(self, rgb, out, w, h, is10, kr, kb, orig=None, masks=()):
        m1 = masks[0].contiguous() if len(masks) > 0 else None
        m2 = masks[1].contiguous() if len(masks) > 1 else None
        self._launch(
            "rgb10a2_to_yuv420", ((w // 2 + 15) // 16, (h // 2 + 15) // 16), (16, 16),
            ctypes.c_uint64(rgb.data_ptr()), ctypes.c_int(rgb.stride(0)),
            ctypes.c_uint64(orig.data_ptr() if orig is not None else 0),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(m1.data_ptr() if m1 is not None else 0),
            ctypes.c_int(m1.shape[-1] if m1 is not None else 0), ctypes.c_int(m1.shape[-2] if m1 is not None else 0),
            ctypes.c_uint64(m2.data_ptr() if m2 is not None else 0),
            ctypes.c_int(m2.shape[-1] if m2 is not None else 0), ctypes.c_int(m2.shape[-2] if m2 is not None else 0),
            ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(is10),
            ctypes.c_float(kr), ctypes.c_float(1 - kr - kb), ctypes.c_float(kb),
            ctypes.c_float(1 / (2 - 2 * kb)), ctypes.c_float(1 / (2 - 2 * kr)),
        )

    def ccl(self, spots):
        import torch
        sp = spots.contiguous()
        h, w = sp.shape[-2:]
        n = h * w
        parent = torch.empty(n, dtype=torch.int32, device=sp.device)
        labels = torch.empty_like(sp)
        p_sp, p_par, p_lab = ctypes.c_uint64(sp.data_ptr()), ctypes.c_uint64(parent.data_ptr()), ctypes.c_uint64(labels.data_ptr())
        cn, cw, ch = ctypes.c_int(n), ctypes.c_int(w), ctypes.c_int(h)
        self._launch("ccl_init", ((n + 255) // 256, 1), (256, 1), p_sp, p_par, cn)
        self._launch("ccl_union", ((w + 15) // 16, (h + 15) // 16), (16, 16), p_sp, p_par, cw, ch)
        self._launch("ccl_flatten", ((n + 255) // 256, 1), (256, 1), p_par, p_lab, cn)
        return labels

    def calm_filter(self, spots, labels, around, share):
        import torch
        sp, lab, ar, sh = spots.contiguous(), labels.contiguous(), around.contiguous(), share.contiguous()
        n = sp.numel()
        sums = torch.zeros(n + 1, dtype=torch.float32, device=sp.device)
        cnts = torch.zeros(n + 1, dtype=torch.int32, device=sp.device)
        out = torch.empty_like(sp)
        cn = ctypes.c_int(n)
        grid = ((n + 255) // 256, 1)
        self._launch("calm_accum", grid, (256, 1),
                     ctypes.c_uint64(ar.data_ptr()), ctypes.c_uint64(sh.data_ptr()),
                     ctypes.c_uint64(sums.data_ptr()), ctypes.c_uint64(cnts.data_ptr()), cn)
        self._launch("calm_apply", grid, (256, 1),
                     ctypes.c_uint64(sp.data_ptr()), ctypes.c_uint64(lab.data_ptr()),
                     ctypes.c_uint64(sums.data_ptr()), ctypes.c_uint64(cnts.data_ptr()),
                     ctypes.c_uint64(out.data_ptr()), cn)
        return out


def _cuda_kernels():
    if _kernels_state[0]:
        return _kernels_state[1]
    with _kernels_lock:
        if not _kernels_state[0]:
            try:
                _kernels_state[1] = _CudaKernels()
            except Exception:
                _kernels_state[1] = None
            _kernels_state[0] = True
    return _kernels_state[1]


class _PinnedBuf:
    """Reference-counted pinned host buffer shared safely between reader, GPU DMA, writer and snapshots."""

    __slots__ = ("tensor", "view", "recycle_event", "_pool", "_refs", "_lock")

    def __init__(self, tensor, pool):
        self.tensor = tensor
        self.view = memoryview(tensor.numpy()).cast("B")
        self.recycle_event = None
        self._pool = pool
        self._refs = 1
        self._lock = threading.Lock()

    def retain(self):
        with self._lock:
            self._refs += 1
        return self

    def release(self):
        with self._lock:
            self._refs -= 1
            done = self._refs == 0
        if done and self._pool is not None:
            self._pool.put(self.tensor, self.recycle_event)
            self._pool = None


class _PinnedPool:
    """Reuses pinned host tensors so ffmpeg pipe I/O avoids per-frame allocations and blocking copies."""

    def __init__(self, elems, torch_dtype, max_cached=16):
        self._elems, self._dtype, self._max = elems, torch_dtype, max_cached
        self._free, self._lock, self._closed = deque(), threading.Lock(), False

    def acquire(self):
        import torch
        item = None
        with self._lock:
            if self._free:
                item = self._free.popleft()
        if item is not None:
            tensor, ev = item
            if ev is not None:
                ev.synchronize()
            return _PinnedBuf(tensor, self)
        return _PinnedBuf(torch.empty(self._elems, dtype=self._dtype, pin_memory=True), self)

    def put(self, tensor, ev):
        with self._lock:
            if not self._closed and len(self._free) < self._max:
                self._free.append((tensor, ev))

    def close(self):
        with self._lock:
            self._closed = True
            self._free.clear()


class Failed(Exception):
    """Message is shown to the user as is."""


class Cancelled(Exception):
    pass


def run(*command, **options):
    """Runs a program without a console window and returns what it printed."""
    return subprocess.run(command, capture_output=True, creationflags=NO_WINDOW, **options).stdout


def probe(path):
    data = json.loads(run(FFPROBE, "-v", "error", *ONLY, "-show_streams", "-show_format", "-of", "json", str(path)) or b"{}")
    streams, fmt = data.get("streams", []), data.get("format", {})
    v = next((s for s in streams if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")), None)
    duration = float((v or {}).get("duration") or fmt.get("duration") or 0)
    if not v or not duration or v.get("avg_frame_rate", "0/0").startswith("0"):
        raise Failed("This file is not a video I can read.")

    avg, nominal = Fraction(v["avg_frame_rate"]), Fraction(v["r_frame_rate"])
    fps = nominal if abs(nominal - avg) < avg * Fraction(1, 50) else avg
    nearest = min(STANDARD, key=lambda s: abs(s - fps))
    if abs(nearest - fps) < 0.005:
        fps = nearest

    w, h, sar = v["width"], v["height"], v.get("sample_aspect_ratio", "1:1").replace(":", "/")
    turn = next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d), 0)
    if abs(round(turn)) % 180 == 90:  # ffmpeg turns phone clips upright while decoding
        w, h, sar = h, w, "/".join(reversed(sar.split("/")))
    return {
        "codec": v.get("codec_name", "?"), "size": int(fmt.get("size", 0)),
        "path": str(path), "width": w // 2 * 2, "height": h // 2 * 2, "fps": fps, "duration": duration,
        "sar": None if sar in ("1/1", "0/1", "1/0", "N/A") else sar,
        "ten_bit": "10" in v.get("pix_fmt", "") or "12" in v.get("pix_fmt", ""),
        "range": "pc" if v.get("color_range") == "pc" else "tv",
        "matrix": MATRICES.get(v.get("color_space"), HD if min(w, h) >= 720 else SD),
        "hdr": v.get("color_transfer") in ("smpte2084", "arib-std-b67"),
        "tags": {k: v[k] for k in ("color_space", "color_primaries", "color_transfer")
                 if v.get(k) not in (None, "unknown", "reserved", "gbr")},
        "audio": [s["codec_name"] for s in streams if s["codec_type"] == "audio" and "codec_name" in s],
    }


def poster(info, at, width, height):
    """One JPEG frame of the clip, shrunk to fit into width x height."""
    return run(FFMPEG, "-v", "error", "-ss", f"{at:.3f}", *ONLY, "-i", info["path"], "-frames:v", "1", "-vf",
               f"scale='min({int(width)},iw)':'min({int(height)},ih)':force_original_aspect_ratio=decrease",
               "-f", "mjpeg", "-q:v", "3", "-")


def target_rate(src, wanted):
    """60 means 59.94 for a 23.976/29.97/59.94 clip, so new frames land evenly between the real ones."""
    ntsc = src.denominator % 1001 == 0
    return Fraction(wanted) * (Fraction(1000, 1001) if ntsc else 1)


def make_plan(info, wanted):
    """Fills in and checks what the user asked for.

    `wanted` may hold fps (0 keeps the frame rate), size (0 keeps it, or a key of SIZES), clean (0-3), codec, and
    start and end in seconds. Returns it with the output's rate, picture and name.
    """
    p = {"fps": 0, "size": 0, "clean": 0, "codec": "av1", "start": 0, "end": 0, **wanted}
    if p["codec"] not in CODECS or p["size"] not in (0, *SIZES) or p["clean"] not in range(len(CLEAN)):
        raise Failed("These settings are not valid.")
    if info["hdr"] and (p["size"] or p["clean"]):
        raise Failed("Clean-up and a larger size work only with SDR video. This one is HDR.")
    p["start"] = max(0, float(p["start"]))
    p["end"] = min(info["duration"], float(p["end"]) or info["duration"])
    if p["end"] - p["start"] < 0.1:
        raise Failed("The selected part is too short.")
    p["rate"] = target_rate(info["fps"], int(p["fps"])) if p["fps"] else info["fps"]
    if p["rate"] < info["fps"] or p["rate"] > 240:
        raise Failed("The new frame rate has to be higher than the original one, up to 240.")
    short = min(info["width"], info["height"])
    if p["size"] <= short:
        p["size"] = 0
    out = p["picture"] = {**info, "duration": p["end"] - p["start"]}
    if p["size"]:  # steps of 8, so that 854x480 becomes 1920x1080 and not 1922x1080
        out["width"], out["height"] = (round(info[k] * (p["size"] / short) / 8) * 8 for k in ("width", "height"))
    if max(out["width"], out["height"]) > 8192:
        raise Failed("The result would be wider than 8192 pixels, which the graphics card cannot encode.")
    if p["size"] and "color_space" not in info["tags"]:
        # Players guess the colours of an unmarked video from its size, so a larger one would change colour.
        out["tags"] = {**info["tags"], "color_space": "bt709" if info["matrix"] == HD else "smpte170m"}
    p["name"] = " ".join(filter(None, (f"{p['fps']}fps" if p["fps"] else "", SIZES.get(p["size"], ""),
                                       "clean" if p["clean"] else ""))) or "cut"
    return p


def part_path(out):
    """The name of the result while it is being written."""
    return out.with_name(out.stem + ".part")


def output_path(path, name):
    p = Path(path)
    out, n = p.with_name(f"{p.stem} - {name}.mp4"), 2
    while out.exists() or part_path(out).exists():
        out, n = p.with_name(f"{p.stem} - {name} ({n}).mp4"), n + 1
    return out


def output_codec(info, rate, codec):
    """H.264 plays everywhere, but stops at 8 bits and about 4K60. Past that, HEVC takes its place."""
    big = max(info["width"], info["height"]) > 4096 or info["width"] * info["height"] * rate > 4096 * 2176 * 60
    return "hevc" if codec == "h264" and (info["ten_bit"] or big) else codec


def pixel_format(info):
    return "yuv420p10le" if info["ten_bit"] else "yuv420p"


def cut(plan):
    """ffmpeg's options for reading only the selected part."""
    return ["-ss", f"{plan['start']:.3f}", "-t", f"{plan['end'] - plan['start']:.3f}"]


def decode_command(info, *cut):
    vf = f"fps={info['fps']}:start_time=0,crop=trunc(iw/2)*2:trunc(ih/2)*2"
    if info["range"] == "pc":
        vf += ",scale=in_range=pc:out_range=tv"
    return [FFMPEG, "-v", "error", *cut, *ONLY, "-i", info["path"], "-map", "0:V:0", "-an", "-sn",
            "-vf", f"{vf},format={pixel_format(info)}", "-f", "rawvideo", "-"]


def encode_command(info, rate, out, codec, *cut):
    w, h = info["width"], info["height"]
    video = {"av1": ["-c:v", "av1_nvenc", "-cq", "30"], "h264": ["-c:v", "h264_nvenc", "-cq", "23"],
             "hevc": ["-c:v", "hevc_nvenc", "-tag:v", "hvc1", "-cq", "23"]}[output_codec(info, rate, codec)]
    audio = "copy" if set(info["audio"]) <= MP4_AUDIO else "aac"
    names = {"color_space": "colorspace", "color_primaries": "color_primaries", "color_transfer": "color_trc"}
    vf = "setparams=" + ":".join(["range=tv", *(f"{names[k]}={v}" for k, v in info["tags"].items())])
    if info["ten_bit"]:
        vf += ",format=p010le"
    if info["sar"]:
        vf += f",setsar={info['sar']}"
    return [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pixel_format(info), "-s", f"{w}x{h}",
            "-r", str(rate), "-i", "-", *cut, *ONLY, "-i", info["path"], "-map", "0:v", "-map", "1:a?",
            "-map_metadata", "1", "-vf", vf, *video, "-preset", "p6", "-rc", "vbr", "-b:v", "0", "-spatial-aq", "1",
            "-c:a", audio, *(["-b:a", "256k"] if audio == "aac" else []),
            "-movflags", "+faststart", "-f", "mp4", str(out)]


def pack(rgb):
    """Red, green and blue (0-1023) as the packed 10-bit pixels the model takes."""
    import torch
    r, g, b = rgb
    return (r | g << 10 | b << 20 | -1 << 30).view(torch.uint32)  # the top two bits are set


def unpack(packed):
    import torch
    packed = packed.view(torch.int32)  # 64 bits would take twice the memory and time
    return torch.stack([(packed >> s) & 1023 for s in (0, 10, 20)])


class Colors:
    """Converts raw YUV 4:2:0 frames to the packed 10-bit RGB the model takes, and back, on the GPU.

    Only generated frames go through this; original frames are written byte for byte.
    ffmpeg's own conversion dithers, which showed up as a dotted pattern in dark scenes.
    """

    def __init__(self, info):
        self.w, self.h = info["width"], info["height"]
        self.kr, self.kb = info["matrix"]
        self.ten_bit = bool(info["ten_bit"])
        self.dtype, self.unit = ("uint16", 4) if self.ten_bit else ("uint8", 1)
        self.elems = self.w * self.h * 3 // 2
        self.size = self.elems * (2 if self.ten_bit else 1)

    @property
    def torch_dtype(self):
        import torch
        return getattr(torch, self.dtype)

    def load_raw(self, raw):
        """A raw frame on the GPU in its native uint8/uint16 format (async when `raw` is pinned)."""
        import numpy as np
        import torch
        if isinstance(raw, _PinnedBuf):
            return raw.tensor.to("cuda", non_blocking=True)
        if isinstance(raw, torch.Tensor):
            return raw.to("cuda", non_blocking=raw.is_pinned())
        return torch.from_numpy(np.frombuffer(raw, self.dtype)).cuda()

    def load(self, raw):
        """A raw frame as numbers on the GPU. `raw` has to be writable, or torch complains."""
        return self.load_raw(raw).float()

    def dump(self, x):
        import torch
        out = x if x.dtype == self.torch_dtype else x.round().to(self.torch_dtype)
        return memoryview(out.cpu().numpy()).cast("B")

    def frame(self, raw):
        yuv = self.load_raw(raw)
        return Frame(raw, None, yuv, self.to_rgb(yuv), *self.brightness(yuv))

    def brightness(self, x):
        """The frame's brightness (16-235), shrunk to a short side of 90 and of at most 720 pixels.

        Levels outside 16-235 look the same as the limit, so an empty frame has to come out as one flat level.
        """
        import torch
        import torch.nn.functional as F
        y_raw = x[:self.w * self.h].view(1, 1, self.h, self.w)
        if x.dtype == torch.uint8:
            y = y_raw.clamp(16, 235).float()
        elif self.unit == 1:
            y = y_raw.float().clamp(16, 235)
        else:
            y = (y_raw.float() * (1.0 / self.unit)).clamp_(16, 235)
        short = min(self.w, self.h)
        th, tw = max(1, round(self.h * 90 / short)), max(1, round(self.w * 90 / short))
        ds = min(720, short) / short
        dh, dw = max(1, round(self.h * ds)), max(1, round(self.w * ds))
        detail = y if (dh == self.h and dw == self.w) else F.interpolate(y, (dh, dw), mode="area")
        if self.h % dh == 0 and self.w % dw == 0 and dh % th == 0 and dw % tw == 0:
            thumb = F.avg_pool2d(detail, (dh // th, dw // tw))
        else:
            thumb = F.interpolate(y, (th, tw), mode="area")
        return [thumb, detail]

    def to_rgb(self, x):
        import torch
        import torch.nn.functional as F
        w, h, n = self.w, self.h, self.w * self.h
        kernels = _cuda_kernels()
        if kernels is not None and x.dtype == self.torch_dtype and x.is_contiguous():
            out = torch.empty((h, w), dtype=torch.uint32, device=x.device)
            kernels.to_rgb(x, out, w, h, 1 if self.ten_bit else 0, self.kr, self.kb)
            return out
        xf = x.float()
        if self.unit != 1:
            xf = xf / self.unit
        y = (xf[:n].view(h, w) - 16) / 219
        c = (xf[n:].view(1, 2, h // 2, w // 2) - 128) / 224
        cb, cr = F.interpolate(c, scale_factor=2, mode="bilinear")[0]
        r, b = y + 2 * (1 - self.kr) * cr, y + 2 * (1 - self.kb) * cb
        g = (y - self.kr * r - self.kb * b) / (1 - self.kr - self.kb)
        return pack((torch.stack((r, g, b)).clamp(0, 1) * 1023).round().int())

    def to_yuv_raw(self, packed, orig=None, masks=(), out=None):
        """Packed RGB10A2 to native uint8/uint16 YUV 4:2:0 on GPU, optionally keeping original pixels under `masks`."""
        import torch
        kernels = _cuda_kernels()
        if kernels is not None and len(masks) <= 2 and (orig is None or orig.dtype == self.torch_dtype):
            if out is None:
                out = torch.empty(self.elems, dtype=self.torch_dtype, device=packed.device)
            kernels.to_yuv(packed, out, self.w, self.h, 1 if self.ten_bit else 0,
                           self.kr, self.kb, orig=orig if masks else None, masks=masks)
            return out
        frame = self.to_yuv(packed.contiguous())
        if masks:
            frame = self.keep(orig, frame, *masks)
        res = frame.round().clamp_(0, 1023 if self.ten_bit else 255).to(self.torch_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def to_yuv(self, packed):
        import torch
        import torch.nn.functional as F
        r, g, b = unpack(packed).float() / 1023
        y = self.kr * r + (1 - self.kr - self.kb) * g + self.kb * b
        c = F.avg_pool2d(torch.stack(((b - y) / (2 - 2 * self.kb), (r - y) / (2 - 2 * self.kr)))[None], 2)
        flat = torch.cat(((y * 219 + 16).flatten(), (c * 224 + 128).flatten()))
        return (flat * self.unit).round()

    def keep(self, original, generated, *masks):
        """The generated frame with the original pixels where any of the masks is 1."""
        import torch
        import torch.nn.functional as F
        a = original.float() if isinstance(original, torch.Tensor) and original.is_cuda else self.load(original)
        y, c = (torch.stack([F.interpolate(m, size, mode="bilinear").flatten() for m in masks]).amax(0)
                for size in ((self.h, self.w), (self.h // 2, self.w // 2)))
        m = torch.cat((y, c, c))
        return a * m + generated * (1 - m)


class Enhancer:
    """Cleans up and enlarges raw frames with NVIDIA Video Super Resolution, before any frames are generated.

    That order is quicker, because only the original frames are processed, and the generated ones then come from a
    clean picture.
    """

    def __init__(self, info, plan, stream=None):
        from nvvfx import ImageEncoding, QualityLevel, VideoSuperRes
        self.source, self.target, self.effects = Colors(info), Colors(plan["picture"]), []
        self._stream_ptr = stream.cuda_stream if stream is not None else 0
        steps = [("DENOISE_ULTRA", CLEAN[plan["clean"]], self.source)] if plan["clean"] else []
        if plan["size"]:  # the high-bitrate model leaves grain alone, the usual one also removes compression blocks
            steps.append(("ULTRA" if plan["clean"] else "HIGHBITRATE_ULTRA", 1.0, self.target))
        try:
            for quality, strength, size in steps:
                fx = VideoSuperRes(quality=QualityLevel[quality], strength=strength, image_encoding=ImageEncoding.RGB10A2)
                self.effects.append(fx)
                fx.output_width, fx.output_height = size.w, size.h
                fx.load(stream_ptr=self._stream_ptr)
        except Exception as e:
            self.close()
            raise Failed(f"The graphics card could not start the clean-up model. ({e})") from e

    def run_gpu(self, raw_gpu, copy_rgb=False):
        """Runs VSR on an already-uploaded native YUV tensor on this enhancer's stream."""
        import torch
        x = self.source.to_rgb(raw_gpu)
        last = len(self.effects) - 1
        for i, fx in enumerate(self.effects):
            x = torch.from_dlpack(fx.run(x, non_blocking=True, stream_ptr=self._stream_ptr).image)
            if i < last and not x.is_contiguous():
                x = x.contiguous()
        if copy_rgb:
            return x.clone() if x.is_contiguous() else x.contiguous()
        return x

    def rgb(self, raw):
        return self.run_gpu(self.source.load_raw(raw), copy_rgb=True)

    def __call__(self, raw):
        return self.target.dump(self.target.to_yuv_raw(self.run_gpu(self.source.load_raw(raw))))

    def close(self):
        for fx in self.effects:
            fx.close()


def png(packed, width, height, center=None):
    """A packed frame as PNG: shrunk to fit into width x height, or that many pixels cut out around `center`."""
    import struct
    import zlib
    import torch
    import torch.nn.functional as F
    x = unpack(packed)[None].float()
    h, w = x.shape[-2:]
    if center:
        cw, ch = min(width, w), min(height, h)
        left, top = (max(0, min(n - c, round(at * n - c / 2))) for at, n, c in ((center[0], w, cw), (center[1], h, ch)))
        x = x[..., top:top + ch, left:left + cw]
    elif (scale := min(width / w, height / h)) < 1:
        x = F.interpolate(x, (max(1, round(h * scale)), max(1, round(w * scale))), mode="area")
    x = (x[0] * 255 / 1023).round().byte().permute(1, 2, 0)
    h, w = x.shape[:2]
    rows = torch.cat((torch.zeros(h, 1, dtype=torch.uint8), x.reshape(h, -1).cpu()), 1).numpy().tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


def compare(info, enhancer, at, width, height, center):
    """The same frame before and after the enhancer, as two PNGs, and the spot where they differ most.

    See `png` for the size and `center`. The spot is [x, y] from 0 to 1, ready to be a `center`.
    """
    import torch.nn.functional as F
    raw = bytearray(run(*decode_command(info, "-ss", f"{at:.3f}")[:-1], "-frames:v", "1", "-"))
    if len(raw) != enhancer.source.size:
        raise Failed("This frame could not be read.")
    raw_gpu = enhancer.source.load_raw(raw)
    after = enhancer.run_gpu(raw_gpu, copy_rgb=True)
    x = unpack(enhancer.source.to_rgb(raw_gpu))[None].float()
    x = F.interpolate(x, after.shape, mode="bicubic").clamp(0, 1023).round().int()[0]
    # Averaged over blocks, so that a single bright edge does not win over an area of noise.
    h, w = after.shape
    side = min(256, h, w)
    step = max(1, side // 4)
    blocks = F.avg_pool2d((unpack(after) - x).abs().float().mean(0)[None, None], side, step)[0, 0]
    top, left = divmod(blocks.argmax().item(), blocks.shape[1])
    spot = [(left * step + side / 2) / w, (top * step + side / 2) / h]
    return [png(p, width, height, center) for p in (pack(x), after)], spot


class Job:
    """One conversion running in its own thread; read `status()` for progress."""

    def __init__(self, info, wanted):
        self.info, self.plan = info, make_plan(info, wanted)
        self.state, self.message, self.output = "running", "", None
        self.done_frames, self.started = 0, None
        self.generated, self.held, self.flashes, self.log, self.part = 0, 0, [], [], None
        self.picture, self.rate, self.last = self.plan["picture"], self.plan["rate"], None
        self.total = max(1, math.ceil(self.picture["duration"] * self.rate))
        self._stop = threading.Event()
        self._last_lock = threading.Lock()
        self.thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def note(self, text):
        # Logs get pasted into public bug reports, so without personal folders, however they are written.
        text = text.replace("\\\\", "\\").replace(str(Path(self.info["path"]).parent), "...")
        home = r"[\\/]".join(re.escape(p) for p in re.split(r"[\\/]", str(Path.home())))
        text = re.sub(home, lambda _: "%USERPROFILE%", text, flags=re.I)
        self.log.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def _set_last(self, buf):
        if isinstance(buf, _PinnedBuf):
            buf.retain()
        with self._last_lock:
            old, self.last = self.last, buf
        if isinstance(old, _PinnedBuf):
            old.release()

    def snapshot(self, width, height):
        """The newest finished frame as a small PNG."""
        with self._last_lock:
            last = self.last
            if isinstance(last, _PinnedBuf):
                last.retain()
        if last is None:
            return None
        try:
            colors = Colors(self.picture)
            return png(colors.to_rgb(colors.load_raw(last)), width, height)
        finally:
            if isinstance(last, _PinnedBuf):
                last.release()

    def status(self, seen):
        """`seen` is how many log lines the caller already has."""
        progress = min(1, self.done_frames / self.total)
        eta = speed = None
        if self.started and self.done_frames > 30:
            took = time.monotonic() - self.started
            eta, speed = took * (1 - progress) / max(progress, 1e-6), self.done_frames / took
        try:
            size = os.path.getsize(self.output or self.part)
        except (OSError, TypeError):
            size = 0
        return {"state": self.state, "progress": 1 if self.state == "done" else progress, "eta": eta, "speed": speed,
                "message": self.message, "output": str(self.output) if self.output else None, "size": size,
                "frames": self.done_frames, "total": self.total, "generated": self.generated, "held": self.held,
                "flashes": [t / self.picture["duration"] for t in self.flashes], "log": self.log[seen:]}

    def _guarded(self):
        out = output_path(self.info["path"], self.plan["name"])
        part = self.part = part_path(out)
        try:
            self._convert(part)
            os.replace(part, out)
            took = time.monotonic() - self.started
            self.note(f"done in {took:.1f} s, {self.done_frames / took:.1f} fps, "
                      f"{self.generated} generated, {self.held} held, {os.path.getsize(out) / 1e6:.1f} MB")
            self.output, self.state = out, "done"
        except Cancelled:
            self.note("cancelled")
            self.state = "cancelled"
        except Failed as e:
            self.note(f"error: {e}")
            self.state, self.message = "error", str(e)
        except Exception as e:  # anything unexpected still has to reach the window
            self.note(f"error: {e!r}")
            self.state, self.message = "error", f"Conversion failed: {e}"
        finally:
            if self.state != "done":
                part.unlink(missing_ok=True)

    def _convert(self, part):
        import flashes
        import torch
        from nvvfx import VideoFrameGeneration as VFG

        w, h, src = self.picture["width"], self.picture["height"], self.info["fps"]
        kernels = _cuda_kernels()
        vfg_stream = torch.cuda.Stream()
        # High priority so small frame-prep/flash kernels and DMA are not queued behind long VFG passes.
        prep_stream = torch.cuda.Stream(priority=-1)
        d2h_stream = torch.cuda.Stream(priority=-1)

        fx = enhance = None
        if self.rate != src:
            try:
                fx = VFG(VFG.Mode.HIGH, image_encoding=VFG.ImageEncoding.RGB10A2)
                fx.input_width, fx.input_height = w, h
                fx.automatic_shot_change_detection_enabled = True
                fx.load(stream_ptr=vfg_stream.cuda_stream)
            except Exception as e:
                raise Failed(f"The graphics card could not start the model. It needs a GeForce RTX 40 or 50. ({e})") from e
        if self.plan["size"] or self.plan["clean"]:
            enhance = Enhancer(self.info, self.plan, stream=prep_stream)

        LOG.parent.mkdir(exist_ok=True)
        colors, step, k, n = Colors(self.picture), src / self.rate, 0, 0
        source = enhance.source if enhance else colors
        part_of = cut(self.plan) if self.picture["duration"] < self.info["duration"] else []
        decode = decode_command(self.info, *part_of)
        encode = encode_command(self.picture, self.rate, part, self.plan["codec"], *part_of)
        self.note(f"model ready, {w}x{h}, {float(src):.3f} -> {float(self.rate):.3f} fps, {self.total} frames")
        for name, command in (("decode", decode), ("encode", encode)):
            self.note(f"{name}: {subprocess.list2cmdline(['ffmpeg', *command[1:]])}")

        src_pool = _PinnedPool(source.elems, source.torch_dtype, max_cached=12)
        out_pool = _PinnedPool(colors.elems, colors.torch_dtype, max_cached=16) if (fx or enhance) else src_pool
        ring_n = 6
        gpu_outs = [torch.empty(colors.elems, dtype=colors.torch_dtype, device="cuda") for _ in range(ring_n)] if (fx or enhance) else []
        gpu_out_events = [None] * ring_n
        slot = 0

        read_q, write_q = queue.Queue(maxsize=4), queue.Queue(maxsize=6)
        stop_io = threading.Event()
        write_err = [None]

        with open(LOG, "wb") as log:
            dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log, bufsize=1024 * 1024, creationflags=NO_WINDOW)
            enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log, bufsize=1024 * 1024, creationflags=NO_WINDOW)

            def reader_loop():
                try:
                    while not stop_io.is_set():
                        buf = src_pool.acquire()
                        if dec.stdout.readinto(buf.view) != source.size:
                            buf.release()
                            break
                        while not stop_io.is_set():
                            try:
                                read_q.put(buf, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        else:
                            buf.release()
                            break
                finally:
                    while not stop_io.is_set():
                        try:
                            read_q.put(None, timeout=0.05)
                            break
                        except queue.Full:
                            continue

            def writer_loop():
                written_n = 0
                try:
                    while True:
                        item = write_q.get()
                        if item is None:
                            break
                        buf, ev = item
                        try:
                            if stop_io.is_set() or write_err[0] is not None:
                                continue
                            if ev is not None:
                                ev.synchronize()
                            enc.stdin.write(buf.view)
                            written_n += 1
                            self.done_frames = written_n
                            self._set_last(buf)
                        except OSError as e:
                            write_err[0] = e
                            stop_io.set()
                        finally:
                            buf.release()
                finally:
                    while True:
                        try:
                            item = write_q.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            item[0].release()

            reader_t = threading.Thread(target=reader_loop, daemon=True)
            writer_t = threading.Thread(target=writer_loop, daemon=True)
            reader_t.start()
            writer_t.start()

            def enqueue_write(buf, ev=None):
                nonlocal k
                while True:
                    if self._stop.is_set():
                        buf.release()
                        raise Cancelled
                    if write_err[0] is not None:
                        buf.release()
                        raise write_err[0]
                    try:
                        write_q.put((buf, ev), timeout=0.05)
                        k += 1
                        return
                    except queue.Full:
                        continue

            def read_next():
                while True:
                    if self._stop.is_set():
                        raise Cancelled
                    if write_err[0] is not None:
                        raise write_err[0]
                    try:
                        return read_q.get(timeout=0.05)
                    except queue.Empty:
                        continue

            def d2h_ring(gpu_tensor, ready_ev):
                nonlocal slot
                out_buf = out_pool.acquire()
                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(ready_ev)
                    out_buf.tensor.copy_(gpu_tensor, non_blocking=True)
                    d2h_ev = torch.cuda.Event()
                    d2h_ev.record(d2h_stream)
                gpu_out_events[slot] = d2h_ev
                out_buf.recycle_event = d2h_ev
                slot = (slot + 1) % ring_n
                return out_buf, d2h_ev

            def write_original(frame):
                """Writes a real (or enhanced-original) frame; enhanced frames copy to CPU lazily on first use."""
                raw_box = frame.raw
                if isinstance(raw_box, list):
                    buf, ev = raw_box[0], raw_box[1]
                    if buf is None:
                        buf = out_pool.acquire()
                        with torch.cuda.stream(d2h_stream):
                            d2h_stream.wait_event(frame.raw_event)
                            buf.tensor.copy_(frame.yuv, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(d2h_stream)
                        frame.yuv.record_stream(d2h_stream)
                        buf.recycle_event = ev
                        raw_box[0], raw_box[1] = buf, ev
                    enqueue_write(buf.retain(), ev)
                else:
                    enqueue_write(raw_box.retain(), frame.raw_event)

            def release_frame(frame):
                if frame is None:
                    return
                if isinstance(frame.raw, list):
                    if frame.raw[0] is not None:
                        frame.raw[0].release()
                else:
                    frame.raw.release()

            def prepare_frame(src_buf):
                with torch.cuda.stream(prep_stream):
                    src_gpu = source.load_raw(src_buf.tensor)
                    h2d_ev = torch.cuda.Event()
                    h2d_ev.record(prep_stream)
                    src_buf.recycle_event = h2d_ev
                    if enhance:
                        # Release the smaller source buffer once H2D is queued; copy enhanced YUV to CPU only if written.
                        src_buf.release()
                        rgb = enhance.run_gpu(src_gpu, copy_rgb=True)
                        yuv = colors.to_yuv_raw(rgb)
                        thumb, detail = colors.brightness(yuv)
                        yuv_ev = torch.cuda.Event()
                        yuv_ev.record(prep_stream)
                        return Frame([None, None], yuv_ev, yuv, rgb, thumb, detail)
                    rgb = colors.to_rgb(src_gpu)
                    thumb, detail = colors.brightness(src_gpu)
                    return Frame(src_buf, None, src_gpu, rgb, thumb, detail)

            detector = flashes.Detector(kernels) if fx else None

            def fill(before, a, b, after):
                """Write everything from frame a up to frame b, the newest pair but one."""
                with torch.cuda.stream(prep_stream):
                    flash, back, switch, sources = detector.analyze(before, a, b, after)
                    prep_ev = torch.cuda.Event()
                    prep_ev.record(prep_stream)
                if flash:
                    at, held = float((n - 1) / src), sources == (None, None)
                    is_cut = held and bool(before and after) and not back
                    if not is_cut:
                        self.flashes.append(at)
                    self.note(f"{'cut' if is_cut else 'flash'} at {int(at // 60)}:{at % 60:06.3f}, "
                              + ("holding original frames" if held else "keeping the motion"))

                waited_prep = False
                while (t := float(k * step - (n - 1))) < 1 - SNAP:
                    if t < SNAP:
                        write_original(a)
                        continue
                    near, src_pair = (a, (b, None)) if t < 0.5 else (b, (a, None))
                    if flash:
                        src_pair = sources[0] if near is a else sources[1]
                    if not src_pair:
                        self.held += 1
                        write_original(near)
                        continue
                    other, *masks = src_pair
                    masks = tuple(m for m in (*masks, switch) if m is not None)
                    if near is a:
                        p1, p2, tt = a, other, t if other is b else t / 2
                    else:
                        p1, p2, tt = other, b, t if other is a else (1 + t) / 2
                    self.generated += 1
                    with torch.cuda.stream(vfg_stream):
                        if not waited_prep:
                            vfg_stream.wait_event(prep_ev)
                            waited_prep = True
                        if gpu_out_events[slot] is not None:
                            vfg_stream.wait_event(gpu_out_events[slot])
                        p1.rgb.record_stream(vfg_stream)
                        p2.rgb.record_stream(vfg_stream)
                        packed = torch.from_dlpack(
                            fx.run_at_timestep(p1.rgb, p2.rgb, tt, non_blocking=True,
                                               stream_ptr=vfg_stream.cuda_stream).image
                        )
                        if masks:
                            near.yuv.record_stream(vfg_stream)
                            for m in masks:
                                m.record_stream(vfg_stream)
                        colors.to_yuv_raw(packed, orig=near.yuv if masks else None, masks=masks, out=gpu_outs[slot])
                        yuv_ev = torch.cuda.Event()
                        yuv_ev.record(vfg_stream)
                    out_buf, d2h_ev = d2h_ring(gpu_outs[slot], yuv_ev)
                    enqueue_write(out_buf, d2h_ev)

            before = a = b = new = None
            try:
                self.started = time.monotonic()
                while True:
                    src_buf = read_next()
                    if not fx:  # the frame rate stays, so there is nothing to look for between the frames
                        if src_buf is None:
                            break
                        if not enhance:
                            enqueue_write(src_buf)
                            continue
                        with torch.cuda.stream(prep_stream):
                            src_gpu = source.load_raw(src_buf.tensor)
                            h2d_ev = torch.cuda.Event()
                            h2d_ev.record(prep_stream)
                            src_buf.recycle_event = h2d_ev
                            src_buf.release()
                            if gpu_out_events[slot] is not None:
                                prep_stream.wait_event(gpu_out_events[slot])
                            rgb = enhance.run_gpu(src_gpu, copy_rgb=False)
                            colors.to_yuv_raw(rgb, out=gpu_outs[slot])
                            yuv_ev = torch.cuda.Event()
                            yuv_ev.record(prep_stream)
                        out_buf, d2h_ev = d2h_ring(gpu_outs[slot], yuv_ev)
                        enqueue_write(out_buf, d2h_ev)
                        continue

                    new = prepare_frame(src_buf) if src_buf is not None else None
                    if a:
                        fill(before, a, b, new)
                    if not new:
                        break
                    old = before
                    before, a, b, new, n = a, b, new, None, n + 1 if b else 0
                    release_frame(old)

                if not k and not b:
                    raise Failed("No frames could be read from this video.")
                while b and k * step < n + 1:
                    write_original(b)

                write_q.put(None)
                writer_t.join()
                if write_err[0] is not None:
                    raise write_err[0]
                enc.stdin.close()
                if dec.wait() or enc.wait():
                    raise OSError
            except OSError as e:
                enc.wait(10)
                log.flush()
                lines = LOG.read_text("utf-8", "replace").strip().splitlines()
                raise Failed("The video could not be written: " + (lines[0] if lines else "unknown ffmpeg error")) from e
            finally:
                stop_io.set()
                for p in (dec, enc):
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                # Drain queues so neither thread can stay blocked while exiting.
                while True:
                    try:
                        buf = read_q.get_nowait()
                    except queue.Empty:
                        break
                    if buf is not None:
                        buf.release()
                if writer_t.is_alive():
                    while True:
                        try:
                            item = write_q.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            item[0].release()
                    try:
                        write_q.put_nowait(None)
                    except queue.Full:
                        pass
                reader_t.join()
                writer_t.join()
                torch.cuda.synchronize()
                for f in (before, a, b, new):
                    release_frame(f)
                for effect in filter(None, (fx, enhance)):
                    effect.close()
                before = a = b = new = gpu_outs = gpu_out_events = None
                src_pool.close()
                out_pool.close()
                torch.cuda.empty_cache()
