"""Single-pass CUDA kernels compiled once at runtime via PyTorch's bundled NVRTC.

Speeds up YUV/RGB conversion, mask blending, and flash/switch helpers. Call `get()` to obtain the loaded
module, or `None` if NVRTC is unavailable (callers then fall back to pure PyTorch).
"""
import ctypes
import os
import threading
from pathlib import Path

_SOURCE = rb"""
__device__ __forceinline__ float rd_yuv(const void* p, int idx, int is10) {
    return is10 ? (float)((const unsigned short*)p)[idx] : (float)((const unsigned char*)p)[idx];
}
__device__ __forceinline__ void wr_yuv(void* p, int idx, float v, int is10) {
    v = fminf(fmaxf(v, 0.0f), is10 ? 1023.0f : 255.0f);
    if (is10) ((unsigned short*)p)[idx] = (unsigned short)v;
    else ((unsigned char*)p)[idx] = (unsigned char)v;
}
__device__ __forceinline__ float sample_f32(const float* __restrict__ m, int mw, int mh, float fx, float fy) {
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float wx = fx - (float)x0, wy = fy - (float)y0;
    int x1 = min(max(x0 + 1, 0), mw - 1), y1 = min(max(y0 + 1, 0), mh - 1);
    x0 = min(max(x0, 0), mw - 1); y0 = min(max(y0, 0), mh - 1);
    return (1.0f - wy) * ((1.0f - wx) * m[y0 * mw + x0] + wx * m[y0 * mw + x1])
         + wy * ((1.0f - wx) * m[y1 * mw + x0] + wx * m[y1 * mw + x1]);
}
__device__ __forceinline__ float mask_at(
    const float* m1, int m1w, int m1h, const float* m2, int m2w, int m2h, int px, int py, int w, int h
) {
    float v = sample_f32(m1, m1w, m1h, ((float)px + 0.5f) * ((float)m1w / (float)w) - 0.5f,
                                       ((float)py + 0.5f) * ((float)m1h / (float)h) - 0.5f);
    if (m2) v = fmaxf(v, sample_f32(m2, m2w, m2h, ((float)px + 0.5f) * ((float)m2w / (float)w) - 0.5f,
                                                  ((float)py + 0.5f) * ((float)m2h / (float)h) - 0.5f));
    return v;
}

extern "C" __global__ void yuv420_to_rgb10a2(
    const void* __restrict__ yuv, unsigned int* __restrict__ rgb,
    int w, int h, int is10, float kr, float kb, float k_cr, float k_cb, float inv_kg
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int n = w * h, cw = w >> 1, ch = h >> 1;
    float inv_u = is10 ? 0.25f : 1.0f, inv_219 = 1.0f / 219.0f, inv_224 = 1.0f / 224.0f;
    float fx = 0.5f * (float)x - 0.25f, fy = 0.5f * (float)y - 0.25f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float wx = fx - (float)x0, wy = fy - (float)y0;
    int x1 = min(max(x0 + 1, 0), cw - 1), y1 = min(max(y0 + 1, 0), ch - 1);
    x0 = min(max(x0, 0), cw - 1); y0 = min(max(y0, 0), ch - 1);
    auto bilerp_c = [&](int off) {
        float v00 = (rd_yuv(yuv, off + y0 * cw + x0, is10) * inv_u - 128.0f) * inv_224;
        float v01 = (rd_yuv(yuv, off + y0 * cw + x1, is10) * inv_u - 128.0f) * inv_224;
        float v10 = (rd_yuv(yuv, off + y1 * cw + x0, is10) * inv_u - 128.0f) * inv_224;
        float v11 = (rd_yuv(yuv, off + y1 * cw + x1, is10) * inv_u - 128.0f) * inv_224;
        return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
    };
    float cb = bilerp_c(n), cr = bilerp_c(n + cw * ch);
    float Y = (rd_yuv(yuv, y * w + x, is10) * inv_u - 16.0f) * inv_219;
    float R = Y + k_cr * cr, B = Y + k_cb * cb, G = (Y - kr * R - kb * B) * inv_kg;
    unsigned int ri = (int)rintf(fminf(fmaxf(R, 0.0f), 1.0f) * 1023.0f);
    unsigned int gi = (int)rintf(fminf(fmaxf(G, 0.0f), 1.0f) * 1023.0f);
    unsigned int bi = (int)rintf(fminf(fmaxf(B, 0.0f), 1.0f) * 1023.0f);
    rgb[y * w + x] = ri | (gi << 10) | (bi << 20) | 0xC0000000u;
}

extern "C" __global__ void rgb10a2_to_yuv420(
    const unsigned int* __restrict__ rgb, int rgb_pitch, const void* __restrict__ orig, void* __restrict__ out,
    const float* __restrict__ m1, int m1w, int m1h, const float* __restrict__ m2, int m2w, int m2h,
    int w, int h, int is10, float kr, float kg, float kb, float inv_cb, float inv_cr
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cw = w >> 1, ch = h >> 1;
    if (cx >= cw || cy >= ch) return;
    float unit = is10 ? 4.0f : 1.0f, inv_1023 = 1.0f / 1023.0f;
    float cb_sum = 0.0f, cr_sum = 0.0f;
    int n = w * h, x0 = cx << 1, y0 = cy << 1;
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        int py = y0 + dy, rgb_row = py * rgb_pitch + x0, y_row = py * w + x0;
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            unsigned int p = rgb[rgb_row + dx];
            float r = (float)(p & 1023u) * inv_1023;
            float g = (float)((p >> 10) & 1023u) * inv_1023;
            float b = (float)((p >> 20) & 1023u) * inv_1023;
            float Y = kr * r + kg * g + kb * b;
            cb_sum += (b - Y) * inv_cb; cr_sum += (r - Y) * inv_cr;
            float yv = rintf((Y * 219.0f + 16.0f) * unit);
            if (m1) {
                float mv = mask_at(m1, m1w, m1h, m2, m2w, m2h, x0 + dx, py, w, h);
                yv = rintf(rd_yuv(orig, y_row + dx, is10) * mv + yv * (1.0f - mv));
            }
            wr_yuv(out, y_row + dx, yv, is10);
        }
    }
    float cb = rintf(((cb_sum * 0.25f) * 224.0f + 128.0f) * unit);
    float cr = rintf(((cr_sum * 0.25f) * 224.0f + 128.0f) * unit);
    int u_idx = n + cy * cw + cx, v_idx = u_idx + cw * ch;
    if (m1) {
        float mv = mask_at(m1, m1w, m1h, m2, m2w, m2h, cx, cy, cw, ch);
        cb = rintf(rd_yuv(orig, u_idx, is10) * mv + cb * (1.0f - mv));
        cr = rintf(rd_yuv(orig, v_idx, is10) * mv + cr * (1.0f - mv));
    }
    wr_yuv(out, u_idx, cb, is10); wr_yuv(out, v_idx, cr, is10);
}

extern "C" __global__ void thumb_jumps(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ ha, const float* __restrict__ la,
    const float* __restrict__ hb, const float* __restrict__ lb,
    int n, unsigned char* __restrict__ out_flag
) {
    __shared__ int sc[6];
    __shared__ float sm[4][256];
    int tid = threadIdx.x;
    if (tid < 6) sc[tid] = 0;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;
    float amin = 1e9f, amax = -1e9f, bmin = 1e9f, bmax = -1e9f;
    for (int i = tid; i < n; i += 256) {
        float va = a[i], vb = b[i];
        amin = fminf(amin, va); amax = fmaxf(amax, va);
        bmin = fminf(bmin, vb); bmax = fmaxf(bmax, vb);
        float j0 = fmaxf(vb - ha[i], la[i] - vb), j1 = fmaxf(va - hb[i], lb[i] - va);
        c0 += (j0 > 12.0f); c1 += (j1 > 12.0f);
        c2 += (j0 > 90.0f); c3 += (j1 > 90.0f);
        c4 += (j0 > 30.0f); c5 += (j1 > 30.0f);
    }
    sm[0][tid] = amin; sm[1][tid] = amax; sm[2][tid] = bmin; sm[3][tid] = bmax;
    __syncthreads();
    if (c0) atomicAdd(&sc[0], c0); if (c1) atomicAdd(&sc[1], c1);
    if (c2) atomicAdd(&sc[2], c2); if (c3) atomicAdd(&sc[3], c3);
    if (c4) atomicAdd(&sc[4], c4); if (c5) atomicAdd(&sc[5], c5);
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sm[0][tid] = fminf(sm[0][tid], sm[0][tid + s]); sm[1][tid] = fmaxf(sm[1][tid], sm[1][tid + s]);
            sm[2][tid] = fminf(sm[2][tid], sm[2][tid + s]); sm[3][tid] = fmaxf(sm[3][tid], sm[3][tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float inv_n = 1.0f / (float)n;
        bool empty = (sm[1][0] - sm[0][0] < 12.0f) || (sm[3][0] - sm[2][0] < 12.0f);
        bool hit = empty
            ? (sc[0] * inv_n > 0.01f || sc[1] * inv_n > 0.01f)
            : (sc[2] * inv_n > 0.008f || sc[3] * inv_n > 0.008f || sc[4] * inv_n > 0.1f || sc[5] * inv_n > 0.1f);
        *out_flag = hit ? 1 : 0;
    }
}

__device__ __forceinline__ int find_root(volatile int* parent, int x) {
    while (parent[x] != x) x = parent[x];
    return x;
}
__device__ __forceinline__ void unite(volatile int* parent, int a, int b) {
    while (true) {
        a = find_root(parent, a); b = find_root(parent, b);
        if (a == b) return;
        if (a < b) { int t = a; a = b; b = t; }
        if (atomicCAS((int*)&parent[b], b, a) == b) return;
    }
}
extern "C" __global__ void ccl_init(const float* __restrict__ spots, int* __restrict__ parent, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parent[i] = (spots[i] > 0.0f) ? i : -1;
}
extern "C" __global__ void ccl_union(const float* __restrict__ spots, volatile int* parent, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, idx = y * w + x;
    if (x >= w || y >= h || spots[idx] <= 0.0f) return;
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
    if (i < n) labels[i] = (parent[i] < 0) ? 0.0f : (float)(find_root(parent, i) + 1);
}
extern "C" __global__ void calm_accum(const float* __restrict__ around, const float* __restrict__ share,
                                      float* __restrict__ sums, int* __restrict__ cnts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int lab = (int)around[i];
        if (lab > 0) { atomicAdd(&sums[lab], share[i]); atomicAdd(&cnts[lab], 1); }
    }
}
extern "C" __global__ void calm_apply(const float* __restrict__ spots, const float* __restrict__ labels,
                                      const float* __restrict__ sums, const int* __restrict__ cnts,
                                      float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = spots[i];
        int lab = (int)labels[i], c = cnts[lab];
        out[i] = (s > 0.0f && c > 0 && (sums[lab] / (float)c) < 0.1f) ? s : 0.0f;
    }
}
"""

_NAMES = (b"yuv420_to_rgb10a2", b"rgb10a2_to_yuv420", b"thumb_jumps",
          b"ccl_init", b"ccl_union", b"ccl_flatten", b"calm_accum", b"calm_apply")
_lock, _state = threading.Lock(), [False, None]


class Kernels:
    """Compiled CUDA module holding all single-pass helper kernels."""

    def __init__(self):
        import torch
        torch.zeros(1, device="cuda")  # ensure CUDA context exists before cuModuleLoadData
        tlib = Path(torch.__file__).parent / "lib"
        dlls = sorted(p for p in tlib.glob("*nvrtc64_*.dll") if ".alt." not in p.name) or sorted(tlib.glob("*nvrtc64_*.dll"))
        nvrtc = ctypes.CDLL(str(dlls[0]))
        cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        vp = ctypes.c_void_p
        nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, vp, vp]
        nvrtc.nvrtcCompileProgram.argtypes = [vp, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nvrtc.nvrtcGetPTXSize.argtypes = [vp, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTX.argtypes = [vp, ctypes.c_char_p]
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(vp)]
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), vp]
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        cuda.cuLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, ctypes.POINTER(vp), vp]

        prog = vp()
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _SOURCE, b"moreframes.cu", 0, None, None) != 0:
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

        mod = vp()
        if cuda.cuModuleLoadData(ctypes.byref(mod), ptx) != 0:
            raise RuntimeError("cuModuleLoadData failed")
        self._cuda, self._mod, self._fns = cuda, mod, {}
        for name in _NAMES:
            fn = vp()
            if cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name) != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed")
            self._fns[name.decode()] = fn

    def _launch(self, name, grid, block, *params):
        import torch
        vals = [ctypes.c_int(v) if isinstance(v, int) else ctypes.c_float(v) if isinstance(v, float)
                else ctypes.c_uint64(0 if v is None else v.data_ptr()) for v in params]
        args = (ctypes.c_void_p * len(vals))(*(ctypes.addressof(v) for v in vals))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self._cuda.cuLaunchKernel(self._fns[name], grid[0], grid[1], 1, block[0], block[1], 1, 0, stream, args, None) != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed")

    def to_rgb(self, yuv, out, w, h, is10, kr, kb):
        self._launch("yuv420_to_rgb10a2", ((w + 15) // 16, (h + 15) // 16), (16, 16),
                     yuv, out, w, h, is10, float(kr), float(kb), 2 * (1 - kr), 2 * (1 - kb), 1 / (1 - kr - kb))

    def to_yuv(self, rgb, out, w, h, is10, kr, kb, orig=None, masks=()):
        m1 = masks[0].contiguous() if len(masks) > 0 else None
        m2 = masks[1].contiguous() if len(masks) > 1 else None
        self._launch("rgb10a2_to_yuv420", ((w // 2 + 15) // 16, (h // 2 + 15) // 16), (16, 16),
                     rgb, int(rgb.stride(0)), orig, out,
                     m1, m1.shape[-1] if m1 is not None else 0, m1.shape[-2] if m1 is not None else 0,
                     m2, m2.shape[-1] if m2 is not None else 0, m2.shape[-2] if m2 is not None else 0,
                     w, h, is10, float(kr), 1 - kr - kb, float(kb), 1 / (2 - 2 * kb), 1 / (2 - 2 * kr))

    def thumb_jumps(self, a, b, ha, la, hb, lb):
        import torch
        out = torch.empty((), dtype=torch.bool, device=a.device)
        self._launch("thumb_jumps", (1, 1), (256, 1),
                     a.contiguous(), b.contiguous(), ha.contiguous(), la.contiguous(), hb.contiguous(), lb.contiguous(),
                     a.numel(), out)
        return out

    def ccl(self, spots):
        import torch
        sp = spots.contiguous()
        h, w = sp.shape[-2:]
        n = h * w
        parent, labels = torch.empty(n, dtype=torch.int32, device=sp.device), torch.empty_like(sp)
        self._launch("ccl_init", ((n + 255) // 256, 1), (256, 1), sp, parent, n)
        self._launch("ccl_union", ((w + 15) // 16, (h + 15) // 16), (16, 16), sp, parent, w, h)
        self._launch("ccl_flatten", ((n + 255) // 256, 1), (256, 1), parent, labels, n)
        return labels

    def calm_filter(self, spots, labels, around, share):
        import torch
        sp, lab, ar, sh = spots.contiguous(), labels.contiguous(), around.contiguous(), share.contiguous()
        n = sp.numel()
        sums = torch.zeros(n + 1, dtype=torch.float32, device=sp.device)
        cnts = torch.zeros(n + 1, dtype=torch.int32, device=sp.device)
        out = torch.empty_like(sp)
        self._launch("calm_accum", ((n + 255) // 256, 1), (256, 1), ar, sh, sums, cnts, n)
        self._launch("calm_apply", ((n + 255) // 256, 1), (256, 1), sp, lab, sums, cnts, out, n)
        return out


def get():
    if not _state[0]:
        with _lock:
            if not _state[0]:
                try:
                    _state[1] = Kernels()
                except Exception:
                    _state[1] = None
                _state[0] = True
    return _state[1]
