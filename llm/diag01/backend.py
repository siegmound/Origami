"""FP32 products. CUDA needs shared runtime + cuBLAS, no Python GPU packages."""
import ctypes as C
import glob
import os
import sys
import time
from pathlib import Path
import numpy as np


class CPU:
    def __init__(self):
        self.counters = dict(products=0, h2d=0, d2h=0, compute_s=0., transfer_s=0.)
        self.info = dict(kind='cpu', math='NumPy FP32')

    def mm(self, x, w):
        start = time.perf_counter()
        y = x @ w.T
        self.counters['products'] += 1
        self.counters['compute_s'] += time.perf_counter()-start
        return y

    def close(self):
        pass


def library(stem, major):
    base = f'lib{stem}.so'
    paths = [base+'.'+str(major)] if major else [base]
    roots = [p for p in (os.getenv('CUDA_HOME'), '/usr/local/cuda', sys.prefix,
                         os.getenv('DIAG_CUDA_LIB')) if p]
    for root in roots:
        for folder in ('', 'lib', 'lib64', 'targets/x86_64-linux/lib',
                       'lib/python*/site-packages/nvidia/*/lib'):
            paths.extend(sorted(glob.glob(str(Path(root)/folder/paths[0]))))
    errors = []
    for path in dict.fromkeys(paths):
        try:
            return C.CDLL(path, mode=C.RTLD_GLOBAL)
        except OSError as e:
            errors.append(str(e))
    raise OSError(errors[-1])


def load_pair():
    errors = []
    for major in (13, 12, 11, None):
        try:
            rt = library('cudart', '11.0' if major == 11 else major)
            blas = library('cublas', major)
            return rt, blas
        except OSError as exc:
            errors.append(str(exc))
    raise OSError(' | '.join(errors))


P, I, S, F = C.c_void_p, C.c_int, C.c_size_t, C.c_float


def bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, I
    def call(*args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f'{name} error {rc}')
    return call


class CUDA(CPU):
    """Row-major Y = X W.T maps to column-major Y.T = op(W) X.T."""
    def __init__(self, device=0, libs=None):
        super().__init__()
        rt, blas = libs or load_pair()
        self.rt, self.blas = rt, blas
        self.handle = P()
        self.buffers = {}
        bind(rt, 'cudaSetDevice', I)(device)
        self.sync = bind(rt, 'cudaDeviceSynchronize')
        self.alloc = bind(rt, 'cudaMalloc', C.POINTER(P), S)
        self.free = bind(rt, 'cudaFree', P)
        self.copy = bind(rt, 'cudaMemcpy', P, P, S, I)
        self.destroy = bind(blas, 'cublasDestroy_v2', P)
        self.gemm = bind(blas, 'cublasSgemm_v2', P,I,I,I,I,I,P,P,I,P,I,P,P,I)
        bind(blas,'cublasCreate_v2', C.POINTER(P))(C.byref(self.handle))
        try:
            # CUBLAS_PEDANTIC_MATH. Also disable TF32 in the process environment.
            bind(blas,'cublasSetMathMode',P,I)(self.handle,2)
            v = I()
            bind(blas,'cublasGetVersion_v2',P,C.POINTER(I))(self.handle,C.byref(v))
            free,total = S(),S()
            bind(rt,'cudaMemGetInfo',C.POINTER(S),C.POINTER(S))(C.byref(free),C.byref(total))
            self.info = dict(kind='cuda', device=device, math='cuBLAS SGEMM pedantic FP32',
                             cublas=v.value, runtime=rt._name, library=blas._name,
                             free_bytes=free.value,total_bytes=total.value, peak_buffer_bytes=0)
            self.limit = min(free.value//2, 1024<<20)
            if self.limit < 64<<20:
                raise MemoryError('Less than 128 MiB of free GPU memory')
        except Exception:
            self.close()
            raise

    def close(self):
        for ptr, _ in self.buffers.values():
            self.free(ptr)
        self.buffers.clear()
        if self.handle.value:
            self.destroy(self.handle)
            self.handle = P()

    def space(self, *sizes):
        if sum(sizes) > self.limit:
            raise MemoryError('CUDA buffer limit exceeded')
        if any(self.buffers.get(i,(None,0))[1] < n for i,n in enumerate(sizes)):
            for ptr,_ in self.buffers.values():
                self.free(ptr)
            self.buffers.clear()
            for i,n in enumerate(sizes):
                ptr = P()
                self.alloc(C.byref(ptr),n)
                self.buffers[i] = ptr,n
            self.info['peak_buffer_bytes'] = max(self.info['peak_buffer_bytes'],sum(sizes))
        return [v[0] for v in self.buffers.values()]

    def mm(self, x, w):
        x,w = (np.ascontiguousarray(a,dtype='f') for a in (x,w))
        n,k = x.shape
        m = w.shape[0]
        if w.shape != (m,k) or min(m,n,k)<1:
            raise ValueError('bad SGEMM dimensions')
        y = np.empty((n,m),dtype='f')
        # Tile both dimensions so the full model never has to fit in VRAM.
        rows = min(n, max(1,self.limit//(12*k)))
        cols = min(m, max(1,(self.limit//4-rows*k)//(k+rows)))
        a,b,c = self.space(4*rows*k,4*cols*k,4*rows*cols)
        alpha,beta = F(1),F(0)
        stats = self.counters
        for i in range(0,n,rows):
            xx = x[i:i+rows]
            t = time.perf_counter()
            self.copy(a,xx.ctypes.data,xx.nbytes,1)
            self.sync()
            stats['transfer_s'] += time.perf_counter()-t
            stats['h2d'] += xx.nbytes
            for j in range(0,m,cols):
                ww = w[j:j+cols]
                yy = np.empty((len(xx),len(ww)),dtype='f')
                t = time.perf_counter()
                self.copy(b,ww.ctypes.data,ww.nbytes,1)
                self.sync()
                stats['transfer_s'] += time.perf_counter()-t
                t = time.perf_counter()
                self.gemm(self.handle,1,0,len(ww),len(xx),k,C.byref(alpha),b,k,a,k,
                          C.byref(beta),c,len(ww))
                self.sync()
                stats['compute_s'] += time.perf_counter()-t
                t = time.perf_counter()
                self.copy(yy.ctypes.data,c,yy.nbytes,2)
                self.sync()
                stats['transfer_s'] += time.perf_counter()-t
                stats['h2d'] += ww.nbytes
                stats['d2h'] += yy.nbytes
                stats['products'] += 1
                y[i:i+len(xx),j:j+len(ww)] = yy
        return y


def selfcheck(device):
    rng = np.random.default_rng(763)
    x,w = [rng.normal(size=s).astype('f') for s in ((37,257),(61,257))]
    y = device.mm(x,w)
    np.testing.assert_allclose(y,x.astype('d') @ w.astype('d').T,rtol=2e-5,atol=1e-4)
    return float(np.max(np.abs(y - x @ w.T)))
