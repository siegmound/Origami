"""Lettura di una matrice Origami v6 nell'ordine fisico dei blocchi."""
import ctypes as ct
from pathlib import Path
import operator
import numpy as np


def _load(so):
    lib = ct.CDLL(str(so))
    for fn in (lib.oq6mv, lib.oq6dense):
        fn.argtypes = [ct.c_int]*2 + [ct.c_void_p]*7 + [ct.c_int]
        fn.restype = None
    return lib


_lib = _load(Path(__file__).with_name('libdecode.so'))
_width = np.array([3,4,6,8], np.uint8)
# Numero di byte usati da quattro blocchi, precalcolato per ogni byte di tag.
_cost = (8*_width[(np.arange(256)[:,None] >> (np.arange(4)*2))&3].sum(1)).astype('u2')
_limit = np.iinfo(np.int32).max


def _array(a, dtype, ndim, name):
    if (not isinstance(a, np.ndarray) or a.dtype != np.dtype(dtype) or
            a.ndim != ndim or not a.flags.c_contiguous or not a.flags.aligned):
        raise ValueError(f'{name} richiede {ndim} dimensioni, tipo {dtype}, ordine C e allineamento naturale')


class Packed:
    """Codici senza padding, scale per blocco e tabella di scale per precisione.

    La classe espone i coefficienti nell'ordine fisico. Guadagni per canale,
    permutazione e correzione di rango basso restano a carico del runtime.
    """
    def __init__(self, q, offsets, tags, s, lut, threads):
        _array(q, 'u1', 1, 'q')
        _array(offsets, '<u4', 1, 'offsets')
        _array(tags, 'u1', 2, 'tags')
        _array(s, 'u1', 2, 's')
        _array(lut, '<f4', 2, 'lut')
        m, groups = s.shape
        self.m, self.n = m, groups*64
        self.threads = operator.index(threads)
        if not (1 <= self.threads <= 1024 and 1 <= m <= _limit and 1 <= self.n <= _limit):
            raise ValueError('Dimensioni o numero di thread non validi')
        if tags.shape != (m,(groups+3)//4) or offsets.shape != (m+1,):
            raise ValueError('Dimensioni di tag o offset non valide')
        if lut.shape != (4,256) or not np.isfinite(lut).all():
            raise ValueError('Tabella delle scale non valida')
        # Conserva una copia immutabile dei metadati che controllano gli accessi.
        self.offsets = np.frombuffer(offsets.tobytes(), '<u4')
        self.tags = np.frombuffer(tags.tobytes(), 'u1').reshape(tags.shape)
        if self.offsets[0] != 0 or int(self.offsets[-1]) != q.size:
            raise ValueError('Estremi degli offset non validi')
        lengths = _cost[self.tags].sum(axis=1, dtype='i8')
        if groups%4:
            if (self.tags[:,-1] >> (2*(groups%4))).any():
                raise ValueError('Bit inutilizzati dei tag diversi da zero')
            lengths -= (4-groups%4)*24
        if not np.array_equal(lengths, np.diff(self.offsets.astype('i8'))):
            raise ValueError('Offset di riga incompatibili con i tag')
        self.q, self.s, self.lut = q, s, lut
        self.cost = sum(a.nbytes for a in (q, offsets, tags, s, lut))
        self._owners = (q, self.offsets, self.tags, s, lut)
        self._data = tuple(a.ctypes.data for a in self._owners)

    def mv(self, x):
        """Prodotto matrice per vettore con decompressione diretta nei registri."""
        _array(x, '<f4', 1, 'x')
        if x.shape != (self.n,):
            raise ValueError('Dimensione del vettore non valida')
        y = np.empty(self.m, 'f')
        _lib.oq6mv(self.m, self.n, *self._data, x.ctypes.data, y.ctypes.data, self.threads)
        return y

    def dense(self, indices=slice(None)):
        """Estrae solo le righe richieste. Supporta slice, scalare e array intero."""
        if isinstance(indices, slice) and indices == slice(None):
            ids = None
            shape = (self.m,)
            count = self.m
        else:
            if isinstance(indices, slice):
                ids = np.arange(*indices.indices(self.m), dtype='i8')
            else:
                ids = np.asarray(indices)
                if ids.dtype.kind not in 'iu':
                    raise TypeError('Sono ammessi solo indici interi')
            if ids.size > _limit:
                raise ValueError('Troppi indici')
            if ids.size and (int(ids.max()) >= self.m or int(ids.min()) < -self.m):
                raise IndexError('Riga fuori intervallo')
            count, shape = ids.size, ids.shape
            ids = np.ascontiguousarray(ids.astype('i8') % self.m, dtype='<u4')
        y = np.empty((*shape,self.n), 'f')
        if count:
            _lib.oq6dense(count, self.n, *self._data, None if ids is None else ids.ctypes.data,
                          y.ctypes.data, self.threads if count > 32 else 1)
        return y
