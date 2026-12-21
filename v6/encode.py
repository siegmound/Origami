"""Interfaccia NumPy per la quantizzazione adattiva a blocchi di 64 pesi."""
import ctypes as ct
from pathlib import Path
import numpy as np


def _load(path):
    func = ct.CDLL(str(path)).encode6
    func.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 8 + [ct.c_int]
    func.restype = ct.c_int
    return func


_native = _load(Path(__file__).with_name("libencode.so"))
_block_bytes = np.array([24, 32, 48, 64], dtype=np.uint8)


def _check(name, x, shape, dtype):
    if not isinstance(x, np.ndarray) or x.dtype != dtype:
        raise TypeError(f"{name} richiede {np.dtype(dtype)}")
    if x.shape != shape or not x.flags.c_contiguous or not x.flags.aligned:
        raise ValueError(f"{name} richiede un array C contiguo e allineato di forma {shape}")


def encode(w, lut, diag, U, labels, threads):
    """Restituisce dati, offset di riga in byte, etichette a 2 bit e indici di scala.

    w è già permutata e normalizzata. La prima dimensione della LUT e le
    etichette hanno ordine 3, 4, 6, 8 bit. U contiene facoltativamente una
    matrice triangolare superiore normalizzata per ogni gruppo di colonne.
    """
    if not isinstance(w, np.ndarray) or w.ndim != 2:
        raise ValueError("w deve avere due dimensioni")
    m, n = w.shape
    if not (0 < m < 2**31 and 0 < n < 2**31 and n % 256 == 0):
        raise ValueError("Matrice vuota, troppo grande o con larghezza non multipla di 256")
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 1024:
        raise ValueError("Numero di thread non valido")
    groups = n // 64
    _check("w", w, (m, n), np.float32)
    _check("lut", lut, (4, 256), np.float32)
    _check("diag", diag, (n,), np.float32)
    _check("labels", labels, (m, groups), np.uint8)
    if U is not None:
        _check("U", U, (groups, 64, 64), np.float32)
        if not np.isfinite(U).all():
            raise ValueError("U contiene elementi non finiti")
    if not np.isfinite(diag).all() or diag.min() < 0:
        raise ValueError("La diagonale deve essere finita e non negativa")
    if (not np.isfinite(lut).all() or (lut[:, :128] <= 0).any()
            or (lut[:, 128:] >= 0).any() or (np.diff(lut[:, :128], axis=1) < 0).any()
            or (np.abs(lut) < np.finfo(np.float32).tiny).any()):
        raise ValueError("Tabella delle scale non valida")
    if labels.max() > 3:
        raise ValueError("Le etichette ammesse sono 0, 1, 2 e 3")
    # Non materializzare una maschera grande quanto il vocabolario.
    chunk = max(1, (1 << 23) // n)
    for begin in range(0, m, chunk):
        if not np.isfinite(w[begin:begin + chunk]).all():
            raise ValueError("w contiene elementi non finiti")

    offsets64 = np.empty(m + 1, dtype=np.uint64)
    offsets64[0] = 0
    by_row = _block_bytes[labels].sum(axis=1, dtype=np.uint64)
    np.cumsum(by_row, out=offsets64[1:])
    if offsets64[-1] > np.iinfo(np.uint32).max:
        raise OverflowError("Gli offset di riga oltrepassano 32 bit")
    offsets = offsets64.astype(np.uint32)
    tags = labels[:, ::4].copy()
    for i in (1, 2, 3):
        tags |= labels[:, i::4] << (2 * i)
    q = np.empty(int(offsets[-1]), dtype=np.uint8)
    scales = np.empty((m, groups), dtype=np.uint8)
    arrays = (w, lut, diag, U, labels, offsets, q, scales)
    addresses = (a.ctypes.data if a is not None else None for a in arrays)
    if _native(m, n, *addresses, int(threads)):
        raise ValueError("Il kernel ha rifiutato i dati")
    return q, offsets, tags, scales
