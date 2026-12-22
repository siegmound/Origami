"""Refit the existing two FP16 factors of one OQ6 projection, offline.

Inputs have already been selected for calibration. No tokens or labels from a
quality panel enter this module. The base includes gains, the correction does not.
"""
import numpy as np

K = 4


def _storage(l, r):
    with np.errstate(over="raise", invalid="raise"):
        pair = tuple(np.ascontiguousarray(v, dtype="<f2") for v in (l, r))
    if not all(np.isfinite(v).all() for v in pair):
        raise FloatingPointError("Non-finite rank factors")
    return pair


def _svd(y, residual, n):
    # For Y = Z E.T, use the smaller sample-space Gram matrix. At 768 samples
    # the FP64 Gram takes 4.5 MiB even when the projection has 29,568 outputs.
    t, m = y.shape
    gram = np.zeros((t, t), dtype="d")
    for start in range(0, m, 4096):
        part = y[:, start:start+4096].astype("d")
        gram += part @ part.T
    vals, vec = np.linalg.eigh(gram)
    k = min(K, m, int(np.count_nonzero(vals > max(0., vals[-1]) * 1e-12)))
    if not k:
        raise FloatingPointError("Zero residual energy")
    # U = Y.T V diag(1/sigma), so Y U U.T is the truncated SVD reconstruction.
    basis = vec[:, -k:] / np.sqrt(vals[-k:])
    l = np.zeros((m, K), dtype="f")
    for start in range(0, m, 4096):
        sl = slice(start, start+4096)
        l[sl, :k] = y[:, sl].astype("d").T @ basis
    # Preserve the OQ6 shapes by zero-padding unavailable directions. A second
    # traversal of E avoids keeping all BF16 and quantized rows in FP32.
    r = np.zeros((K, n), dtype="f")
    for sl, e in residual():
        r[:k] += l[sl, :k].T @ e
    return _storage(l, r), k


def _ridge(z, y, old):
    l, r = old
    h = (z @ r.astype("f").T).astype("d")
    gram = h.T @ h
    lam = .1 * np.trace(gram) / K
    if not lam:
        raise FloatingPointError("Zero calibration features")
    lhs = gram + lam * np.eye(K)
    rhs = h.T @ y.astype("d") + lam * l.T.astype("d")
    return _storage(np.linalg.solve(lhs, rhs).T, r)


def _errors(pair, z, y, split, chunk):
    # Evaluate the rounded factors with the same FP32 multiplication order as
    # the prefill path. These errors are in output units, never PPL estimates.
    l, r = pair
    h = z @ r.astype("f").T
    fit = val = 0.
    m = y.shape[1]
    for start in range(0, m, chunk):
        sl = slice(start, start+chunk)
        d = (y[:, sl] - h @ l[sl].astype("f").T).astype("d")
        np.square(d, out=d)
        fit += float(d[:split].sum())
        val += float(d[split:].sum())
    if not np.isfinite(fit + val):
        raise FloatingPointError("Non-finite calibration loss")
    return ((fit + val) / y.size, fit / (split * m),
            val / ((len(z) - split) * m) if split < len(z) else None)


def fit_projection(a, bf, x, method="svd", chunk=512):
    """Return little-endian FP16 L, R and JSON-safe diagnostics without mutation.

    a.order maps physical columns to native columns. a.base.dense(slice) is
    already in physical order and includes the gain. bf.dense(slice) is in
    native order. x contains native activations, prior to gain and permutation.
    'svd' and 'ridge' fit all rows. 'select' fits the first two thirds, chooses
    on the last third (including v6 unchanged), and never refits on that split.
    """
    if method not in ("svd", "ridge", "select"):
        raise ValueError("Expected svd, ridge or select")
    if not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError("Chunk must be a positive row count")
    x = np.asarray(x)
    if x.ndim != 2 or x.dtype.kind != "f" or not x.size:
        raise ValueError("Calibration must be a nonempty floating matrix")
    t, n = x.shape
    if method == "select" and t < 3:
        raise ValueError("Need at least three calibration rows for select")
    split = 2*t//3 if method == "select" else t
    m = len(a.left)
    if not m or a.left.shape != (m, K) or a.right.shape != (K, n):
        raise ValueError("Expected rank-four OQ6 factors")
    old = _storage(a.left, a.right)
    p = a.order
    if p is not None:
        p = np.asarray(p)
        if p.dtype.kind not in "iu" or not np.array_equal(np.sort(p), np.arange(n)):
            raise ValueError("Invalid column permutation")
    z = np.ascontiguousarray(x if p is None else x[:, p], dtype="f")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite calibration input")

    def residual():
        for start in range(0, m, chunk):
            sl = slice(start, min(start + chunk, m))
            ref = bf.dense(sl)
            core = a.base.dense(sl)
            if ref.shape != (sl.stop - start, n) or core.shape != ref.shape:
                raise ValueError("Projection row shape mismatch")
            if ref.dtype.kind != "f" or core.dtype.kind != "f":
                raise ValueError("dense() must return floating-point rows")
            e = np.subtract(ref if p is None else ref[:, p], core, dtype="f", order="C")
            if not np.isfinite(e).all():
                raise ValueError("Non-finite source residual")
            del ref, core
            yield sl, e

    y = np.empty((t, m), dtype="f")
    for sl, e in residual():
        y[:, sl] = z @ e.T
    del e
    if not np.isfinite(y).all():
        raise ValueError("Non-finite residual output")

    pairs = {"old": old}
    errors = {"old": _errors(old, z, y, split, chunk)}
    rank, failures = None, []
    for name in (("ridge", "svd") if method == "select" else (method,)):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if name == "svd":
                    pair, rank = _svd(y[:split], residual, n)
                else:
                    pair = _ridge(z[:split], y[:split], old)
                errors[name] = _errors(pair, z, y, split, chunk)
                pairs[name] = pair
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            failures.append(f"{name}: {exc}")
    if method == "select":
        chosen = min(errors, key=lambda name: errors[name][2])
    else:
        chosen = method if method in errors else "old"
    l, r = pairs[chosen]
    stats = dict(method=method, chosen=chosen, n_fit=split, n_val=t-split,
                 rank=rank, fallback=" | ".join(failures) or None,
                 old_mse=errors["old"][0], new_mse=errors[chosen][0],
                 old_fit_mse=errors["old"][1], new_fit_mse=errors[chosen][1],
                 old_val_mse=errors["old"][2], new_val_mse=errors[chosen][2])
    return l, r, stats
