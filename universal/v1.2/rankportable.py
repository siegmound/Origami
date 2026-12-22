"""Codifica portabile delle sequenze BWT, compatibile con rank11.c.

Il flusso contiene ranghi move-to-front e lunghezze codificati con
aritmetica intera. La dimensione attesa è fornita dal contenitore.
"""
_LIMIT = 1 << 23
_MASK = 0xffffffff


def _process(src, n, reading):
    if not isinstance(n, int) or not 1 <= n <= _LIMIT:
        raise ValueError('Dimensione del blocco non valida')
    if reading and len(src) < 4:
        raise ValueError('Flusso dei ranghi troncato')
    pos = 4 if reading else 0
    code = int.from_bytes(src[:pos], 'big')
    lo, hi = 0, _MASK
    out = bytearray()

    # Tre livelli di conteggi. Per ogni nodo gli indici pari e dispari
    # rappresentano rispettivamente zero e uno. Ogni tipo ha uno spazio proprio.
    global_counts = [0] * (2 * 128 * 2)
    coarse_counts = [0] * (2 * 64 * 128 * 2)
    local_counts = [0] * (2 * 512 * 128 * 2)

    def number(kind, ctx, value, limit):
        nonlocal lo, hi, pos, code
        width = value.bit_length() - 1
        g = kind << 8
        m = ((kind << 6) | (ctx & 63)) << 8
        q = ((kind << 9) | ctx) << 8
        a, b, c = global_counts, coarse_counts, local_counts
        # Prima il numero dei bit oltre l'uno iniziale, poi quei bit.
        bits, remaining, t = 0, -1, 1
        while remaining:
            if remaining < 0:
                node = bits
                bit = int(width > bits)
            else:
                node = 32 + 8 * min(11, bits) + min(7, t)
                bit = (value >> (remaining - 1)) & 1
            j = node << 1
            ag, bm, cq = g + j, m + j, q + j
            a0, a1 = a[ag], a[ag + 1]
            b0, b1 = b[bm], b[bm + 1]
            c0, c1 = c[cq], c[cq + 1]
            p = (4096 * a0 + 2048) // (a0 + a1 + 1)
            p = (4096 * b0 + 6 * p) // (b0 + b1 + 6)
            p = (4096 * c0 + 10 * p) // (c0 + c1 + 10)
            if p < 1:
                p = 1
            elif p > 4095:
                p = 4095
            mid = lo + (((hi - lo) * p) >> 12)
            if reading:
                bit = int(code > mid)
            if bit:
                lo = mid + 1
            else:
                hi = mid
            # I tre limiti e l'arrotondamento sono parte del formato.
            a[ag + bit] += 1
            b[bm + bit] += 1
            c[cq + bit] += 1
            if a0 + a1 >= 4095:
                a[ag] = (a[ag] + 1) >> 1
                a[ag + 1] = (a[ag + 1] + 1) >> 1
            if b0 + b1 >= 511:
                b[bm] = (b[bm] + 1) >> 1
                b[bm + 1] = (b[bm + 1] + 1) >> 1
            if c0 + c1 >= 127:
                c[cq] = (c[cq] + 1) >> 1
                c[cq + 1] = (c[cq + 1] + 1) >> 1
            while lo >> 24 == hi >> 24:
                if reading:
                    if pos >= len(src):
                        raise ValueError('Flusso dei ranghi troncato')
                    code = ((code << 8) | src[pos]) & _MASK
                    pos += 1
                else:
                    out.append(lo >> 24)
                lo = (lo << 8) & _MASK
                hi = ((hi << 8) | 255) & _MASK
            if remaining < 0:
                bits += bit
                if not bit or bits == limit:
                    remaining = bits
            else:
                t = (t << 1) | bit
                remaining -= 1
        return t

    table = bytearray(range(256))
    prev = bytearray(256)
    mean, last, skip, at = 16, 0, 0, 0
    while at < n:
        length, rank = 1, 0
        if not reading:
            ch = src[at]
            rank = table.index(ch)
            end = at + 1
            while end < n and src[end] == ch:
                end += 1
            length = end - at
        scale = min(mean >> 3, 7)
        # Al primo simbolo si somma uno per poter rappresentare il rango zero.
        first = int(at == 0)
        rank = number(0, last + 8 * scale + 64 * skip, rank + first, 8)
        r = rank - first
        if not 0 <= r < 256 or (r == 0 and at):
            raise ValueError('Rango non valido')
        ch = table.pop(r)
        table.insert(0, ch)
        order = min(rank.bit_length() - 1, 7)
        length = number(1, order + 8 * scale + 64 * prev[ch], length, 23)
        if length > n - at:
            raise ValueError('Ripetizione oltre il blocco')
        if reading:
            out.extend(bytes((ch,)) * length)
        skip = min(length.bit_length() - 1, 7)
        prev[ch] = skip
        last = order
        mean += order - ((mean + 4) >> 3)
        at += length

    if reading:
        if pos != len(src) or code != lo:
            raise ValueError('Terminazione del flusso dei ranghi non valida')
    else:
        out.extend(lo.to_bytes(4, 'big'))
    return bytes(out)


def encode(data: bytes) -> bytes:
    """Codifica un blocco di byte già trasformato con BWT."""
    return _process(data, len(data), False)


def decode(payload: bytes, expected: int) -> bytes:
    """Ripristina esattamente il blocco BWT e verifica la terminazione."""
    return _process(payload, expected, True)
