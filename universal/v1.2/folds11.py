"""Origami 1.1. Ricerca di assi sul solo contenuto di un blocco di byte.

La sonda, compresa l'autocorrelazione, gira soltanto in codifica.
I parametri salvati bastano per l'inversa intera. Le parole parziali in testa
e in coda sono conservate letteralmente. Nessuna conoscenza del tipo di file.
"""
import struct
import numpy as np
import zstandard as zs

HEADER = struct.Struct('<BBBBIII')
WIDTHS = (1, 2, 4, 8)
# L'operazione 0 riordina soltanto. 1 sottrae, 2 sottrae e codifica
# i residui in zigzag, 3 usa XOR. I passi sono in numero di parole.
PLAIN, SUB, ZZ, XOR = range(4)
LINEAR, LANES, BITS = range(3)


def _require(ok):
    if not ok:
        raise ValueError('Parametri geometrici errati')


def _arrange(a, layout):
    if layout == LINEAR:
        return a.tobytes()
    columns = a.view('u1').reshape(-1, a.itemsize).T.copy()
    if layout == LANES:
        return columns.tobytes()
    # I piani di una colonna sono concatenati bit per bit. Anche quando
    # n non è multiplo di otto, ogni colonna codificata pesa esattamente n.
    return b''.join(np.packbits(np.unpackbits(c[:,None], axis=1).T).tobytes()
                    for c in columns)


def _unarrange(data, dt, layout):
    if layout == LINEAR:
        return np.frombuffer(data, dt).copy()
    columns = np.frombuffer(data, 'u1').reshape(dt.itemsize, -1)
    if layout == BITS:
        columns = np.stack([np.packbits(np.unpackbits(c).reshape(8,-1).T, axis=1).ravel()
                            for c in columns])
    return columns.T.copy().reshape(-1).view(dt)


def _forward(a, op, steps):
    if not steps:
        return a
    z = a.copy()
    for q in steps:
        if op == XOR:
            z[q:] = z[q:] ^ z[:-q]
        else:
            z[q:] = z[q:] - z[:-q]
    if op == ZZ:
        z = (z << 1) ^ -(z >> (8*z.itemsize-1))
    return z


def _inverse(a, op, steps):
    if op == ZZ:
        a = (a >> 1) ^ -(a & 1)
    ufunc = np.bitwise_xor if op == XOR else np.add
    for q in reversed(steps):
        stop = len(a) - len(a) % q
        rows = a[:stop].reshape(-1, q)
        ufunc.accumulate(rows, axis=0, dtype=a.dtype, out=rows)
        if stop < len(a):
            a[stop:] = ufunc(a[stop:], a[stop-q:len(a)-q])
    return a


def _words(data, w, offset, big):
    n = (len(data)-offset)//w
    return np.frombuffer(data, ('>u' if big else '<u') + str(w), n, offset).astype(
        '<u'+str(w), copy=False)


def _encode(data, params):
    w, offset, big, op, layout, steps = params
    flags = int(big) | op << 1 | layout << 3
    header = HEADER.pack(w, offset, flags, len(steps), *(steps+(0,)*(3-len(steps))))
    a = _words(data, w, offset, big)
    z = _arrange(_forward(a, op, steps), layout)
    return header + data[:offset] + z + data[offset+len(z):]


def restore(transformed: bytes, raw_len: int) -> bytes:
    """Valida il descrittore prima di allocare i vettori e invertire i passi."""
    _require(type(raw_len) is int and raw_len > 0 and
             len(transformed) == raw_len + HEADER.size)
    w, offset, flags, count, *steps = HEADER.unpack_from(transformed)
    big, op, layout = flags & 1, (flags >> 1) & 3, flags >> 3
    _require(w in WIDTHS and offset < w and count <= 3 and layout <= BITS)
    _require(not (big and w == 1) and not (layout == LANES and w == 1))
    _require((op == PLAIN) == (count == 0) and not (op == PLAIN and layout == LINEAR))
    n = (raw_len-offset)//w
    _require(n > 0 and all(0 < q < n for q in steps[:count]) and not any(steps[count:]))
    start = HEADER.size+offset
    end = start+n*w
    dt = np.dtype('<u'+str(w))
    z = _unarrange(memoryview(transformed)[start:end], dt, layout)
    a = _inverse(z, op, steps[:count])
    if big:
        a.byteswap(inplace=True)
    return transformed[HEADER.size:start] + a.tobytes() + transformed[end:]


def _sample(data):
    # Sceglie fra finestre equidistanti. Tutti gli inizi sono allineati a 8.
    size = min(len(data), 65536)
    starts = sorted(set((len(data)-size)*i//32*8 for i in range(5)))
    def quality(start):
        x = np.frombuffer(data, 'u1', size, start)[::7]
        counts = np.bincount(x, minlength=256)
        return int(len(x)-counts.max())
    start = max(starts, key=quality)
    return data[start:start+size]


def _lags(sample):
    """Picchi su byte numerici e su una proiezione della loro identità."""
    x = np.frombuffer(sample, 'u1')
    n = len(x)
    length = 1 << (2*n-1).bit_length()
    best = []
    for z in (x.astype('f8'), ((x.astype('u4')*2654435761) >> 24).astype('f8')):
        y = np.fft.rfft(z-z.mean(), n=length)
        corr = np.fft.irfft(y.real*y.real + y.imag*y.imag, n=length)[:n//3]
        if not len(corr) or corr[0] <= 0:
            continue
        corr /= corr[0]
        peaks = np.flatnonzero((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:])) + 1
        for low, high in ((2, 33), (33, 513), (513, 4097), (4097, n//3)):
            possible = peaks[(low <= peaks) & (peaks < high) & (corr[peaks] > 0.035)]
            if possible.size:
                best.append(int(possible[np.argmax(corr[possible])]))
    return sorted(set(best))


def candidates(data: bytes):
    """Restituisce fino a due coppie (descrizione, byte trasformati)."""
    if len(data) < 128:
        return
    probe = _sample(data)
    trial = probe[:min(16384,len(probe))]
    compressor = zs.ZstdCompressor(level=1)
    base = len(compressor.compress(trial))
    if base < 36:
        return
    lags = _lags(probe)
    # Quando un campione uniforme è incomprimibile e non mostra picchi
    # all'autocorrelazione, la copia letterale resta disponibile nel contenitore.
    if not lags and base >= len(trial) and len(trial) >= 8192:
        return
    costs = {}
    def assess(a, prefix, op, steps, layouts):
        z = _forward(a,op,steps)
        for layout in layouts:
            key = (*prefix,op,layout,steps)
            if key not in costs:
                b = _arrange(z,layout)
                costs[key] = len(compressor.compress(b)) + len(trial) - len(b)
    finalists = []
    for w in WIDTHS:
        layout = LINEAR if w == 1 else LANES
        choices = []
        for offset in range(w):
            a = _words(trial, w, offset, False)
            prefix = (w,offset,False)
            if w > 1:
                assess(a,prefix,PLAIN,(),(LANES,))
            assess(a,prefix,XOR,(1,),(layout,))
            for big in ((False,True) if w>1 else (False,)):
                x = a.byteswap() if big else a
                params = (w,offset,big)
                assess(x,params,SUB,(1,),(layout,))
                assess(x,params,ZZ,(1,),(layout,))
                choices.append((min(costs[(*params,op,layout,(1,))] for op in (SUB,ZZ)), params))
        finalists.append(min(choices)[1])
    for prefix in finalists:
        w,offset,big = prefix
        a = _words(trial,*prefix)
        cols = LINEAR if w==1 else LANES
        pitches = sorted(set([2,3,4,8] + [q//w for q in lags if q%w==0 and 1<q//w<len(a)//2]))
        pitches = [q for q in pitches if q<len(a)]
        for q in pitches:
            for op in (SUB,ZZ,XOR):
                assess(a,prefix,op,(q,),(cols,))
        axes = sorted(pitches,key=lambda q:min(costs[(*prefix,op,cols,(q,))]
                                              for op in (SUB,ZZ,XOR)))[:3]
        combos = [(1,1)] + [(1,q) for q in axes]
        if len(axes)>1:
            i,j = sorted(axes[:2])
            combos.extend([(i,j),(1,i,j)])
        for steps in combos:
            for op in (SUB,ZZ,XOR):
                assess(a,prefix,op,steps,(cols,))
        # Prova più costosa riservata alle trasformazioni promettenti.
        top = sorted((k for k in costs if k[:3]==prefix),key=costs.get)[:4]
        assess(a,prefix,PLAIN,(),(BITS,))
        for p in top:
            assess(a,prefix,p[3],p[5],(BITS,))
    selected = []
    for key in sorted(costs,key=costs.get):
        w,offset,big,op,layout,steps = key
        if costs[key]+HEADER.size >= base:
            break
        if any((w,op,steps)==(k[0],k[3],k[5]) for k in selected):
            continue
        name = 'w%d%s+%d/%s/%s/%s' % (w,'be' if big else 'le',offset,
                ('plain','sub','zz','xor')[op],('linear','lanes','bits')[layout],
                'x'.join(map(str,steps)) or '1')
        yield name, _encode(data,key)
        selected.append(key)
        if len(selected)==2:
            return
