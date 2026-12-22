"""Simboli di byte cubici, indipendenti dal formato del file.

Ogni tessera è una sequenza consecutiva di k³ byte. Rotazioni proprie e
traslazioni modulo 256 sono invertibili senza approssimare alcun valore.
Il primo byte di ogni prototipo è zero per costruzione e viene omesso.
Il chiamante applica il compressore finale e verifica il digest del blocco.
"""
from functools import lru_cache
from itertools import permutations, product
import struct
import numpy as np

_HEADER = struct.Struct('<BQ')
_COUNT = struct.Struct('<H')
_GROUP = 32768
_SAMPLE = 9216

def _check(ok):
    if not ok:
        raise ValueError('Flusso cubico non valido')

@lru_cache(maxsize=3)
def _geometry(k):
    _check(k in (2,3,4))
    x = np.arange(k**3).reshape((k,)*3)
    turns = []
    for order in permutations(range(3)):
        parity = sum(order[i]>order[j] for i in range(3) for j in range(i+1,3)) % 2
        for flips in product((False, True), repeat=3):
            if (parity + sum(flips)) % 2:
                continue
            slices = tuple(slice(None,None,-1 if b else 1) for b in flips)
            turns.append(x.transpose(order)[slices].ravel())
    turns = np.stack(turns)
    # I dodici spigoli uniscono coppie di vertici che differiscono in un solo asse.
    ends = np.array([(x[p], x[p[:i]+(k-1,)+p[i+1:]])
                     for p in product((0,k-1),repeat=3) for i in range(3) if p[i]==0])
    return turns, np.argsort(turns,axis=1), ends

def _keys(x):
    return np.ascontiguousarray(x).view('V'+str(x.shape[1])).ravel()

def _canonical(x,k):
    """Ordine lessicografico sulle 24 rotazioni dopo la sottrazione del vertice."""
    turns = _geometry(k)[0]
    width = k**3
    bases = np.empty_like(x)
    angles = np.empty(len(x),'u1')
    shifts = np.empty(len(x),'u1')
    # Al massimo 24 × 64 KiB di proiezioni per iterazione.
    batch = 65536//width
    for start in range(0,len(x),batch):
        part = x[start:start+batch]
        rotated = np.take(part,turns,axis=1)
        offsets = rotated[:,:,0].copy()
        rotated -= offsets[:,:,None]
        # Le prime otto celle selezionano rapidamente il minimo. In caso
        # di parità vengono confrontate tutte le celle della tessera.
        prefix = rotated[:,:,:8].view('>u8')[:,:,0]
        row = np.arange(len(part))
        angle = prefix.argmin(axis=1)
        if width>8:
            ties = (prefix==prefix[row,angle,None]).sum(axis=1)>1
            if ties.any():
                keys = rotated[ties].view('V'+str(width))[:,:,0]
                angle[ties] = np.argsort(keys,axis=1,kind='stable')[:,0]
        dest = slice(start,start+len(part))
        bases[dest] = rotated[row,angle]
        angles[dest] = angle
        shifts[dest] = offsets[row,angle]
    return bases,angles,shifts

def _score(raw,k):
    w = k**3
    rows = np.frombuffer(raw,'u1',count=(len(raw)//w)*w).reshape(-1,w)
    if len(rows)<8:
        return 0
    # Eliminare le ripetizioni banali limita i falsi positivi su zeri e testo.
    _,first = np.unique(_keys(rows),return_index=True)
    if len(first)<3:
        return 0
    x = rows[first]
    ends = _geometry(k)[2]
    d = x[:,ends[:,0]] - x[:,ends[:,1]]
    signature = np.sort(np.minimum(d,-d),axis=1)
    possible = len(x)-len(np.unique(_keys(signature)))
    if possible < max(2,len(rows)//16):
        return 0
    # L'invariante è solo un filtro. Il riuso va confermato con le chiavi esatte.
    count = len(np.unique(_keys(_canonical(x,k)[0])))
    if len(x)-count < max(2,len(rows)//16):
        return 0
    cost = count*(w-1) + len(rows)*(3 if count<=256 else 4)
    return 1-cost/(len(rows)*w)

def _encode(data,k):
    w = k**3
    count,rem = divmod(len(data),w)
    rows = np.frombuffer(data,'u1',count=count*w).reshape(-1,w)
    out = bytearray(_HEADER.pack(k,len(data)))
    for i in range(0,count,_GROUP):
        bases,angles,shifts = _canonical(rows[i:i+_GROUP],k)
        _,first,ids = np.unique(_keys(bases),return_index=True,return_inverse=True)
        n = len(first)
        out.extend(_COUNT.pack(n))
        out.extend(bases[first,1:].tobytes())
        out.extend(ids.astype('u1' if n<=256 else '<u2').tobytes())
        out.extend(angles.tobytes())
        out.extend(shifts.tobytes())
        if len(out)+rem>=len(data):
            return None
    out.extend(data[count*w:])
    return bytes(out) if count and len(out)<len(data) else None

def candidates(data:bytes):
    """Al massimo una trasformazione, sempre più corta del blocco in ingresso."""
    if len(data)<64:
        return
    sample = data[:_SAMPLE]
    score,k = max((_score(sample,k),k) for k in (2,3,4))
    if score>0:
        blob = _encode(data,k)
        if blob is not None:
            yield 'cube'+str(k),blob

def restore(transformed:bytes,raw_len:int):
    """Inverte un singolo blocco controllando dimensioni, indici e orientamenti."""
    view = memoryview(transformed)
    _check(_HEADER.size<=len(view)<raw_len)
    k,n = _HEADER.unpack_from(view)
    _check(n==raw_len and k in (2,3,4))
    w = k**3
    count,rem = divmod(n,w)
    _check(count>0 and _HEADER.size+3*count+rem<=len(view))
    inv = _geometry(k)[1]
    pos = _HEADER.size
    out = bytearray()
    for start in range(0,count,_GROUP):
        m = min(count-start,_GROUP)
        _check(pos+2<=len(view)-rem)
        size = _COUNT.unpack_from(view,pos)[0]
        pos+=2
        _check(1<=size<=m)
        width = 1 if size<=256 else 2
        end = pos+size*(w-1)+m*(width+2)
        _check(end<=len(view)-rem)
        bases = np.zeros((size,w),'u1')
        bases[:,1:] = np.frombuffer(view,'u1',size*(w-1),pos).reshape(size,w-1)
        pos+=size*(w-1)
        ids = np.frombuffer(view,'u1' if width==1 else '<u2',m,pos)
        pos+=m*width
        angles = np.frombuffer(view,'u1',m,pos)
        shifts = np.frombuffer(view,'u1',m,pos+m)
        pos=end
        _check(ids.max()<size and angles.max()<24)
        _check(np.all(np.bincount(ids,minlength=size)>0))
        values = np.take_along_axis(bases[ids],inv[angles],axis=1)
        values+=shifts[:,None]
        out.extend(values.tobytes())
    _check(pos+rem==len(view))
    out.extend(view[pos:])
    _check(len(out)==n)
    return bytes(out)

def demo():
    """Controllo favorevole da 512 KiB, 32 prototipi casuali di 64 byte."""
    rng = np.random.default_rng(4111)
    bases = rng.integers(0,256,(32,64),dtype='u1')
    ids = rng.integers(0,len(bases),8192)
    angles = rng.integers(0,24,len(ids))
    offsets = rng.integers(0,256,(len(ids),1),dtype='u1')
    return (np.take_along_axis(bases[ids],_geometry(4)[0][angles],axis=1)+offsets).tobytes()
