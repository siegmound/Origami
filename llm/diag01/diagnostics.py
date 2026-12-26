"""Paired ablations for the frozen v7.0 archives. Dense prefill only."""
import time
import numpy as np
from engine7 import NAMES, Net
from measure7 import interval

FAMILIES = ('q','k','v','o','gate','up','down','embed','head')
BASES = ('BF','D','A','V70')
SCENES = (*BASES, 'R0', *('restore_'+k for k in FAMILIES))


def squared(x):
    return float(np.einsum('ij,ij->',x,x,dtype='d'))


def rounded(x):
    b = np.ascontiguousarray(x,dtype='f').view('<u4')
    return ((b+0x7fff+((b>>16)&1)) & 0xffff0000).view('<f4')


def product(dev, x, w, omit=False):
    if not hasattr(w,'base'):
        return dev.mm(x,w.dense())
    z = x if w.order is None else np.ascontiguousarray(x.T[w.order].T)
    y = dev.mm(z,w.base.dense())
    if not omit and w.left is not None:
        y += (z @ w.right.T) @ w.left.T
    return y


class Local:
    """Compare local outputs at identical, BF16-rounded teacher inputs."""
    def __init__(self, models, dev, depth):
        self.models,self.dev,self.depth = models,dev,depth
        self.rows = []

    def __call__(self, i, j, x):
        x = rounded(x)
        target = product(self.dev,x,self.models['BF'].layers[i][j])
        row = dict(layer=i, family=FAMILIES[j], projection=NAMES[j], elements=target.size)
        for label in ('A','V70'):
            y = product(self.dev,x,self.models[label].layers[i][j])
            row[label] = squared(y-target)/target.size
            del y
        self.rows.append(row)


class Mat:
    def __init__(self, dev, w, i, j, omit, observer):
        self.dev,self.w,self.i,self.j,self.omit,self.observer = dev,w,i,j,omit,observer

    def mm(self, x):
        if self.observer is not None:
            self.observer(self.i,self.j,x)
        return product(self.dev,x,self.w,self.omit)


class Trace(Net):
    """Reuse the frozen forward. RMSNorm sees the residual before each next layer."""
    def __init__(self, net, callback):
        self.__dict__.update(vars(net))
        self._counter = 0
        self._callback = callback

    def _norm(self,x,gain):
        j = self._counter
        self._counter += 1
        if self._callback is not None and j%2==0:
            self._callback(j//2,x)
        return super()._norm(x,gain)


def forward(models, scene, ids, dev, trace=None, local=None):
    if scene not in SCENES or (local is not None and scene!='BF'):
        raise ValueError(scene)
    src = models[scene if scene in BASES else 'A']
    restore = scene.removeprefix('restore_') if scene.startswith('restore_') else None
    net = Trace(src, trace)
    if restore=='embed':
        net.embed = models['BF'].embed
    if restore=='head':
        net.head = models['BF'].head
    net.layers = []
    for i,layer in enumerate(src.layers):
        def wrap(j):
            w = models['BF'].layers[i][j] if restore==FAMILIES[j] else layer[j]
            return Mat(dev,w,i,j,scene=='R0',local)
        net.layers.append(tuple(wrap(j) for j in range(7))+layer[7:])
    h = net.hidden(ids[:,:-1])
    if net._counter != 2*len(src.layers)+1:
        raise ValueError('incompatible RMSNorm order')
    return h,net.head


def score(dev, h, head, targets, vocab, capture=8, chunk=4096):
    y = targets.ravel()
    if len(h)!=len(y) or y.min()<0 or y.max()>=vocab:
        raise ValueError('invalid targets')
    best = np.full(len(y),-np.inf)
    top = np.zeros(len(y),dtype='i4')
    logz = best.copy()
    gold = np.empty_like(best)
    keep = np.empty((min(len(y),capture),vocab),dtype='f')
    rows = np.arange(len(y))
    for j in range(0,vocab,chunk):
        sl = slice(j,min(j+chunk,vocab))
        a = dev.mm(h,head.dense(sl))
        keep[:,sl] = a[:len(keep)]
        ix = np.where((y>=j)&(y<sl.stop))[0]
        gold[ix] = a[ix,y[ix]-j]
        arg = a.argmax(1)
        high = a[rows,arg]
        better = high>best
        top[better] = arg[better]+j
        best[better] = high[better]
        a -= high[:,None]
        np.exp(a,out=a)
        logz = np.logaddexp(logz,high+np.log(a.sum(axis=1,dtype='d')))
    nll = (logz-gold).reshape(targets.shape)
    if not np.isfinite(nll).all() or nll.min() < -1e-5 or not np.isfinite(keep).all():
        raise ValueError('invalid model outputs')
    return nll,top.reshape(nll.shape),keep


def run_batch(models,scene,ids,dev,bank=None,local=None,capture=8):
    layer_rows = []
    def trace(i,x):
        if scene=='BF':
            bank[i] = x.copy()
        ref = bank[i]
        layer_rows.append(dict(boundary=i, reference_sq=squared(ref),
                               difference_sq=squared(x-ref)))
    counters = dev.counters.copy()
    start = time.perf_counter()
    h,head = forward(models,scene,ids,dev,trace if bank is not None else None,local)
    nll,top,logits = score(dev,h,head,ids[:,1:],models['A'].vocab,capture)
    elapsed = time.perf_counter()-start
    stats = {k:v-counters[k] for k,v in dev.counters.items()}
    stats.update(wall_s=elapsed,layer_rows=layer_rows)
    if local is not None:
        if len(local.rows)!=local.depth*7:
            raise ValueError('missing local projections')
        stats['local_rows'] = local.rows
    return nll,top,logits,stats


def paired(nll, reference):
    if nll.shape!=reference.shape or nll.ndim!=2:
        raise ValueError('unpaired scores')
    diff = (nll-reference).mean(axis=1,dtype='d')
    return dict(ppl=float(np.exp(nll.mean(dtype='d'))),
                delta_nll=float(diff.mean()), delta_pct=interval(diff))


def compare_scores(cpu, gpu):
    delta = np.abs(cpu['nll']-gpu['nll'])
    diff = np.abs(cpu['logits']-gpu['logits'])
    if not np.array_equal(cpu['ids'],gpu['ids']) or not np.isfinite(delta).all() or not np.isfinite(diff).all():
        raise ValueError('invalid pairing')
    rel = float(np.expm1((gpu['nll']-cpu['nll']).mean()))
    high = float(diff.max())
    return dict(max_logit=high, positions=len(diff), mean_abs_nll=float(delta.mean()),
                max_abs_nll=float(delta.max()), top1_disagreements=int((cpu['top']!=gpu['top']).sum()),
                ppl_change_pct=100*rel, check=bool(high<.05 and abs(rel)<.0001))
