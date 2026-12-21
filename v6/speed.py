"""Decode greedy a batch 1 su due prefissi di calibrazione. Solo CPU Linux.

Confronto appaiato. L'ordine della coppia si inverte secondo lo schema AB, BA,
BA, AB, per evitare di associare sempre il primo turno allo stesso prefisso.
Ogni coppia usa lo stesso prefisso per i due modelli. Una coppia con page
fault maggiori durante il decode viene registrata e ripetuta per intero.

La modalità --check-only confronta separatamente tutti i logit prodotti dal
percorso denso e dalla cache KV senza cronometrarli.
"""
import argparse
import csv
import json
import math
import mmap
import os
from pathlib import Path
import resource
import statistics
import time


def prepare(net, prompt, steps):
    """Conserva i KV del prefisso e la prima scelta greedy, fuori dal timer."""
    kv = net.new_kv(len(prompt) + steps + 2)
    for i, token in enumerate(prompt):
        logits = net.step(token, i, kv)
    return kv, int(logits.argmax())


def decode(net, state, prefix, steps):
    # step riscrive il singolo slot KV e accede soltanto agli slot 0..pos.
    # Il prefisso resta intatto anche dopo un'altra generazione più lunga.
    kv, token = state
    ids = []
    for pos in range(prefix, prefix + steps):
        token = int(net.step(token, pos, kv).argmax())
        ids.append(token)
    return ids


def faults():
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def scheduled(names, index):
    return names if index % 4 in (0, 3) else names[::-1]


def prepare_pages(models, active):
    """Fuori cronometro, rendi residente un solo archivio alla volta.

    Rilascia le pagine mappate dell'altro lettore, senza modificare i file.
    Consiglia al kernel di liberare anche la cache del file non attivo.
    """
    for name, net in models.items():
        data = getattr(net, 'file', None)
        if name != active and data is not None:
            data._mmap.madvise(mmap.MADV_DONTNEED)
            with open(data.filename, 'rb') as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    current = getattr(models[active], 'file', None)
    if current is not None:
        current[::mmap.PAGESIZE].sum()


def measure(models, prompts, steps, pairs, retries, threads, stream):
    states = {}
    prefix = len(prompts[0])
    if len(prompts) != 2 or prefix == 0 or len(prompts[1]) != prefix:
        raise ValueError('Occorrono due prefissi della stessa lunghezza')
    for name, net in models.items():
        prepare_pages(models, name)
        states[name] = [prepare(net, p, steps) for p in prompts]
        print('warm', name, flush=True)

    writer = None
    references = {}
    rows = []
    for i in range(pairs):
        p = i % 2
        for attempt in range(retries + 1):
            trial = []
            for order, name in enumerate(scheduled(tuple(models), i), 1):
                net = models[name]
                prepare_pages(models, name)
                state = states[name][p]
                decode(net, state, prefix, min(2, steps))
                before = faults()
                start = time.perf_counter_ns()
                ids = decode(net, state, prefix, steps)
                seconds = (time.perf_counter_ns() - start) / 1e9
                major = faults() - before
                key = (name, p)
                repeated = key in references
                same = ids == references.setdefault(key, ids)
                trial.append(dict(variant=name, pair=i + 1, attempt=attempt + 1,
                                  order=order, prompt=p, prefix=prefix, steps=steps,
                                  seconds=seconds, tokens_s=steps / seconds, threads=threads,
                                  repeated=repeated, matches_initial=same, major_faults=major))
            deterministic = all(v['matches_initial'] for v in trial)
            valid = deterministic and not any(v['major_faults'] for v in trial)
            for record in trial:
                record['used'] = valid
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                rows.append(record)
            stream.flush()
            print('pair', i + 1, 'attempt', attempt + 1,
                  [(v['variant'], round(v['tokens_s'], 3), v['major_faults']) for v in trial],
                  'ok' if valid else 'excluded', flush=True)
            if not deterministic:
                raise RuntimeError('Sequenza greedy non riproducibile con lo stesso prefisso')
            if valid:
                break
        else:
            raise RuntimeError('Page fault maggiori persistenti durante il decode')
    return rows


def spread(values):
    med = statistics.median(values)
    return dict(median=med, min=min(values), max=max(values),
                mad=statistics.median(abs(x - med) for x in values))


def summarize(rows):
    used = [r for r in rows if r['used']]
    names = sorted({r['variant'] for r in used})
    if not used or any(r['major_faults'] or not r['matches_initial'] for r in used):
        raise ValueError('Misurazioni mancanti o non valide')
    groups = {name: {} for name in names}
    for r in used:
        d = groups[r['variant']]
        if r['pair'] in d:
            raise ValueError('Misurazione duplicata')
        if not math.isfinite(r['tokens_s']) or r['tokens_s'] <= 0:
            raise ValueError('Frequenza non valida')
        d[r['pair']] = r
    summary = dict(pairs=len(groups[names[0]]),
                   rejected_trials=len(rows) - len(used),
                   total_major_faults=sum(r['major_faults'] for r in rows),
                   checked_repetitions=sum(r['repeated'] for r in used),
                   tokens_s={name: spread([r['tokens_s'] for r in d.values()])
                             for name, d in groups.items()})
    if len(names) == 2:
        base, v6 = groups['D'], groups['v6']
        keys = ('attempt', 'prompt', 'prefix', 'steps', 'threads')
        if base.keys() != v6.keys() or any(
                any(base[i][k] != v6[i][k] for k in keys) for i in base):
            raise ValueError('Coppie incomplete o disomogenee')
        rates = summary['tokens_s']
        ratio = rates['v6']['median'] / rates['D']['median']
        ratios = [v6[i]['tokens_s'] / base[i]['tokens_s'] for i in sorted(base)]
        summary.update(v6_over_D_medians=ratio, change_pct=100 * (ratio - 1),
                       v6_over_D_by_pair=ratios, paired_ratio=spread(ratios))
    return summary


def check_logits(net, prompt, vocab, chunk=4096):
    """Verifica inclusa la proiezione finale, accumulando il confronto in FP64."""
    import numpy as np
    tokens = np.asarray(prompt, dtype=np.int32)
    hidden = net.hidden(tokens[None, :])
    dense = np.concatenate([
        hidden @ net.head.dense(slice(start, min(start + chunk, vocab))).T
        for start in range(0, vocab, chunk)
    ], axis=1)
    kv = net.new_kv(len(prompt))
    step = np.stack([net.step(int(t), pos, kv).copy() for pos, t in enumerate(tokens)])
    if dense.shape != (len(prompt), vocab) or dense.shape != step.shape:
        raise ValueError('Dimensioni dei logit inattese')
    delta = dense.astype(np.float64) - step
    if not np.isfinite(delta).all():
        raise ValueError('Logit non finiti')
    top = dense.argmax(axis=1)
    actual = step.argmax(axis=1)
    count = int((top == actual).sum())
    return dict(positions=len(tokens), vocab=vocab, top_match=count,
                max_abs=float(np.abs(delta).max()),
                rms=float(np.sqrt(np.mean(delta ** 2))),
                passed=bool(count == len(tokens) and np.abs(delta).max() < .05))


def configure(threads):
    # Stessi parametri del benchmark storico, prima di caricare BLAS e OpenMP.
    cfg = dict(OQ_ARCHIVE_ONLY='1', SIZE='xl', OPENBLAS_NUM_THREADS='1',
               QTHREADS=str(threads), OMP_NUM_THREADS=str(threads),
               OMP_WAIT_POLICY='ACTIVE', OMP_DYNAMIC='false',
               GOMP_SPINCOUNT='1000000', TOKENIZERS_PARALLELISM='false')
    os.environ.update(cfg)
    return cfg


def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    path.write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', help='Archivio v6')
    parser.add_argument('--out', type=Path, default=Path('work/speed'))
    parser.add_argument('--only', choices=['D', 'v6'], help='Misura un solo modello')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--prefix', type=int, default=24)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--check-only', action='store_true',
                        help='Verifica soltanto la cache KV di v6 su 8 posizioni')
    opts = parser.parse_args()
    if opts.only != 'D' and opts.archive is None:
        parser.error('Specificare un archivio v6')
    if opts.check_only and opts.only == 'D':
        parser.error('Il controllo richiede v6')
    if min(opts.steps, opts.prefix, opts.threads, opts.pairs) <= 0 or opts.retries < 0:
        parser.error('Parametri non validi')
    if opts.prefix + opts.steps > 1024:
        parser.error('Prefisso e decode superano 1024 posizioni')
    env = configure(opts.threads)
    import qwen

    opts.out.mkdir(parents=True, exist_ok=True)
    data = json.loads((qwen.BASE / 'data' / 'calibration.json').read_text(encoding='utf-8'))
    prompts = [qwen.TOKEN.encode(t, add_special_tokens=False).ids for t in data[:2]]
    models = {}
    if not opts.check_only and opts.only != 'v6':
        models['D'] = qwen.Net('D')
    if opts.only != 'D':
        from runtime6 import open_model
        models['v6'] = open_model(opts.archive)
    if opts.check_only:
        check = check_logits(models['v6'], prompts[0][:8], qwen.VOC)
        save(opts.out / 'kv.json', check)
        if not check['passed']:
            raise SystemExit('Disaccordo fra prefill denso e cache KV')
        return
    if any(len(p) < opts.prefix for p in prompts):
        parser.error('Testi di calibrazione troppo corti per il prefisso')
    prompts = [p[:opts.prefix] for p in prompts]
    summary_file = opts.out / 'speed.json'
    summary_file.unlink(missing_ok=True)
    with (opts.out / 'speed.csv').open('w', newline='', encoding='utf-8') as stream:
        rows = measure(models, prompts, opts.steps, opts.pairs, opts.retries, opts.threads, stream)
    result = summarize(rows)
    result.update(page_warmup="release inactive mapping and file cache, touch active pages, two untimed decode steps", env=env, batch=1, prefix=opts.prefix, steps=opts.steps,
                  retries=opts.retries, prompts=len(prompts))
    save(summary_file, result)


if __name__ == '__main__':
    main()
