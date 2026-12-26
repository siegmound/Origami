"""One model and one backend at a time. Immutable inputs and atomic batch checkpoints."""
import csv
import json
from pathlib import Path
import resource
import numpy as np
from engine7 import open_net
from measure7 import write_rows
from storage7 import npfile,record,save,atomic
from diagnostics import SCENES,BASES,Local,run_batch,paired,compare_scores
from engine7 import NAMES
from backend import selfcheck


def read_batch(path, ids, scene, vocab, capture):
    with np.load(path,allow_pickle=False) as data:
        if not np.array_equal(data['ids'],ids) or str(data['scene'])!=scene:
            raise ValueError(f'Unpaired checkpoint {path}')
        nll,top,logits = (data[k] for k in ('nll','top','logits'))
        meta = json.loads(str(data['meta']))
    if (nll.shape!=ids[:,1:].shape or top.shape!=nll.shape
            or logits.shape!=(min(capture,nll.size),vocab)
            or not np.isfinite(nll).all() or not np.isfinite(logits).all()
            or top.min()<0 or top.max()>=vocab):
        raise ValueError(f'Bad checkpoint {path}')
    return nll,top,logits,meta


def numeric_summary(batches):
    totals = {}
    for batch in batches:
        for row in batch:
            k = (row['layer'],row['family'])
            r = totals.setdefault(k,dict(layer=k[0],family=k[1],A=0.,V70=0.,elements=0))
            r['elements'] += row['elements']
            for name in ('A','V70'):
                r[name] += row[name]*row['elements']
    rows = []
    for r in totals.values():
        for name in ('A','V70'):
            r[name] /= r['elements']
        r['reduction_pct'] = 100*(1-r['V70']/r['A']) if r['A']>0 else None
        rows.append(r)
    gains = [r['reduction_pct'] for r in rows if r['reduction_pct'] is not None]
    return rows,dict(count=len(rows),improved=sum(v>0 for v in gains),
                     median_pct=float(np.median(gains)) if gains else None)


def trace_summary(stats):
    output = []
    for label,records in stats.items():
        by_index = {}
        for record in records:
            for row in record['layer_rows']:
                p = by_index.setdefault(row['boundary'],[0.,0.])
                p[0] += row['reference_sq']
                p[1] += row['difference_sq']
        for k,(ref,err) in sorted(by_index.items()):
            if ref<=0:
                raise ValueError('zero teacher norm')
            output.append(dict(scene=label,boundary=k,relative_l2=float(np.sqrt(err/ref))))
    return output


def calibration(rows, manifest):
    if 'projections.csv' not in manifest['source_files']:
        return None
    with (Path(manifest['source'])/'projections.csv').open() as f:
        original = {r['name']:r for r in csv.DictReader(f)}
    if len(original)!=len(rows):
        raise ValueError('Wrong number of calibration rows')
    names = dict(zip(('q','k','v','o','gate','up','down'),NAMES,strict=True))
    for r in rows:
        key = f"model.layers.{r['layer']}.{names[r['family']]}.weight"
        v = original[key]
        a,b = float(v['old_mse']),float(v['new_mse'])
        r.update(cal_A=a,cal_V70=b,cal_reduction_pct=100*(1-b/a) if a>0 else None)
    gains = [r['cal_reduction_pct'] for r in rows if r['cal_reduction_pct'] is not None]
    return dict(improved=sum(v>0 for v in gains),median_pct=float(np.median(gains)) if gains else None)


def metrics(values, ref, stats):
    r = paired(values['nll'],ref['nll'])
    r['top1'] = float((values['top']==values['ids'][:,1:]).mean())
    for k in ['wall_s','compute_s','transfer_s','h2d','d2h','products']:
        r[k] = sum(s[k] for s in stats)
    r['predictions'] = values['nll'].size
    return r


def one_panel(out, models, dev, panel, ids, labels, batch, old=None):
    diagnostic = panel=='diagnostic'
    cp = out/'blocks'/panel
    cp.mkdir(parents=True,exist_ok=True)
    vocab,depth = models['A'].vocab,len(models['A'].layers)
    parts = {k:[] for k in labels}
    observed = (*BASES,'R0')
    for start in range(0,len(ids),batch):
        chunk = ids[start:start+batch]
        capture = 8 if not start else 0
        bank = {}
        def target(label):
            return cp/f'{start:04d}-{label}.npz'
        trace_needed = diagnostic and any(not target(n).exists() for n in observed)
        for label in labels:
            path = target(label)
            if not path.exists() or (label=='BF' and trace_needed):
                local = Local(models,dev,depth) if diagnostic and label=='BF' else None
                trace = bank if diagnostic and label in observed else None
                print('START',out, panel, label, start,flush=True)
                nll,top,logits,stats = run_batch(models,label,chunk,dev,trace,local,capture)
                if not path.exists():
                    npfile(path,ids=chunk,scene=label,nll=nll,top=top,logits=logits,
                           meta=json.dumps(stats,allow_nan=False))
                else:
                    cached = read_batch(path,chunk,label,vocab,capture)
                    np.testing.assert_allclose(cached[0],nll,atol=1.e-5,rtol=1.e-5)
                print('DONE',label,round(stats['wall_s'],2),'s',flush=True)
            parts[label].append(read_batch(path,chunk,label,vocab,capture))
            if label=='R0':
                bank.clear()
    arrays,stats,summary = {},{},{}
    for label,z in parts.items():
        nll,top,logits = (np.concatenate([v[k] for v in z]) for k in range(3))
        arrays[label] = dict(ids=ids,nll=nll,top=top,logits=logits)
        stats[label] = [v[3] for v in z]
        npfile(out/f'{panel}-{label}.npz',**arrays[label])
    reference = arrays['A'] if 'A' in arrays else old['A']
    teacher = arrays['BF'] if 'BF' in arrays else old['BF']
    for label,values in arrays.items():
        r = metrics(values,reference,stats[label])
        r['vs_BF_pct'] = paired(values['nll'],teacher['nll'])['delta_pct']
        if old is not None and label in old:
            prior = old[label]
            r['vs_frozen'] = dict(delta_ppl=float(r['ppl']-np.exp(prior['nll'].mean())),
                                    max_nll=float(np.max(np.abs(values['nll']-prior['nll']))),
                                    top1_changes=int((prior['top']!=values['top']).sum()))
        summary[label] = r
    return summary,stats


def save_report(out,res):
    lines = [f"# DIAG-01 · {res['size']}B · {out.name}",'',
             'Prefill denso FP32. Tempi di parete per scenario con trasferimenti e raccolta delle metriche.',
             'Il tempo di BF sul pannello diagnostico comprende anche le proiezioni locali di A e V70.',
             'Le sostituzioni per famiglia agiscono su tutti gli strati di A. Gli effetti non sono additivi.',
             'Le variazioni sono rispetto ad A sullo stesso pannello. IC 95% appaiati per articolo, esplorativi e senza correzione multipla.',
             '',f"Pannello diagnostico · {res['panel_mode']}.",'']
    if res.get('local'):
        m = res['local']
        if res.get('calibration'):
            c = res['calibration']
            lines += [f"Calibrazione v7.0 · {c['improved']}/{m['count']} miglioramenti, riduzione mediana {c['median_pct']}%."]
        lines += [f"MSE locale migliorata in {m['improved']}/{m['count']} proiezioni. Riduzione mediana {m['median_pct']}%.",
                  'La frontiera 0 in layers.csv è dopo l’embedding. Le successive seguono ogni blocco prima della norma finale.','']
    lines += [f"Payload dei fattori R4 · {res['factor_bytes']} byte. R0 è una prova in memoria, senza riscrivere il file.",'']
    for panel,entries in res['results'].items():
        lines += ['## '+panel,'']
        if panel in res['frozen_ppl']:
            lines += ['PPL CPU v7.0 · '+', '.join(f'{k} {v:.6f}' for k,v in res['frozen_ppl'][panel].items()),'']
        lines += ['| Variante | PPL | Δ % su A [IC 95%] | Δ % su BF [IC 95%] | Secondi |',
                  '|---|---:|---:|---:|---:|']
        for label,r in entries.items():
            c = r['delta_pct']
            d = r['vs_BF_pct']
            lines.append(f"| {label} | {r['ppl']:.6f} | {c['estimate']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] | {d['estimate']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] | {r['wall_s']:.3f} |")
        lines.append('')
    if res['panel_mode']!='validation':
        lines.append('Verificare la provenienza del pannello. Un pilot_only usa soltanto i due prefissi di velocità e non sostituisce una verifica su nuovi articoli.')
    if res['panel_mode'] in ('pilot_only','unavailable'):
        lines.append('Le nove sostituzioni sono state eseguite sui 58 articoli storici come analisi esplorativa.')
    if out.name=='cpu':
        lines.append('Per R0 su storico e conferma si usano le NLL di A della v7.0 come riferimento.')
    lines.append('R0 disattiva solo le due moltiplicazioni dei fattori. Il file A rimane intatto.')
    atomic(out/'REPORT.md',lambda f:f.write(('\n'.join(lines)+'\n').encode()))


def backend_run(out, dev, manifest, paths, panels, old, threads, batch):
    out.mkdir(parents=True,exist_ok=True)
    probe = selfcheck(dev)
    identity = {k:v for k,v in dev.info.items() if k not in ('peak_buffer_bytes','free_bytes')}
    identity.update(manifest=manifest,threads=threads,batch=batch)
    if (out/'identity.json').exists():
        if record(out/'identity.json')!=identity:
            raise ValueError('Different backend or inputs, choose a new output directory')
    elif any(out.iterdir()):
        raise ValueError(f'Occupied directory {out}')
    else:
        save(out/'identity.json',identity)
    models = {k:open_net(p,'A' if k=='V70' else k,threads) for k,p in paths.items()}
    result = dict(size=manifest['size'],hardware=dev.info,probe_error=probe,
                  factor_bytes=record(Path(manifest['source'])/'fit.json')['factor_bytes'],
                  panel_mode=manifest['diagnostic']['mode'],results={},frozen_ppl={})
    fallback = result['panel_mode'] in ('pilot_only','unavailable')
    if 'diagnostic' in panels:
        samples = panels['diagnostic']
        diagnostic_labels = (*BASES,'R0') if fallback else SCENES
        summary,stats = one_panel(out,models,dev,'diagnostic',samples,diagnostic_labels,min(batch,16))
        rows,result['local'] = numeric_summary([r['local_rows'] for r in stats['BF']])
        if len(rows)!=7*len(models['BF'].layers):
            raise ValueError('wrong projection count')
        result['calibration'] = calibration(rows,manifest)
        write_rows(out/'local.csv',rows)
        layers = trace_summary(stats)
        write_rows(out/'layers.csv',layers)
        result['layers'] = layers
        result['results']['diagnostic'] = summary
        save(out/'diagnostic.json',result)
    for panel in ('confirmation','history'):
        labels = ('R0',) if out.name=='cpu' else (*BASES,'R0')
        if panel=='history' and fallback:
            labels = (*labels,*(k for k in SCENES if k.startswith('restore_')))
        results,_ = one_panel(out,models,dev,panel,panels[panel],labels,batch,old[panel])
        result['results'][panel] = results
        result.setdefault('frozen_ppl',{})[panel] = {
            k:float(np.exp(v['nll'].mean())) for k,v in old[panel].items()}
        save(out/(panel+'.json'),results)
    result['rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_report(out,result)
    save(out/'summary.json',result)
    return result


def compare(out):
    cpu,gpu = [record(out/name/'summary.json') for name in ('cpu','cuda')]
    rows = []
    for panel,entries in cpu['results'].items():
        for label,c in entries.items():
            g = gpu['results'][panel][label]
            file = f'{panel}-{label}.npz'
            with np.load(out/'cpu'/file,allow_pickle=False) as a, np.load(out/'cuda'/file,allow_pickle=False) as b:
                r = compare_scores(a,b)
            rows.append(dict(panel=panel,scene=label,cpu_s=c['wall_s'],cuda_s=g['wall_s'],
                             cpu_over_cuda=c['wall_s']/g['wall_s'],**r))
    write_rows(out/'cpu_cuda.csv',rows)
    frozen = [dict(panel=p,scene=k,**r['vs_frozen']) for p,entries in gpu['results'].items()
              for k,r in entries.items() if 'vs_frozen' in r]
    write_rows(out/'cuda_vs_v70_cpu.csv',frozen)
    passed = all(r['check'] for r in rows) and all(abs(r['delta_ppl'])<.001 for r in frozen)
    report = ['# Confronto CPU e CUDA','',
              'Controllo numerico complessivo · '+('PASS' if passed else 'REVIEW'),
              'Tempi indicativi di prefill, incluse copie e metriche. Un solo passaggio per batch, nessuna stima di token/s in decode.',
              'La GPU calcola i prodotti principali e la testa. CPU per espansione, rango, attenzione e normalizzazione.',
              '', '| Pannello | Variante | Δ PPL % | Max Δ logit | Top-1 diversi | CPU s | Ibrido s | CPU/ibrido |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        report.append(f"| {r['panel']} | {r['scene']} | {r['ppl_change_pct']:+.6f} | {r['max_logit']:.6g} | {r['top1_disagreements']} | {r['cpu_s']:.2f} | {r['cuda_s']:.2f} | {r['cpu_over_cuda']:.3f} |")
    report += ['','## Riferimenti CPU già misurati nella v7.0','',
               '| Pannello | Variante | Δ PPL assoluta con segno | Max Δ NLL | Top-1 diversi |',
               '|---|---|---:|---:|---:|']
    for r in frozen:
        report.append(f"| {r['panel']} | {r['scene']} | {r['delta_ppl']:+.6f} | {r['max_nll']:.6g} | {r['top1_changes']} |")
    if 'local' in cpu:
        with (out/'cpu/local.csv').open() as a,(out/'cuda/local.csv').open() as b:
            cr,gr = list(csv.DictReader(a)),list(csv.DictReader(b))
        if [(i['layer'],i['family']) for i in cr]!=[(i['layer'],i['family']) for i in gr]:
            raise ValueError('unpaired projections')
        changes = [dict(layer=x['layer'],family=x['family'],
                        **{k:float(y[k])-float(x[k]) for k in ('A','V70')}) for x,y in zip(cr,gr)]
        write_rows(out/'local_cuda_minus_cpu.csv',changes)
        changes = []
        for x,y in zip(cpu['layers'],gpu['layers'],strict=True):
            if (x['scene'],x['boundary'])!=(y['scene'],y['boundary']):
                raise ValueError('unpaired boundaries')
            changes.append(dict(scene=x['scene'],boundary=x['boundary'],delta=y['relative_l2']-x['relative_l2']))
        write_rows(out/'layers_cuda_minus_cpu.csv',changes)
    atomic(out/'COMPARE.md',lambda f:f.write(('\n'.join(report)+'\n').encode()))
    save(out/'comparison.json',dict(check=passed,paired=rows,frozen=frozen))
    return passed
