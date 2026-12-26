# DIAG-01 · Origami LLM

Diagnostica offline per Qwen2.5 Base 32B e 72B. Richiede i risultati materializzati di [v7.0 SVD](../fair7/README.md) e i suoi input locali. Nessun download, ricompressione o nuova calibrazione. La suite confronta il prefill denso CPU e il prefill ibrido con cuBLAS FP32. Il benchmark di generazione fused rimane separato.

## Avvio

Da questo checkout, impostare ROOT alla radice della campagna preesistente con src e private. I percorsi di esempio sono locali.

```bash
ROOT=/percorso/campagna
bash llm/diag01/run.sh "$ROOT" --sizes 32 72 --gpu auto
```

Per impostazione predefinita si leggono le sottocartelle 32 e 72 di `$ROOT/private/origami-v70/svd`. Si scrive soltanto nella nuova directory `$ROOT/private/origami-diag01/results` e nello spazio temporaneo di compilazione e test. Gli archivi originali rimangono in sola lettura. Non spostare i file puntati dai vecchi manifest. Sono controllati digest SHA-256, dimensioni, indici, ID e PPL dei pannelli precedenti, anche in ripresa.

- `bash llm/diag01/run.sh --test` compila ed esegue i test sintetici senza modelli. Il test ABI usa una libreria C sulla CPU, iniettata solo nel test. La prova hardware avviene nel preflight della campagna.
- `--preflight` verifica gli input e il backend, senza avviare i modelli. Legge tutti gli shard per calcolarne le impronte. L'avvio normale comprende già questi controlli.
- `--v70 PATH` indica una diversa cartella di origine. `--out PATH` sceglie una nuova cartella dei risultati.
- `--gpu auto` tenta una SGEMM su CUDA e la confronta con un prodotto di riferimento in doppia precisione prima di eseguire le prove. Se le librerie o il dispositivo sono assenti la CPU prosegue. `--gpu required` segnala inoltre l'assenza come esecuzione incompleta. `--gpu off` limita la campagna alla CPU. `--device 0` seleziona il primo dispositivo CUDA visibile.
- `--threads 64` seleziona al massimo un thread per core fisico entro l'affinità concessa. `--batch 32` riguarda i pannelli v7.0. Per la diagnostica si usano al massimo 16 articoli insieme.
- `--holdout PATH` accetta un file locale NPY con ID interi di validazione esterni di forma N × 65, N ≥ 2. Chi lo fornisce deve verificarne la provenienza e la separazione per articolo. È controllata anche la disgiunzione dei prefissi di 24 token.

Servono Linux x86-64, CPU compatibile con i kernel AVX-512 del repository, GCC, g++ con OpenMP, Python 3.11+ e NumPy. Il launcher usa `$ROOT/src/.venv/bin/python` se presente, altrimenti python3. Per un interprete specifico usare FAIR_PYTHON. Per il pannello nuovo da Parquet servono DuckDB e tokenizers. Per la GPU è sufficiente un dispositivo NVIDIA visibile con driver funzionante e librerie condivise CUDA Runtime e cuBLAS compatibili. Il codice cerca le librerie nel loader di sistema, nel virtualenv e nel toolkit. Si possono indicare CUDA_HOME oppure DIAG_CUDA_LIB o attivare il modulo CUDA già installato. Nessuna installazione automatica.

## Pannelli e misure

Si cerca il Parquet WikiText-2 validation con il digest ufficiale già fissato nella suite v7. Si escludono gli otto documenti originari di validation e i prefissi già presenti in calibrazione, velocità, storico e conferma. Si scelgono deterministicamente 16 articoli con 65 ID, ciascuno con 64 predizioni. Il risultato è un pannello diagnostico separato dai dati del fit. La riserva non è una fonte di input.

| Prova | Metodo | Dati |
|---|---|---|
| A · MSE locale | Confronto di A e V70 sull'identico ingresso BF16 del teacher, arrotondato come nella cattura v7.0. Errore sulle uscite lineari, senza bias comune. Confronto con projections.csv se disponibile | Nuovo pannello |
| B · Propagazione | Norma di Frobenius della differenza rispetto a BF16 divisa per la norma di BF16, dopo embedding e dopo ogni blocco residuale. D, A, V70 e R0 usano la propria traiettoria | Nuovo pannello |
| C · Sensibilità | Si sostituisce in A un'intera famiglia con i suoi pesi BF16. Q, K, V, O, gate, up, down, embedding e testa. Bias e norme invariati | Nuovo pannello |
| D · Rango | In A si rimuove il contributo di entrambi i fattori su tutte le proiezioni. Gli altri dati restano identici | Nuovo pannello, conferma e storico |

Se il pannello nuovo manca, i due prefissi di velocità della v7 sono ammessi solo come prova preliminare A/B se disgiunti dalla calibrazione e dai pannelli di qualità. In loro assenza A/B vengono omessi. In entrambi i casi C si sposta sullo storico, D resta attivo e l'uscita è parziale. Nessuna prova sulla conferma guida un nuovo fit.

Le PPL sono calcolate su tutte le predizioni di ciascun pannello. Gli IC percentile al 95% usano 50.000 bootstrap appaiati per articolo. Un Δ negativo per una sostituzione indica PPL minore di A. Un Δ positivo di R0 indica che i fattori originali aiutano. Gli intervalli per famiglia sono esplorativi, senza correzione per confronti multipli. I guadagni non sono sommabili. La sostituzione BF16 eccede il budget e il payload rimosso in R0 non corrisponde a un nuovo file misurato.

## Confronto CPU e GPU

Il codice condivide la semantica di forward con engine7.Net. I due percorsi applicano le stesse permutazioni e scale. Il percorso CUDA trasferisce le proiezioni dense e la testa a blocchi, con SGEMM FP32 pedantic e TF32 disabilitato. La CPU mantiene l'espansione dei pesi, l'embedding, i fattori di rango basso, l'attenzione, le funzioni non lineari e le statistiche. Non serve contenere un intero modello in VRAM. Il limite dei tre buffer espliciti è il minore tra 1 GiB e metà della memoria libera rilevata, esclusi contesto e workspace cuBLAS. La RAM ospita i file mappati, gli stati del teacher e le matrici temporanee.

Sul pannello diagnostico si ricalcolano gli stessi scenari su entrambi i backend. Su storico e conferma si riusano come riferimento CPU i risultati BF16, D, A e V70 già salvati. CUDA ricalcola queste quattro varianti. R0 viene eseguito su entrambi. Il confronto verifica le NLL e i top-1 su tutti i token e l'intero vocabolario sulle prime otto posizioni per le coppie appena eseguite. Le vecchie NLL non permettono di ricostruire i logit storici.

Le soglie diagnostiche per richiedere revisione sono un errore massimo sui logit ≥ 0,05, uno scarto relativo di PPL ≥ 0,01% in valore assoluto per le nuove coppie, o uno scarto assoluto di PPL ≥ 0,001 sui riferimenti v7.0. I disaccordi top-1 vengono riportati separatamente. Queste soglie di parità numerica sono distinte dall'obiettivo di qualità su BF16. Il tempo di prefill comprende copie, calcoli host, proiezioni, metriche e testa. I tempi riguardano un singolo passaggio per batch, sensibile a cache e carico. Non stimano la velocità di decode. Il tempo di BF include anche le misure locali quando attive.

## Ripresa e rapporti

Rilanciare il comando identico. Il manifest protegge codice, piattaforma, core, dati e dimensione del batch. Le fasi salvano un NPZ per scenario e batch. Per ricostruire le attivazioni di riferimento dopo un'interruzione può essere necessario ripetere il forward BF del batch parziale. Una modifica del protocollo richiede un nuovo `--out`.

- `inventory.json` e `status.json` riportano disponibilità CUDA, risorse, stato e copertura. In preflight viene usato `preflight.json`.
- Dentro ogni taglia, `cpu/REPORT.md` e, quando presente, `cuda/REPORT.md` riportano i risultati. `summary.json` include tempi, byte H2D e D2H, picco RSS del processo e massimo dei buffer espliciti GPU per CUDA. `local.csv` e `layers.csv` sono prodotti se A/B sono eseguibili.
- `COMPARE.md`, `comparison.json`, `cpu_cuda.csv` e `cuda_vs_v70_cpu.csv` sono prodotti se entrambi i backend terminano. Ulteriori CSV confrontano proiezioni e strati.
- Uscita 0 indica completamento secondo la modalità scelta. In modalità auto una GPU assente è segnalata come UNAVAILABLE. Uscita 2 indica copertura parziale, dati incoerenti, confronto da rivedere o errore di esecuzione. Consultare lo stato per taglia e conservare anche i risultati parziali.
