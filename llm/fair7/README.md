# Origami LLM v7.0 · correzione di rango 4

L'esperimento misura la variazione della perplessità quando si ricalcolano soltanto i fattori FP16 `left` e `right` di v6 A. Mantiene codici, budget di bit, scale, permutazioni, gain, bias, embedding, testa e layout OQ6. Confronta sullo stesso input BF16, v6 A, la candidata V70 e v5 D. Il prefill ricostruisce matrici dense temporanee. Il decode dei modelli compressi usa i kernel CPU fused. Il test non valuta un motore direct.

## Avvio

Usare un checkout separato su Linux x86-64 con AVX-512, g++ con OpenMP, Python 3.11 o successivo, NumPy e tokenizers. Per ricostruire i pannelli pubblici da Parquet occorre DuckDB. Il programma cerca Python in `$ROOT/src/.venv/bin/python`, poi nel PATH. Si può impostare `FAIR_PYTHON`. Si compilano temporaneamente i kernel presenti in questo checkout. Tutti gli input devono già essere locali. Il programma non scarica modelli o dati.

```bash
# Dalla radice del nuovo checkout. ROOT indica la vecchia campagna con src, models e private.
ROOT=/percorso/campagna
bash llm/fair7/run.sh "$ROOT" --require-confirmation
```

Il comando esegue test sintetici, controlli degli input, fit, verifica numerica, qualità e velocità. Le taglie vengono eseguite in sequenza. Il 7B è facoltativo quando assente. I risultati del 32B non decidono se provare il 72B. Si possono usare anche i seguenti comandi separatamente.

```bash
bash llm/fair7/run.sh --test
bash llm/fair7/run.sh "$ROOT" --preflight --require-confirmation
bash llm/fair7/run.sh "$ROOT" --sizes 32 72 --inputs /percorso/inputs.json --require-confirmation
bash llm/fair7/run.sh --help
```

Il preflight verifica la scoperta dei file, i metadati, i pannelli e il budget di disco. Le impronte dei pesi e la verifica numerica sono calcolate durante la campagna. Con `--require-confirmation` ogni taglia grande richiede sia lo storico sia la conferma e D. Una taglia bloccata non impedisce di provare le altre. Senza questa opzione sono ammessi confronti parziali.

## Input e provenienza

Usare Qwen2.5 Base con i metadati di `tools/scale_plan.py`, gli shard safetensors originali, A in OQ6 e D in OQ5. In caso di ambiguità si possono specificare percorsi assoluti con `--inputs`. Ogni voce è facoltativa e sostituisce la corrispondente ricerca. Esempio per una singola taglia.

```json
{
  "32": {
    "BF": "/dati/modello32",
    "A": "/dati/archivi32/A.oq6",
    "D": "/dati/archivi32/D.oq5",
    "panels": "/dati/pannelli32.npz"
  }
}
```

La chiave `data` limita la ricerca dei pannelli a una sottocartella. La chiave `panels` la sostituisce con un singolo NPZ di ID interi. Conservare solo i pannelli già congelati e verificarne la provenienza. Il programma non tenta di ricavare la conferma dai testi di riserva.

| Chiave NPZ | Forma | Uso |
|---|---|---|
| calibration | 6 × 128 | Solo attivazioni di calibrazione da validation |
| speed | 2 × 24 | Prefissi per il decode. In assenza sono usati i primi due prefissi di calibrazione e la sostituzione è segnalata |
| history | 58 × 65 | Storico con SHA-256 di v6/evaluate.py |
| confirmation | 128 × 65 | Replica sul pannello di conferma osservato in precedenza |

La suite accetta anche il blocco da 8 × 128 della calibrazione originale e lo separa in due prefissi e sei sequenze. Legge pannelli nominati in NPY, NPZ o JSON e riconosce i file Parquet locali pubblici di validation e test tramite SHA-256. Gli ID di conferma richiedono dati espliciti o una corrispondenza con un digest dichiarato. Evitare di mescolare revisioni o di usare nuovi campioni per colmare dati mancanti.

## Metodo e misure

Per ogni proiezione si raccolgono gli ingressi del modello BF16 e si arrotondano in BF16. Sia Z l'ingresso permutato prima del gain ed E la matrice dei residui fra il peso BF16 permutato e il nucleo quantizzato, comprensivo del gain. Dati Y = Z Eᵀ e le quattro direzioni singolari destre principali U di Y, la candidata imposta L = U e R = Uᵀ E. Prima dell'arrotondamento si ottiene Z Rᵀ Lᵀ = Y U Uᵀ, la migliore approssimazione di rango al massimo quattro di Y in norma di Frobenius. Questa proprietà riguarda le uscite locali di calibrazione. La PPL si misura sul modello completo.

La modalità predefinita è `svd`. In caso di problemi numerici si conservano i vecchi fattori della proiezione e si registra l'evento. Le opzioni `ridge` e `select` sono ablation separate. La seconda usa quattro sequenze per il fit e due per scegliere tra vecchi fattori, ridge e SVD. Non usa i pannelli di qualità per selezionare la variante.

- Controlli su otto posizioni con tutti i logit, cache KV, prefill intero, suddiviso e incrementale. Richiesti errore massimo assoluto inferiore a 0,05, identità top-1 e prosecuzione greedy uguale.
- PPL su 64 predizioni per articolo e intervalli percentile al 95% da 50.000 ricampionamenti appaiati per articolo. Le differenze di NLL vengono trasformate in variazioni relative di PPL.
- Per il decode sono previsti fino a 64 core fisici, batch 1, KV calda, otto coppie con ordine alternato e 24 passi. Rapporti V70/D appaiati, riscaldamento fuori dal timer e registrazione dei tentativi esclusi per major page fault. Il campo storico `v6` in `pairs.csv` identifica V70.
- Il giudizio favorevole sulla replica richiede un archivio materializzato entro 4,20 bit/parametro, un limite superiore dell'intervallo di ΔPPL su BF16 entro +1% e un limite inferiore del rapporto di velocità almeno pari a 1. Il 7B deve anche rimanere sotto quattro miliardi di byte. Un miglioramento rispetto ad A si valuta separatamente. La replica non è una validazione su nuovi testi.

## Risultati e ripresa

La cartella predefinita è `$ROOT/private/origami-v70/svd`. Contiene `preflight.json`, `status.json` e una cartella per taglia con `REPORT.md`, `summary.json`, `manifest.json`, `projections.csv`, `articles.csv`, misure grezze, fattori e checkpoint. Se trova il rapporto della campagna precedente, la suite confronta le righe riconosciute dei riferimenti con tolleranza 0,001 di PPL e verifica le lunghezze degli archivi.

Con `--archive auto` si crea un nuovo `V70.oq6` se lo spazio è sufficiente. Solo i segmenti dei fattori vengono sostituiti. Il trailer conserva la ricetta storica di A, perciò archiviare anche manifest e `fit.json` per identificare la variante. Se manca spazio si applicano i fattori in memoria e si dichiara soltanto il costo equivalente. `--archive overlay` forza questa modalità. `--archive always` richiede spazio per una copia. Il picco RSS include le pagine mappate residenti e non misura da solo la memoria di lavoro.

Per riprendere, rilanciare lo stesso comando. La suite confronta il manifest, conserva le fasi completate e riprende per proiezione e per batch. Per un esperimento differente scegliere un nuovo `--out`. L'uscita 0 indica esecuzione conclusa, anche se la candidata fallisce una soglia. L'uscita 2 segnala anche copertura parziale, riferimenti discordanti o input mancanti. Per altri errori consultare il log. Non modificare gli archivi di origine.
