# Misure su Qwen2.5-7B base

I dati di [v6 A](primary) corrispondono alla graduatoria con quote prefissate e quelli di [v6 B](marginal) alla stima del beneficio per bit con il vocabolario a 4 bit. La chiave della variante è `v6` per A e `v6m` per B nei CSV di qualità. Nei file di velocità la chiave della candidata è sempre `v6` e la directory identifica l'esperimento. `D` indica Origami v5 D.

## Provenienza

Il checkpoint originale contiene 7.615.616.512 parametri BF16. Il file D rigenerato in questa esecuzione coincide con quello della precedente profilazione su tutti i 3.999.758.337 byte, verificati tramite SHA-256. Ho riutilizzato i secondi momenti di calibrazione e le perdite per token dell'originale e di D salvate in quella profilazione. Ho verificato la sequenza dei bersagli e gli indicatori di correttezza, codificato da zero le due varianti v6, misurato entrambe e ripetuto i tempi di D su questa macchina. Lo script completo ricrea anche calibrazione e riferimenti. Differenze di processore, BLAS e compilatore possono influire sugli arrotondamenti e sui tempi.

Le quote con 6 e 8 bit in v6 A corrispondono al 20% di blocchi scelto nella precedente prova di ripristino BF16. I conteggi per matrice coincidono su 198 matrici. La prova diagnostica precedente ripristinava il quinto selezionato con valori originali e lasciava gli altri pesi in D. Queste varianti devono anche finanziare i bit aggiuntivi riducendo la precisione di altri blocchi. Il recupero di qualità del ripristino non è quindi una previsione diretta per v6.

## Qualità

Ogni articolo è un'unità statistica. `all` contiene le prime 64 predizioni di ciascuno dei 58 articoli idonei. `prev` contiene i 32 articoli già valutati in v5, divisi in `test` e `holdout` da 16. `extra` comprende i restanti 26. Tutti i 58 articoli erano stati utilizzati nella profilazione. Questi sottoinsiemi non sono campioni aggiuntivi da sommare al totale.

La PPL è l'esponenziale della perdita logaritmica media (NLL). La sua variazione è il rapporto fra perplessità meno uno, espresso in percentuale. Valori positivi indicano un peggioramento. Il recupero della penalità di compressione è espresso in percentuale come

```math
100\,\frac{L_D-L_{v6}}{L_D-L_{BF16}}.
```

Per gli intervalli al 95% ogni estrazione ricampiona gli stessi articoli per tutti i modelli, con reinserimento e numerosità costante per ciascuno dei tre gruppi. Le 50.000 repliche misurano la variabilità tra articoli del campione inglese, senza correzioni per confronti multipli. Le variazioni fra B e A in [comparison.csv](comparison.csv) usano A come denominatore. Le varianti cambiano più di una scelta di codifica, perciò il confronto non identifica l'effetto esclusivo del vocabolario.

## Velocità

Generazione greedy su CPU, sei thread OpenMP, un thread BLAS, batch 1. I due modelli usano gli stessi due prefissi da 24 token. Ogni misurazione comprende 24 passi successivi alla prima scelta greedy. Otto coppie per variante con ordine invertito e bilanciato per ciascun prefisso. Si riportano la mediana dei token/s e la variazione fra le due mediane della stessa sessione. I file JSON includono anche il rapporto per ciascuna coppia. La velocità di D può cambiare fra sessioni.

Le [prove preliminari escluse](primary/excluded_pilots.csv) hanno mostrato page fault maggiori durante il decode. Nel primo tentativo erano attive due mappe di file, nel secondo si sono rilasciate solo le pagine mappate del lettore inattivo. Per le misure pubblicate si chiede inoltre al kernel di rilasciare la cache del file inattivo, si toccano le pagine dell'archivio attivo e si eseguono due passi di riscaldamento. Queste operazioni, la costruzione della cache KV e il caricamento restano fuori dal cronometro. Basta un page fault maggiore per scartare e ripetere l'intera coppia. La prova si arresta se cambia la sequenza greedy di una ripetizione. I tempi sulla CPU virtuale non stimano le prestazioni di una GPU.

## Verifica senza modello

Dalla radice del progetto basta Python con NumPy.

```bash
python v6/verify.py --results results --out work/check
```

Lo script ricalcola qualità e intervalli dagli aggregati per articolo, verifica la contabilità delle dimensioni, ricompone le mediane di velocità e rigenera grafico e confronto fra le due varianti. Le impronte degli archivi in `size.json` identificano gli artefatti della campagna. La verifica offline non richiede né rilegge gli archivi dei pesi.
