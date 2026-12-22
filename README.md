# Origami

- [LLM · Stato della ricerca e prossimi esperimenti](llm/Origami_LLM_Chat.md) e [test della formula sui bit](llm/test_direct_bits.py).
- [Universal v1.2 · Compressione lossless](universal/v1.2/README.md), [risultati aggregati](universal/v1.2/summary12.csv) e [report HTML da scaricare](universal/v1.2/Origami_v12.html).

## Origami LLM v6

Quantizzazione sperimentale di **Qwen2.5-7B base** per CPU. Ogni blocco di 64 pesi può avere una precisione diversa. Il decoder calcola il prodotto matrice-vettore direttamente dai codici durante la generazione. Per elaborare un prefisso usa invece una matrice FP32 temporanea alla volta.

L'esperimento verifica se conviene dedicare più memoria ai blocchi che pesano maggiormente sulla perdita logaritmica del modello. I tre obiettivi sono un archivio sotto 4.000.000.000 byte, un aumento di perplessità entro l'1% rispetto a BF16 e una velocità di generazione almeno pari a Origami v5 D.

## Risultati del 21 dicembre 2026

**Entrambe le varianti rientrano nei 4 GB e migliorano la perplessità di v5 D. Nessuna raggiunge il limite dell'1% o mantiene la velocità di generazione di D.** Le misure riguardano il checkpoint base, su CPU AMD EPYC 9V74 virtualizzata, con 3.712 predizioni su 58 articoli di WikiText-2 raw.

| Variante | Byte | PPL ↓ | Δ PPL su BF16 | Top 1 | Recupero NLL su D |
|---|---:|---:|---:|---:|---:|
| BF16 | 15.231.233.024¹ | 7,8325 | — | 57,00% | 100% |
| v5 D | 3.999.758.337 | 8,5823 | +9,57% | 55,28% | 0% |
| v6 A | 3.996.552.227 | 8,3585 | +6,72% | 56,03% | 28,90% |
| v6 B | 3.996.551.229 | 8,4155 | +7,44% | 55,39% | 21,47% |

¹ Per BF16 si conta il solo contenuto dei parametri. Per gli archivi Origami si contano tutti i byte del file, compresi indice e tokenizer. La dimensione effettiva di entrambe le versioni v6 è circa 4,198 bit per parametro.

Rispetto a v5 D, la PPL scende del 2,61% con A (IC 95% da −4,73% a −0,47%) e dell'1,94% con B (da −3,29% a −0,59%). A ha la PPL più bassa tra le due, ma la differenza di B rispetto ad A è +0,68% con intervallo da −0,91% a +2,25%. Il campione non stabilisce un vincitore tra le due politiche. La soglia dell'1% rispetto a BF16 richiederebbe una PPL massima di 7,9109.

| Sessione CPU | v5 D, token/s | v6, token/s | Variazione fra mediane | Coppie vinte da v6 |
|---|---:|---:|---:|---:|
| A contro D | 4,913 | 4,317 | −12,13% | 0 su 8 |
| B contro D | 5,900 | 5,248 | −11,05% | 0 su 8 |

La velocità del riferimento è variata fra sessioni. Per questo il confronto usa la misura di D ottenuta accanto a ciascuna candidata. Entrambi i lettori incrementali hanno riprodotto il token più probabile del percorso denso in 8 posizioni su 8. La verifica della cache KV ha confrontato tutti i 152.064 logit per posizione. Nessuna delle 16 coppie finali ha registrato page fault maggiori durante il decode.

![Distribuzione dei blocchi per famiglia di matrici nelle varianti A e B](results/allocation.svg)

Le tabelle per articolo e matrice, le impronte dei file, i tempi grezzi, i tentativi esclusi e il protocollo sono nella [cartella dei risultati](results/README.md). Per rigenerare il confronto statistico e il grafico bastano Python e NumPy, senza pesi e senza rete.

```bash
python v6/verify.py --results results --out work/check
```

## Metodo

Il riferimento è la variante D di v5, con gruppi a 4 o 5 bit e correzione di rango quattro. Per ogni blocco si somma il punteggio dei singoli coefficienti

```math
S_B = \sum_{(i,j)\in B} (W_{ij} - \widehat W^{D}_{ij})^2
       \;\mathbb E[x_j^2]\;\mathbb E[g_i^2].
```

Qui `x` è l'ingresso del canale e `g` la derivata della perdita rispetto all'uscita della proiezione. Per la tabella di ingresso si usa la frequenza degli ID. Il punteggio approssima la sensibilità locale con un prodotto di medie e trascura correlazioni e interazioni fra strati. Vedi [formato e algoritmo](FORMAT.md).

| Priorità | Quota di blocchi | Precisione |
|---|---:|---:|
| Massima | 5% | 8 bit |
| Alta | 15% | 6 bit |
| Intermedia | 30% | 4 bit |
| Bassa | 50% | 3 bit |

Queste quote definiscono la variante **v6 A**. La variante **v6 B** mantiene le due matrici del vocabolario a 4 bit e ridistribuisce i bit delle proiezioni secondo il beneficio stimato per bit aggiuntivo. Abbiamo fissato le due regole prima di misurare la qualità di v6.

Per entrambe le versioni la media dei codici è di quattro bit per coefficiente. L'archivio include anche scale, etichette, offset, tabelle, fattori, permutazioni, guadagni, tokenizer e indice.

## Esecuzione

Servono Linux x86-64 o WSL2, Python 3.12, g++ con C++17 e OpenMP, Bash e curl. Per ripetere l'intera prova sono consigliati 35 GB di spazio libero e almeno 16 GB di RAM. La compilazione abilita le istruzioni disponibili sulla CPU locale. Ricompilare quando si cambia macchina.

Da un checkout pulito, nella radice del progetto, preparare l'ambiente e lanciare i test senza scaricare il modello.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r base/v5/requirements.txt
source env.sh
bash build.sh
python -m unittest discover -s v6 -v
```

Per eseguire il benchmark completo, con il download iniziale di circa 15,23 GB, usare il comando seguente. Il tempo dipende da rete, CPU e memoria. Lo script evita di sostituire un archivio v6 esistente.

```bash
bash run.sh
```

I risultati locali finiscono in `work/results/primary` per A e `work/results/marginal` per B. Gli archivi sono `work/origami.oq6` e `work/marginal.oq6`. Il percorso di generazione legge soltanto l'archivio locale e usa il tokenizer incorporato. Usare archivi di provenienza verificata e al massimo 1.024 token complessivi.

```bash
source env.sh
OPENBLAS_NUM_THREADS=1 python v6/generate.py work/origami.oq6 "The capital of France is" --tokens 12
```

## Dati e limiti

- [Qwen2.5-7B base](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796). Lo script verifica tutti i file del checkpoint prima dell'uso.
- [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) da Wikipedia, raccolta di Merity, Xiong, Bradbury e Socher, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Gli estratti vengono rigenerati in locale. Il repository non distribuisce i pesi o i testi.
- Calibrazione su sei estratti di validation da 128 posizioni. Due ulteriori estratti della stessa partizione forniscono i prefissi per la misura della velocità.
- Test su 58 articoli in inglese. Ogni articolo riparte dal primo token e fornisce 64 predizioni con prefisso vero. I primi 32 e i restanti 26 sono gli stessi della profilazione precedente. I 26 sono separati dal vecchio test v5, ma erano già stati esaminati nella profilazione. Nessuna risposta di test entra nella classifica dei pesi.
- La perplessità su questi estratti brevi non misura direttamente qualità conversazionale, ragionamento o capacità multilingue. La velocità misura il decode greedy a batch 1, con cache KV calda e prefisso fuori dal cronometro. Il limite di 4 GB riguarda il file, non la RAM massima.

## Prove su modelli più grandi

Il runtime v6 supporta per ora solo il 7B. Per pianificare le prove su Qwen2.5 Base 14B, 32B e 72B, lo script seguente usa la libreria standard di Python e funziona offline.

```bash
python tools/scale_plan.py
python tools/scale_plan.py --size 32 --json
python -m unittest discover -s tools -v
```

Per verificare la configurazione e l'elenco dei tensori di un checkpoint locale, usare `python tools/scale_plan.py --size 32 --metadata /percorso/checkpoint`. Bastano `config.json` e `model.safetensors.index.json`. Le revisioni dei checkpoint sono nell'output JSON. Il controllo non verifica l'integrità dei pesi.

La stima somma i byte delle matrici a 4 bit medi, dei vettori BF16 e dei dati accessori del formato v6, compreso il tokenizer. Per indice e allineamento usa il costo medio per matrice del 7B A. La cache KV è calcolata in FP32 a batch 1 e 1.024 posizioni. Le stime escludono memoria di lavoro, prestazioni e qualità.

Prima del benchmark serviranno una configurazione per taglia, otto teste KV, RMSNorm a `1e-5` anche nel gradiente, un piano D ricalibrato e limiti di byte proporzionali ai parametri. Per il 72B ogni riga di `down_proj` contiene 462 blocchi da 64 pesi e richiede 116 byte di etichette. Le quote cumulative della politica A produrrebbero 16 byte in eccesso. Il piano segnala entrambi i casi. Il comando `bash run.sh` resta dedicato al 7B.
