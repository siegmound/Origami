# Origami v6

Quantizzazione sperimentale di **Qwen2.5-7B base** per CPU. Ogni blocco di 64 pesi può avere una precisione diversa. Il decoder calcola il prodotto matrice-vettore direttamente dai codici durante la generazione. Per elaborare un prefisso usa invece una matrice FP32 temporanea alla volta.

L'esperimento verifica se conviene dedicare più memoria ai blocchi che pesano maggiormente sulla perdita logaritmica del modello. I tre obiettivi sono un archivio sotto 4.000.000.000 byte, un aumento di perplessità entro l'1% rispetto a BF16 e una velocità di generazione almeno pari a Origami v5 D.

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

La media dei codici è di quattro bit per coefficiente. L'archivio include anche scale, etichette, offset, tabelle, fattori, permutazioni, guadagni, tokenizer e indice.

## Esecuzione

Servono Linux x86-64 o WSL2, Python 3.12, g++ con C++17 e OpenMP, Bash e curl. Per ripetere l'intera prova sono consigliati 30 GB di spazio libero e almeno 16 GB di RAM. La compilazione abilita le istruzioni disponibili sulla CPU locale. Ricompilare quando si cambia macchina.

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

I risultati locali finiscono in `work/results`. Il percorso di generazione legge soltanto l'archivio locale e usa il tokenizer incorporato. Usare archivi di provenienza verificata e al massimo 1.024 token complessivi.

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
