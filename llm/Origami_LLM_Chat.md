# Origami LLM · Continuità tra chat del progetto Origami

## Messaggio di apertura per la nuova chat

Continuiamo in italiano il ramo di ricerca Origami LLM. Questa chat è dedicata alla compressione dei modelli linguistici e alla loro esecuzione direttamente sui pesi compressi, sia quando si legge il prompt sia quando si genera un token. Vorrei ragionare insieme sulle idee, verificarle matematicamente e fare esperimenti riproducibili. Distingui sempre le misure dalle previsioni. Non dare per scontato che una buona compressione su disco renda il modello eseguibile o più veloce.

La mia priorità è ridurre lo spazio effettivo mantenendo la qualità. Mi interessa soprattutto capire se il metodo regge su modelli grandi. Usiamo Qwen2.5 Base 7B per verificare la correttezza, poi 32B e 72B prima di spendere altro tempo a ottimizzare il piccolo. Il 14B serve eventualmente per diagnosi. Non occorre ripartire dalla storia di Origami Universal.

**Partiamo da questa domanda.** Riusciamo a riutilizzare le somme parziali delle attivazioni fra molte righe della stessa matrice, così da calcolare il prodotto direttamente sui bit con meno lavoro? Confrontiamo la riduzione per piani di bit con una tabella di somme di sottoinsiemi per gruppi di 4 e 8 attivazioni. Calcoliamo prima costo di costruzione, letture, memoria e punto di pareggio per un token e per un prompt. Poi proviamo un microbenchmark con lo stesso input e gli stessi pesi. Mostrami anche quando e perché il metodo perde.

## Cosa esiste già

Il repository è [siegmound/Origami](https://github.com/siegmound/Origami). Il lavoro LLM originale è v6. Universal v1.2 è un esperimento distinto sui file. Le sigle A e B usate sotto appartengono alla quantizzazione LLM.

- [README e risultati storici](https://github.com/siegmound/Origami/blob/main/README.md) e [piano delle taglie](https://github.com/siegmound/Origami/blob/main/tools/scale_plan.py).
- [Runtime v6](https://github.com/siegmound/Origami/blob/main/v6/runtime6.py), [kernel CPU](https://github.com/siegmound/Origami/blob/main/v6/decode.cpp) e [permutazioni](https://github.com/siegmound/Origami/blob/main/base/v5/src/archive4.py).
- [Verifica matematica a piani di bit](https://github.com/siegmound/Origami/blob/main/llm/test_direct_bits.py). È un test Python con interi e un riferimento scalare. Non è un motore di inferenza.
- [Universal v1.2](https://github.com/siegmound/Origami/tree/main/universal/v1.2) raccoglie il confronto lossless fra otto profili. I suoi guadagni non sono risultati sui pesi di un LLM.

Lo stato qui descritto è del 22 dicembre 2026. Prima di attribuire risultati nuovi al progetto, controlla il commit e i file pertinenti. Nella chat precedente il punto di partenza LLM era b99f757. Non è stata eseguita una prova completa direct né un benchmark dei modelli grandi.

## Risultati da cui ripartire

| Qwen2.5-7B Base | Byte | PPL | Aumento su BF16 |
|---|---:|---:|---:|
| BF16, soli parametri | 15.231.233.024 | 7,8325 | — |
| v5 D | 3.999.758.337 | 8,5823 | 9,57% |
| v6 A | 3.996.552.227 | 8,3585 | 6,72% |
| v6 B | 3.996.551.229 | 8,4155 | 7,44% |

I file Origami includono indice e tokenizer. I test su 58 articoli e 3.712 predizioni WikiText-2 raw non dimostrano la superiorità statistica di A su B. Entrambe sono più lente di D di circa il 12% e l'11% nelle rispettive sessioni CPU. L'obiettivo di qualità è ancora aperto. Cambiare soltanto il prodotto matrice-vettore, mantenendo gli stessi pesi quantizzati, non può recuperare da solo la qualità persa con la quantizzazione.

Le stime v6 sono 17,13 GB per il 32B e 37,95 GB per il 72B. Sono stime dell'archivio, non misure di memoria durante l'esecuzione. Prima di discutere la fattibilità su una macchina, conta anche cache KV, attivazioni, temporanei e trasferimenti tra dispositivi.

## Cosa intendiamo per «senza decompressione»

1. **Direct** legge bit e metadati, seleziona o somma le attivazioni e applica le scale ai risultati parziali. Nessun vettore di coefficienti dequantizzati, neppure per tile. È il traguardo della ricerca.
2. **Fused** estrae piccoli gruppi di codici in registri e li moltiplica subito. Il decode incrementale di v6 fa già qualcosa di simile. È il confronto pratico.
3. **Dense** ricostruisce esplicitamente i pesi. Il prefill storico di v6 usa una matrice FP32 temporanea alla volta. Questo percorso resta utile come riferimento di verifica.

L'estrazione di indici o maschere ha un costo. Uscite, attivazioni e accumulatori sono ammessi. L'embedding produce direttamente le attivazioni richieste. Non si può nascondere una copia densa in una cache, nel caricamento o in un altro backend. Quantizzare è un'operazione con perdita rispetto a BF16. Riprodurre il modello quantizzato è una verifica distinta.

## Identità matematica già controllata

Blocchi da 64 pesi, larghezze b di 3, 4, 6 o 8 bit. Ogni codice unsigned c rappresenta q = c − 2^(b−1). Il codice usa un offset, non il complemento a due. Una scala per blocco è letta da una LUT. Con z = x[perm] e u = gain ⊙ z, per ciascun blocco vale

    dot(q,u) = −2^(b−1) · sum(u)
               + Σ_p 2^p · sum(u[k] per cui il bit p di c[k] vale 1)

La somma di u è riutilizzabile per tutte le righe. Alla somma dei prodotti di blocco scalati si aggiungono left @ (right @ z) e il bias se previsto. La correzione di rango 4 agisce su z prima del gain. Non espandere left @ right.

Il test sui 4.000 blocchi casuali ha dato uguaglianza esatta prima delle scale, con attivazioni intere. Restano da verificare errori FP32, layout, costo delle maschere, prefill, testa, embedding, cache KV e modello completo.

## Ipotesi per il primo confronto

Per un gruppo di g attivazioni, una tabella contiene le somme dei 2^g sottoinsiemi. Ogni piano di bit seleziona una voce per gruppo. Una tabella con somme di attivazioni è diversa da una tabella di pesi espansi. Per 64 attivazioni e un token, in FP32, g=4 richiede 16 × 16 × 4 = 1.024 byte e g=8 richiede 8 × 256 × 4 = 8.192 byte se tutte le tabelle sono residenti. Il costo cresce con i token contemporanei. Si può elaborare un gruppo alla volta, ma va misurato l'effetto sul riuso.

Confronta anche il costo di estrarre le maschere dal layout v6. Se un formato trasposto per piani di bit è utile, generarlo offline, contare padding e indici e verificare che serva una sola copia. Le soglie 4 e 8 sono ipotesi da provare. Non c'è ancora evidenza di un'accelerazione.

Da Universal possiamo esplorare permutazioni, Fold, dizionari, simboli ripetuti e simmetrie solo quando il prodotto si calcola sulla rappresentazione stessa. Per ogni idea chiediamo l'identità matematica, il costo degli indici, il riuso reale e un controesempio. LZMA2, Zstd, BWT e rANS restano riferimenti di archiviazione quando è necessario ripristinare il flusso per usarlo.

## Come decidere se proseguire

- Stessa variante entro 4,20 bit effettivi per parametro, aumento relativo della PPL entro l'1% rispetto al BF16 della stessa taglia e velocità di generazione almeno pari a v5 D. Per il 7B resta anche il tetto storico di 4 miliardi di byte. L'1% riguarda la perplessità, non l'accuratezza generale.
- Misurare separatamente byte effettivi, tempo di compressione, caricamento, prefill, primo token, token/s, picco RAM e VRAM, cache KV e memoria di lavoro. Confrontare direct e fused sullo stesso archivio.
- Verificare contro il riferimento tutti i logit su almeno otto posizioni, prefill segmentato e intero, generazione con prefisso identico e cache KV. Controllare chiamate dense e allocazioni. Un test di matematica o un picco RSS basso non bastano.
- Mantenere separati calibrazione, pannello storico e test indipendente. Riportare l'incertezza e distinguere un insuccesso del metodo da una prova bloccata dalla disponibilità dell'hardware.

Questa chat può proseguire con ragionamento, esperimenti locali e analisi dei risultati. Nessuna esecuzione remota, modifica al repository o acquisizione di pesi è implicita nel semplice passaggio di contesto.
