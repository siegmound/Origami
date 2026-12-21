# Formato OQ6

Il file è little-endian. Ogni array comincia su un confine di 64 byte. Dopo l'ultimo array ci sono un indice JSON UTF-8, la sua lunghezza in byte come intero senza segno a 64 bit e gli otto byte ASCII `ORIGAMI6`. La sezione `arrays` dell'indice elenca offset, dtype NumPy e dimensioni, in ordine di scrittura. Il lettore verifica indirizzi, tipi, larghezze e dimensioni prima di invocare le funzioni native. Un file può essere verificato anche confrontando la sua impronta SHA-256 con quella della singola esecuzione.

## Matrice fisica

Per una matrice di forma m × n si memorizzano m × (n / 64) blocchi in ordine di riga. I due bit di ogni etichetta identificano la precisione nell'ordine 3, 4, 6, 8. Quattro etichette occupano un byte dal bit meno significativo. Sono inclusi m + 1 offset di riga in byte, relativi all'inizio dei codici della matrice. L'ultimo è la lunghezza esatta dei codici. Ogni blocco ha un ulteriore byte per l'indice della scala.

Per il coefficiente i di un blocco, da 0 a 63, il codice senza segno rappresenta l'intero quantizzato più 2 elevato a (b − 1). I campi a due bit sono nel byte i modulo 16, alla posizione 2 × floor(i / 16). I campi a quattro bit sono nel byte i modulo 32, alla posizione 4 × floor(i / 32).

| Bit | Byte | Campi nella sequenza fisica |
|---:|---:|---|
| 3 | 24 | 16 byte di campi a due bit, poi 8 byte con i bit alti in ordine naturale dal meno significativo |
| 4 | 32 | 32 byte di campi a quattro bit |
| 6 | 48 | 32 byte dei quattro bit bassi, poi 16 byte dei due bit alti |
| 8 | 64 | 64 byte in ordine naturale |

Una tabella di 4 × 256 scale FP32 con segno è condivisa da tutti i blocchi della stessa matrice. Il valore è l'intero quantizzato per la scala selezionata e il guadagno FP16 della colonna. Per le 196 proiezioni gli ingressi sono permutati prima del prodotto. Si aggiunge separatamente il prodotto di due fattori di rango quattro applicato all'ingresso permutato senza guadagni. Le due matrici del vocabolario omettono la permutazione e i fattori. Bias e normalizzazioni sono conservati in BF16.

## Procedura

1. Ricreare il riferimento D e gli ingressi di calibrazione. La directory `base` contiene le parti delle versioni precedenti necessarie alla riproduzione.
2. Propagare i testi di calibrazione attraverso D e ricalcolare gli strati in ordine inverso per le derivate della somma delle perdite logaritmiche. Salvare i secondi momenti separatamente per gli ingressi e per le derivate.
3. Confrontare i pesi BF16 con il valore ricostruito da D, inclusa la correzione di rango quattro. Sommare la sensibilità nei gruppi fisici di 64 colonne. Per classificare 118.988.800 blocchi con memoria limitata si usano i 16 bit superiori del punteggio FP32 non negativo. I pareggi al confine sono distribuiti deterministicamente con quote esatte.
4. Quantizzare nuovamente dai pesi BF16. Per ogni precisione si scala la griglia di v5 in proporzione inversa al numero di livelli. Si sceglie una scala con segno fra quelle prossime al picco, minimizzando la distanza quadratica pesata per le energie dei canali. Nelle proiezioni l'errore di arrotondamento viene propagato alle colonne successive tramite la fattorizzazione della covarianza regolarizzata. Il fattore sinistro viene ricalcolato proiettando il nuovo residuo sulle quattro direzioni di v5.
5. Confrontare la valutazione in blocchi con il percorso incrementale a cache KV. Misurare separatamente qualità e velocità. Il generatore usa la decodifica fusa nel prodotto matrice-vettore con accumuli FP32. Il test di qualità espande una matrice per volta, con la testa di uscita divisa in sezioni.

## Variante B

La variante A mantiene le quote prefissate e assegna i bit secondo la graduatoria globale. Nella variante B le due matrici del vocabolario restano a 4 bit. La scelta limita l'effetto della bassa copertura degli ID nei sei testi di calibrazione. Per ripartire i bit fra le 196 proiezioni si usa la stessa sensibilità, riportando gli scarti dei gruppi a 5 bit di D a un livello stimato a 4 bit. Il modello di distorsione locale usato nella scelta è

```math
\widetilde D_B(b) = S_B\,4^{b_D-b}.
```

Per ogni passaggio da 3 a 4, da 4 a 6 e da 6 a 8 bit si stima la riduzione di distorsione per bit aggiuntivo. Le priorità sono rispettivamente 3, 15/32 e 15/512 volte il punteggio riportato a 4 bit. I passaggi hanno rendimenti decrescenti e si scelgono in ordine di priorità. Se il budget finisce con un solo bit per coefficiente di un blocco, si usa il miglior passaggio da 3 a 4 ancora disponibile.

La legge di distorsione e la scelta greedy sono euristiche. A e B modificano insieme il trattamento del vocabolario e la ripartizione delle precisioni. Il confronto non isola il contributo di ciascuna modifica.
