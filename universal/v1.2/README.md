# Origami 1.2 · esperimento lossless

Il report Origami_v12.html funziona offline. summary12.csv contiene i totali per gruppo e files12.csv una riga per prova. Le righe di Calgary, Silesia, Canterbury e Campioni sono sottoinsiemi di Storico. Non sommarle di nuovo. La riga Duplicato contiene ptt5, copia di pic. Le cartelle measurements e capacity conservano le misure grezze. results/files.csv e results/large.json sono riferimenti v1.1.

## Utilizzo

Python 3.12, GCC e dipendenze in requirements.txt. Per ripetere anche la generazione dei dati usare requirements-bench.txt più scipy==1.17.0 e pdfminer.six==20251230. I moduli C sono compilati alla prima importazione. Misure ottenute con backend nativi. Per riprodurre le misure usare Linux con fork e resource, senza python -O.

    python -m unittest discover -v
    python origami12.py pack input.bin prova.ogu --profile G
    python origami12.py unpack prova.ogu ripristino.bin

La destinazione deve essere nuova. Usare con dati fidati. Il formato sperimentale ORIGU012 richiede il nuovo decoder, che legge anche ORIGU011. A produce il formato 1.1. Il vecchio profilo Fast resta in origami11.py. La funzione pack_stream offre solo i candidati a blocchi. Usare pack o la CLI per la competizione su file intero.

## Profili congelati

Tutti provano copia letterale e riferimenti agli ultimi quattro blocchi, con blocchi di 8 MiB. A richiama il selettore Max della 1.1. B usa LZMA2 raw preset 6 con dizionario da 8 MiB e BWT/rank. C aggiunge Fold seguito da LZMA2. D aggiunge Zstd 19 diretto e dopo Fold. E prova anche un flusso LZMA2 continuo a parità di dizionario. F aggiunge a D il percorso BWT con MTF e codifica delle ripetizioni, otto contesti causali e minimo tra rANS e copia per flusso. G unisce E e F. Il contesto è provato a blocchi e su file intero. I candidati a file intero operano solo sopra un blocco e fino a 128 MiB inclusi, confrontando i byte completi. Oltre questa soglia E equivale a D e G a F. Nessun risultato su file piccoli dimostra efficacia del percorso continuo.

H parte da G. Zstd 1 sui primi 65.536 byte di ogni blocco o file misura il rapporto compresso/originale. Da 0,90 salta il candidato contestuale, da 0,98 salta anche rank e LZMA2 continuo. Si tratta di una prima euristica fissa, senza addestramento. L'ordine di valutazione risolve i pareggi. Le soglie e il limite di memoria sono scelte sperimentali. I filtri non garantiscono la stessa dimensione di G su altri dati.

## Riproduzione

Dalla radice estratta, usare cartelle nuove. Per i sei file ARCANA fornire una cartella arcana con i nomi e gli hash indicati in results/files.csv. Si possono omettere per un'esecuzione parziale. Nessun dato personale o corpus esterno è redistribuito.

    python corpora.py corpus
    python canterbury.py cant
    python sample11.py samples
    python -c "import pathlib,tiles11; pathlib.Path('demo').mkdir(); pathlib.Path('demo/rotations.bin').write_bytes(tiles11.demo())"
    curl -fL https://www.data-compression.info/files/corpora/largecanterburycorpus.zip -o large.zip
    python holdout.py nuovo large.zip
    python bench12.py replica 8 ABCDEFGH corpus cant samples demo arcana nuovo

SHA-256 di large.zip 6ef8509790a3602525ed842c9def4d9227a34921d45316f349daf2cc0262c917. holdout.py copia anche /usr/bin/bash e usa i pacchetti installati. Versioni o binari diversi possono cambiare gli hash. I file version.py e _codata.py compaiono anche in scipy_src.tar. Il confronto storico esatto richiede gli stessi byte. Il benchmark legge solamente nomi presenti nei manifest e segnala le differenze di hash. Usare una cartella di output vuota per ogni nuova campagna, poiché i risultati già presenti vengono saltati.

Per ricostruire report e CSV dai JSON inclusi, eseguire i due comandi seguenti. Per usare nuove misure, lavorare in una copia, spostare prima measurements e capacity fuori dalla copia, rinominare replica in measurements e lanciare python capacity12.py (richiede oltre 4 GiB liberi).

    python summarize12.py
    python report12.py

## Interpretazione

Ogni fase ha un processo figlio distinto. I tempi CPU sono secondi di processo, wall sono secondi trascorsi. RSS in KiB nei JSON e MiB nei CSV. Sono incluse le librerie, la memoria ereditata dal processo padre, le letture e scritture senza fsync, la verifica interna della codifica e i controlli del decoder. Il confronto byte per byte successivo è esterno alle due misure, salvo il controllo capacity12.py che confronta in streaming durante il ripristino.

Un'esecuzione per coppia. Primo lotto A–D sui 56 storici più ptt5, il checkpoint e i cubi. Secondo lotto per le coppie mancanti, inclusi i 12 nuovi file e i cinque NPY. Fino a otto lavori concorrenti per lotto con brevi sovrapposizioni e prova di capacità separata. File più grandi prima, ordine pseudocasuale a parità di dimensione. La CPU è più utile del tempo trascorso per confrontare i profili in queste condizioni. Piccole differenze e picchi RSS richiedono repliche sulla macchina target. Il test di capacità è altamente ripetitivo e non entra nei totali.

I punteggi non stimano lo spazio dell'intera campagna ARCANA. Per il confronto con un diverso compressore servono misure nelle stesse condizioni.
