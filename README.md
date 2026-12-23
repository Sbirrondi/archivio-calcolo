# Archivio dati storici: la run notturna

Il codice che ogni notte aggiorna un archivio di serie storiche economiche e finanziarie, da fonti gratuite (FRED,
BCE, Eurostat, Yahoo Finance, MSCI e altre).

**Qui c'è solo il codice.** I dati stanno in un progetto privato: in questo non se ne trovano, né nei file, né nei log,
né negli artifact.

## Come funziona

1. Scarica l'archivio della notte prima e ne controlla l'integrità.
2. Legge le fonti e aggiunge le righe nuove e le revisioni a un registro solo in aggiunta: ogni valore ha il giorno in
   cui è stato conosciuto, nessuna riga si modifica o si cancella.
3. Rifà tabelle, controlli di qualità, Excel e CSV.
4. Ricarica tutto nel progetto privato e confronta alcune serie con la fonte per una strada indipendente.

## Che cosa c'è

| Percorso | Contenuto |
|---|---|
| `src/mda/` | Il pacchetto Python: fonti, registro, point-in-time, ricostruzioni, controlli, esportazioni |
| `config/catalog.toml` | L'elenco delle serie, con la fonte di ognuna |
| `config/etf.toml` | L'elenco degli strumenti che seguono gli indici |
| `config/settings.toml` | I parametri |
| `requirements.txt` | Le versioni esatte dei pacchetti |

## I workflow

| File | Che cosa fa | Quando |
|---|---|---|
| `notte.yml` | Aggiorna l'archivio | Ogni notte alle 05:20 UTC, con orari di riserva; anche a mano |
| `sonda.yml` | Prova le fonti senza toccare l'archivio | A mano |
| `attivita.yml` | Scrive la data in `attivita.txt`, perché GitHub non spenga gli orari | Due volte al mese |

Le chiavi sono nei segreti del progetto, mai nel codice: `ARCHIVIO_TOKEN` scrive nel progetto privato, `FRED_API_KEY`
legge la FRED.

I file di questo progetto si generano dal progetto privato: una modifica fatta qui si perde alla copia successiva.
