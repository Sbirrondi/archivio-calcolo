"""What Excel and CSV share: the catalog table and the text of the readme (design §10.2-§10.3)."""
from __future__ import annotations

import pandas as pd

from mda.pit import pit_true_from

TYPE_LEGEND = [
    ("E", "esatta: è la serie richiesta"),
    ("P", "proxy: serie diversa ma vicina, dichiarata come tale"),
    ("R", "ricostruita: calcolata da dati ufficiali con un metodo descritto"),
    ("Z", "parziale: esatta solo da quando la raccogliamo noi; prima c'è un proxy dichiarato, in una serie separata"),
    ("N", "non disponibile: nessuna fonte gratuita; il catalogo lo dice e propone un proxy"),
]
PIT_LEGEND = [
    ("vintage", "data dai dati in tempo reale della fonte (ALFRED, Philadelphia Fed) o dal giorno del "
                "comunicato (PMI di S&P Global)"),
    ("osservato", "giorno in cui la nostra run notturna ha visto il valore per la prima volta (prudente: mai prima della "
                  "pubblicazione vera)"),
    ("mercato", "il giorno stesso dell'osservazione: il valore è noto alla chiusura di quel giorno"),
    ("stimato", "fine del periodo più un ritardo di pubblicazione stimato e dichiarato nel catalogo (storico precedente "
                "ai vintage della fonte o all'inizio dell'archivio)"),
]
CATALOG_COLUMNS = ["N.", "Voce / nome", "id", "Tipo", "Ruolo", "Di", "Gruppo", "Fonte", "Codice", "Frequenza",
                   "Unità", "Valuta", "Rendimento", "Prima data", "Ultima data", "Point-in-time vero dal",
                   "Metodo point-in-time", "Note"]
RELEASE_PIT_MODES = ("alfred", "derivata", "vintage_fonte", "osservato")


def _iso(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


REVIEW_NOTE = ("da rivedere: la validazione contro l'ETF di controllo è sotto soglia (i numeri sono in "
               "coverage.json, voce validazione)")


def catalog_table(specs, logs: dict[str, pd.DataFrame], currents: dict[str, pd.Series],
                  review: frozenset[str] | set[str] = frozenset()) -> pd.DataFrame:
    """One row per series; the Note of a reconstruction below its validation thresholds says «da rivedere» (§9.4)."""
    rows = []
    for s in specs:
        cur = currents.get(s.id)
        log = logs.get(s.id)
        cand = s.candidates[0]
        has = cur is not None and not cur.empty
        rows.append([", ".join(s.items), s.name, s.id, s.expected_type, s.role, s.of or "", s.group, cand.source,
                     cand.code, s.frequency, s.unit, s.currency, s.return_variant,
                     _iso(cur.index.min()) if has else None, _iso(cur.index.max()) if has else None,
                     _iso(pit_true_from(log)) if log is not None and not log.empty else None, s.pit_mode,
                     " — ".join(x for x in (s.note, REVIEW_NOTE if s.id in review else None) if x) or None])
    return pd.DataFrame(rows, columns=CATALOG_COLUMNS)


def readme_lines(generated_at: str, data_asof: str) -> list[str]:
    lines = ["Archivio dati storici", "",
             f"Dati al: {data_asof}", f"Generato il: {generated_at}", "",
             "Ogni numero viene dal codice, con la sua fonte (foglio Catalogo, colonne Fonte e Codice).", "",
             "Tipo della serie:"]
    lines += [f"  {k} — {v}" for k, v in TYPE_LEGEND]
    lines += ["", "Qualità della data di pubblicazione (point-in-time):"]
    lines += [f"  {k} — {v}" for k, v in PIT_LEGEND]
    lines += ["", "Una riga dei vintage senza valore: la fonte ha ritirato il valore dal giorno in noto_dal."]
    lines += ["", "Fogli: Catalogo (tutte le serie); Finanziarie_G (le voci finanziarie, giornaliere); Macro_G, "
                  "Macro_S, Macro_M (indicatori per frequenza); Controlli_* (ETF di controllo, varianti, basi); "
                  "Date_pubblicazione (prima pubblicazione di ogni periodo); Vintage (tutte le revisioni).",
              "Le celle vuote vogliono dire che la serie non ha un dato in quella data: non sono mai riempite in avanti."]
    return lines
