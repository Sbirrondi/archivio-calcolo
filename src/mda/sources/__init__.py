"""Source modules. Every module has the same fetch(spec, cand, log, ctx) -> FetchResult | FetchFailure (design §8)."""
from mda.sources import aqr, dbnomics, files, fred, lei, msci, oecd, philly, pmi, synth, yahoo

FETCHERS = {"fred": fred.fetch, "yahoo": yahoo.fetch, "msci": msci.fetch, "file": files.fetch, "philly_ads": philly.fetch,
            "synth": synth.fetch, "dbnomics": dbnomics.fetch, "oecd": oecd.fetch, "aqr": aqr.fetch,
            "pmi": pmi.fetch, "lei": lei.fetch}
