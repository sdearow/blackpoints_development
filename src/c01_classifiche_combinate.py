"""Step c01 - Classifiche combinate intersezioni + tratti di strada.

Mette insieme i siti delle intersezioni (i05, ``classifiche_intersezioni``)
e gli ambiti lungo la via (t01, ``classifiche_segmenti``). Gli incidenti non
si contano due volte: gli ambiti usano solo incidenti non assegnati alle
intersezioni.

Classifiche per eccesso (atteso: SPF delle intersezioni i03 e SPF dei
segmenti t02):

- ``eccesso_vulnerabile``: eccesso EPDO con i pedoni pesati
  ``vulnerabili.fattore_pedoni`` volte;
- ``eccesso_EPDO``: eccesso EPDO.

Classifiche su grandezze osservate:

- ``vulnerabile``: EPDO con gli incidenti con pedoni pesati
  ``vulnerabili.fattore_pedoni`` volte;
- ``pedoni_EPDO``: incidenti con pedoni pesati per gravita';
- ``EPDO``: incidenti pesati per gravita'.

Le classifiche delle sole intersezioni restano quelle di i05.

Output: ``data/processed/classifiche_combinate.parquet`` e
``reports/classifiche_combinate.xlsx`` (con il nome del periodo in coda per
periodi diversi da "completo").
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, nome_periodo

log = logging.getLogger("c01_classifiche_combinate")

CATEGORIE = {"semaforizzata": "Intersezione semaforizzata", "non_sem_principale": "Intersezione non sem., rete principale",
             "non_sem_locale": "Intersezione non sem., locale"}
N_LISTA = 500


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    periodo = nome_periodo(config)
    proc = RADICE_PROGETTO / "data" / "processed"
    p_int = con_periodo(proc / "classifiche_intersezioni.parquet", periodo)
    p_seg = con_periodo(proc / "classifiche_segmenti.parquet", periodo)
    fattore = float(config.get("vulnerabili", {}).get("fattore_pedoni", 5))
    parti = []
    if p_int.exists():
        i = pd.read_parquet(p_int)
        parti.append(pd.DataFrame({
            "tipo": "intersezione", "id": "I" + i["id_int"].astype(str), "sito": i["toponimo"],
            "categoria": i["spf_categoria"].map(CATEGORIE), "n_incidenti": i["n_incidenti"],
            "n_mortali": i["n_mortali"], "n_pedoni": i["n_pedoni"], "EPDO": i["EPDO_i"],
            "EPDO_pedoni": i["EPDO_pedoni"], "EPDO_vulnerabile": i["EPDO_vulnerabile"],
            "eccesso_EPDO": i["excess_EPDO_i"], "atteso": i["E_i"],
            "eccesso_EPDO_vulnerabile": i["excess_EPDO_vulnerabile"], "lunghezza_m": np.nan,
            "verifica": i["verifica"], "lat": i["lat"], "lon": i["lon"], "coords": None,
            "periodo": i["periodo"]}))
    if p_seg.exists():
        s = pd.read_parquet(p_seg)
        if "EPDO_vulnerabile" not in s:
            s["EPDO_vulnerabile"] = s["EPDO"] + (fattore - 1) * s["EPDO_pedoni"]
        parti.append(pd.DataFrame({
            "tipo": "tratto di strada", "id": "S" + s["id_ambito"].astype(str),
            "sito": s["via"] + " (civici " + s["civici"] + ")", "categoria": "Tratto di strada",
            "n_incidenti": s["n_incidenti"], "n_mortali": s["n_mortali"], "n_pedoni": s["n_pedoni"],
            "EPDO": s["EPDO"], "EPDO_pedoni": s["EPDO_pedoni"], "EPDO_vulnerabile": s["EPDO_vulnerabile"],
            "eccesso_EPDO": s.get("excess_EPDO_i", np.nan), "atteso": s.get("E_i", np.nan),
            "eccesso_EPDO_vulnerabile": s.get("excess_EPDO_vulnerabile", np.nan), "lunghezza_m": s["lunghezza_m"],
            "verifica": s.get("verifica", "ok"), "lat": s["lat"], "lon": s["lon"], "coords": s["coords"],
            "periodo": s["periodo"]}))
    if not parti:
        log.warning("Nessuna classifica trovata per il periodo %s", periodo)
        return
    d = pd.concat(parti, ignore_index=True)
    for nome, ordine in [("eccesso_vulnerabile", ["eccesso_EPDO_vulnerabile", "EPDO_vulnerabile"]),
                         ("eccesso_EPDO", ["eccesso_EPDO", "EPDO"]),
                         ("vulnerabile", ["EPDO_vulnerabile", "EPDO"]),
                         ("pedoni_EPDO", ["EPDO_pedoni", "n_pedoni", "EPDO"]),
                         ("EPDO", ["EPDO", "n_incidenti"])]:
        o = d.sort_values(ordine, ascending=False, kind="stable")
        if nome == "pedoni_EPDO":
            o = o[o["EPDO_pedoni"] > 0]
        if nome.startswith("eccesso"):
            o = o[o[ordine[0]].notna()]
        o = o.head(N_LISTA)
        d[f"rango_{nome}"] = d["id"].map(dict(zip(o["id"], range(1, len(o) + 1))))
    d = d[d[[c for c in d if c.startswith("rango_")]].notna().any(axis=1)]
    d.to_parquet(con_periodo(proc / "classifiche_combinate.parquet", periodo), index=False)
    rep = con_periodo(RADICE_PROGETTO / "reports" / "classifiche_combinate.xlsx", periodo)
    with pd.ExcelWriter(rep) as xw:
        for nome in ["eccesso_vulnerabile", "eccesso_EPDO", "vulnerabile", "pedoni_EPDO", "EPDO"]:
            col = f"rango_{nome}"
            o = d[d[col].notna()].sort_values(col).drop(columns=["coords"])
            o[[col] + [c for c in o.columns if c != col and not c.startswith("rango_")]].to_excel(
                xw, sheet_name=nome, index=False)
    for nome in ["eccesso_vulnerabile", "eccesso_EPDO", "vulnerabile", "pedoni_EPDO"]:
        top = d[d[f"rango_{nome}"] <= 100]
        log.info("Primi 100 per %s: %s", nome, top["tipo"].value_counts().to_dict())
    log.info("Salvato %s", rep)


if __name__ == "__main__":
    main(carica_config())
