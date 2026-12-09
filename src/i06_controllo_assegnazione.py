"""Step i06 - Controllo della geometria e dell'assegnazione degli incidenti.

Gli incidenti sono assegnati agli incroci per nome delle vie (i02), perche'
le coordinate 2014 - ottobre 2025 non sono affidabili. Da novembre 2025 le
coordinate sono affidabili (errore mediano ~5 m): per questi incidenti si
confronta il sito a cui sono stati assegnati per nome con il sito piu'
vicino alle loro coordinate. E' la misura dell'errore di assegnazione,
applicabile a tutti gli anni perche' il metodo per nome e' lo stesso.

Output ``reports/controllo_assegnazione.xlsx``:

- ``sintesi``: esiti sulla rete, per metodo di ricollocazione e per
  categoria;
- ``siti``: per ogni sito con almeno ``MIN_INCIDENTI_SITO`` incidenti,
  incidenti affidabili coerenti / assegnati qui ma vicini ad altro sito /
  vicini a questo sito ma assegnati altrove o non assegnati, posizioni di
  riferimento 2005-2013 della coppia di vie principale, anomalie di
  geometria (nodi, estensione, bracci, flusso, semaforo);
- ``scambi``: coppie di siti tra cui gli incidenti affidabili si scambiano
  (assegnato a A ma piu' vicino a B), le piu' frequenti.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo
from src.utils.incroci import chiave

log = logging.getLogger("i06_controllo_assegnazione")

RAGGIO_VICINO_M = 50.0      # sito "giusto" per coordinate: nodo entro 50 m
MIN_INCIDENTI_SITO = 20


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    inc_tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    periodo, _, _ = date_periodo(config, inc_tutti["data"].max())
    siti = gpd.read_file(con_periodo(RADICE_PROGETTO / cfg["paths"]["priorita"], periodo), layer="siti")
    tutte = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"])
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])

    nodo_sito = {}
    for s, nodi in zip(siti["id_int"], siti["id_nodi"].astype(str)):
        for n in nodi.split("|"):
            nodo_sito[int(n)] = s
    # Nodi fuori dai modelli (1-2 bracci, altri enti): sito = -nodo.
    tutte["sito"] = [nodo_sito.get(i, -i) for i in tutte["id_int"]]
    albero = cKDTree(np.c_[tutte.geometry.x, tutte.geometry.y])

    aff = inc[inc["coord_affidabili"].fillna(False).astype(bool)
              & np.isfinite(inc["x"]) & np.isfinite(inc["y"])].copy()
    d, j = albero.query(np.c_[aff["x"], aff["y"]])
    aff["dist_nodo_vicino_m"] = d
    aff["sito_vicino"] = np.where(d <= RAGGIO_VICINO_M, tutte["sito"].to_numpy()[j], np.nan)
    aff["sito_assegnato"] = pd.to_numeric(aff["id_int"].map(
        lambda i: nodo_sito.get(int(i), -int(i)) if pd.notna(i) else np.nan), errors="coerce").astype(float)
    aff["sito_vicino"] = aff["sito_vicino"].astype(float)
    ass = (aff["esito"] == "assegnato").to_numpy(bool)
    vicino_na = aff["sito_vicino"].isna().to_numpy(bool)
    uguale = (aff["sito_assegnato"] == aff["sito_vicino"]).to_numpy(bool)
    aff["controllo"] = np.select(
        [ass & vicino_na, ass & uguale, ass, ~ass & ~vicino_na],
        ["assegnato, nessun incrocio entro 50 m", "coerente",
         "assegnato a un altro sito", "non assegnato ma vicino a un incrocio"],
        "non assegnato, nessun incrocio entro 50 m")
    # Distanza tra il sito assegnato e quello vicino (scambi tra siti vicini
    # o errori lontani).
    xy_sito = siti.set_index("id_int").geometry
    altro = aff["controllo"] == "assegnato a un altro sito"
    pa = aff.loc[altro, "sito_assegnato"].map(xy_sito)
    pv = aff.loc[altro, "sito_vicino"].map(xy_sito)
    ok = pa.notna() & pv.notna()
    aff.loc[pa[ok].index, "dist_tra_siti_m"] = [a.distance(b) for a, b in zip(pa[ok], pv[ok])]

    tot = len(aff)
    righe = [{"gruppo": "rete", "valore": "tutti", "esito": k, "incidenti": v, "quota": v / tot}
             for k, v in aff["controllo"].value_counts().items()]
    for col in ["metodo", "livello"]:
        for val, g in aff[ass].groupby(col):
            for k, v in g["controllo"].value_counts().items():
                righe.append({"gruppo": col, "valore": val, "esito": k, "incidenti": v, "quota": v / len(g)})
    sintesi = pd.DataFrame(righe)
    dist_scambi = aff.loc[altro, "dist_tra_siti_m"]
    log.info("Incidenti con coordinate affidabili: %d", tot)
    for k, v in aff["controllo"].value_counts().items():
        log.info("  %-45s %6d (%.1f%%)", k, v, 100 * v / tot)
    log.info("Assegnati a un altro sito: distanza tra i siti mediana %.0f m, oltre 200 m %.0f%%",
             dist_scambi.median(), 100 * (dist_scambi > 200).mean())

    # Per sito.
    s = siti.set_index("id_int")
    per = pd.DataFrame(index=s.index)
    a_ass = aff[ass]
    per["affidabili_assegnati"] = a_ass.groupby("sito_assegnato").size()
    per["affidabili_coerenti"] = a_ass[a_ass["controllo"] == "coerente"].groupby("sito_assegnato").size()
    per["affidabili_qui_ma_vicini_altrove"] = a_ass[a_ass["controllo"] != "coerente"].groupby("sito_assegnato").size()
    vic = aff[aff["sito_vicino"].notna() & (aff["controllo"] != "coerente")]
    per["affidabili_vicini_qui_ma_assegnati_altrove"] = vic[vic["esito"] == "assegnato"].groupby("sito_vicino").size()
    per["affidabili_vicini_qui_non_assegnati"] = vic[vic["esito"] != "assegnato"].groupby("sito_vicino").size()
    per = per.fillna(0).astype(int)
    per["quota_coerenti"] = per["affidabili_coerenti"] / per["affidabili_assegnati"].replace(0, np.nan)
    per["affidabili_vicini_qui"] = (per["affidabili_coerenti"] + per["affidabili_vicini_qui_ma_assegnati_altrove"]
                                    + per["affidabili_vicini_qui_non_assegnati"])
    per["rapporto_assegnati_su_vicini"] = per["affidabili_assegnati"] / per["affidabili_vicini_qui"].replace(0, np.nan)

    # Posizioni di riferimento 2005-2013 per la coppia di vie principale.
    rif = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["riferimento_posizioni"])
    rif["k1"], rif["k2"] = rif["via1"].map(chiave), rif["via2"].map(chiave)
    rif["coppia"] = [tuple(sorted((a, b))) if a and b else None for a, b in zip(rif["k1"], rif["k2"])]
    rif_xy = rif.dropna(subset=["coppia"]).groupby("coppia")[["x", "y"]].apply(lambda g: g.to_numpy())
    asg = inc[inc["esito"] == "assegnato"].copy()
    asg["sito"] = asg["id_int"].map(lambda i: nodo_sito.get(int(i)))
    asg["coppia"] = [tuple(sorted((a, b))) for a, b in zip(asg["va"], asg["vb"])]
    principale = asg.groupby("sito")["coppia"].agg(lambda c: c.value_counts().index[0])
    dist_rif, n_rif = {}, {}
    for sid, cp in principale.items():
        pts = rif_xy.get(cp)
        if pts is None or sid not in s.index:
            continue
        nodi = [int(n) for n in str(s.at[sid, "id_nodi"]).split("|")]
        g = tutte.set_index("id_int").loc[nodi].geometry
        dmin = np.min(np.hypot(pts[:, 0][:, None] - g.x.to_numpy()[None], pts[:, 1][:, None] - g.y.to_numpy()[None]), axis=1)
        dist_rif[sid], n_rif[sid] = float(np.median(dmin)), len(pts)
    per["rif_2005_2013_n"] = pd.Series(n_rif)
    per["rif_2005_2013_dist_mediana_m"] = pd.Series(dist_rif)

    # Geometria del sito.
    est = {}
    for sid, nodi in zip(s.index, s["id_nodi"].astype(str)):
        ids = [int(n) for n in nodi.split("|")]
        if len(ids) > 1:
            g = tutte.set_index("id_int").loc[ids].geometry
            xy = np.c_[g.x, g.y]
            est[sid] = float(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).max())
    per["estensione_m"] = pd.Series(est).reindex(per.index).fillna(0)
    out = s[["toponimo", "n_nodi", "spf_categoria", "n_incidenti", "E_i", "excess_EPDO_i", "n_bracci",
             "flusso_entrante", "flusso_imputato", "n_archi_tomtom", "is_semaforizzata",
             "semaforo_da_incidenti", "dist_semaforo_m"]].join(per)
    out = out[out["n_incidenti"] >= MIN_INCIDENTI_SITO]

    def motivi_da(regole):
        m = pd.Series("", index=out.index)
        for mask, testo in regole:
            mask = mask.fillna(False)
            m.loc[mask] = m.loc[mask] + np.where(m.loc[mask] == "", "", "; ") + testo
        return m

    # Errori probabili di assegnazione: il conteggio del sito va verificato.
    out["anomalie"] = motivi_da([
        ((out["affidabili_assegnati"] >= 3) & (out["quota_coerenti"] < 0.5),
         "meno di meta' degli incidenti affidabili assegnati qui sono vicini a questo sito"),
        ((out["affidabili_vicini_qui_ma_assegnati_altrove"] >= 3)
         & (out["affidabili_vicini_qui_ma_assegnati_altrove"] > out["affidabili_coerenti"]),
         "molti incidenti affidabili vicini a questo sito sono assegnati altrove"),
        (out["affidabili_vicini_qui_non_assegnati"] >= 5, "molti incidenti affidabili vicini non assegnati"),
        ((out["rif_2005_2013_n"] >= 5) & (out["rif_2005_2013_dist_mediana_m"] > 50),
         "posizioni 2005-2013 della coppia di vie lontane dal sito"),
    ])
    # Note sulla geometria: il conteggio e' plausibile, l'atteso e' incerto.
    out["note_geometria"] = motivi_da([
        (out["estensione_m"] > 300, "sito molto esteso (piazze concatenate)"),
        (out["n_bracci"] > 8, "bracci > 8 (piazzale o nodo complesso: atteso incerto)"),
        ((out["n_archi_tomtom"] == 0) & (out["spf_categoria"] != "non_sem_locale"),
         "nessun arco TomTom: flusso stimato"),
    ])
    motivi = out["anomalie"]
    out["esito_controllo"] = np.where(motivi == "", "ok", "da controllare")
    out = out.sort_values("n_incidenti", ascending=False)

    scambi = (aff[altro].groupby(["sito_assegnato", "sito_vicino"]).size().rename("incidenti").reset_index()
              .sort_values("incidenti", ascending=False))
    nome = s["toponimo"]
    scambi["sito_assegnato_nome"] = scambi["sito_assegnato"].map(nome)
    scambi["sito_vicino_nome"] = scambi["sito_vicino"].map(nome)
    scambi["dist_tra_siti_m"] = [xy_sito[a].distance(xy_sito[b]) if a in xy_sito.index and b in xy_sito.index
                                 else np.nan for a, b in zip(scambi["sito_assegnato"], scambi["sito_vicino"])]

    rep = con_periodo(RADICE_PROGETTO / "reports" / "controllo_assegnazione.xlsx", periodo)
    with pd.ExcelWriter(rep) as xw:
        sintesi.round(3).to_excel(xw, sheet_name="sintesi", index=False)
        out.round(3).reset_index().rename(columns={"id_int": "id_sito"}).to_excel(xw, sheet_name="siti", index=False)
        scambi.head(500).round(1).to_excel(xw, sheet_name="scambi", index=False)
    log.info("Siti con almeno %d incidenti: %d, da controllare %d", MIN_INCIDENTI_SITO, len(out),
             int((out["esito_controllo"] != "ok").sum()))
    log.info("Anomalie: %s", motivi[motivi != ""].str.split("; ").explode().value_counts().to_dict())
    log.info("Salvato %s", rep)


if __name__ == "__main__":
    main(carica_config())
