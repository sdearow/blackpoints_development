"""Step t00 - Incidenti lungo le strade (segmenti): qualita' della localizzazione.

Dagli incidenti unificati (i00) si tolgono quelli assegnati a un'intersezione
(i02). Restano gli incidenti lungo le strade, che si localizzano con:

- ``civico``: via + numero civico -> si possono ricollocare sul civico;
- ``palo``, ``chilometrica``, ``descrittiva`` (testo libero senza numero
  utile), ``nessuno`` (solo la via): posizione non ricostruibile dai dati,
  trattati a parte e non usati per i black spot dei segmenti;
- ``intersezione_non_assegnata``: dichiarati all'intersezione ma non
  ricollocati su un incrocio (i02), anch'essi a parte.

Per ogni incidente con coordinate si misura la distanza dalla via dichiarata
(rete OSM, per nome): oltre ``DIST_COERENTE_M`` la posizione non e'
coerente con la via. Il controllo e' fatto anno per anno: le coordinate sono
affidabili solo da novembre 2025, ma anche dopo ci sono posizioni sbagliate.

Ricollocazione sui civici: un dizionario (via, civico) -> posizione costruito
dagli incidenti con coordinate affidabili e coerenti con la via (2005-2013,
da novembre 2025); i civici mancanti sono interpolati lungo la via tra i due
civici noti dello stesso lato (pari / dispari) piu' vicini per numero.

Output:
- ``data/interim/incidenti_segmenti.parquet``: incidenti lungo le strade con
  ``rif_tipo``, distanza dalla via, posizione ricollocata e metodo;
- ``reports/segmenti_qualita_localizzazione.xlsx``: tabelle per anno.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import substring

from src.config import RADICE_PROGETTO, carica_config
from src.utils.incroci import IndiceIncroci

log = logging.getLogger("t00_incidenti_segmenti")

DIST_COERENTE_M = 50.0
TIPI_USABILI = {"civico"}


def _distanze_dalla_via(df: pd.DataFrame, idx: IndiceIncroci, xcol: str, ycol: str) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    ok = df[xcol].notna() & df["via1"].notna()
    for via, g in df[ok].groupby("via1"):
        chiavi, _ = idx.risolvi_nome(via)
        if not chiavi:
            continue
        geom = idx._unione(chiavi)
        out.loc[g.index] = [geom.distance(Point(x, y)) for x, y in zip(g[xcol], g[ycol])]
    return out


def dizionario_civici(rif: pd.DataFrame, recenti: pd.DataFrame, idx: IndiceIncroci) -> pd.DataFrame:
    """(chiave via, civico) -> posizione mediana, dagli incidenti con
    coordinate affidabili e a meno di DIST_COERENTE_M dalla via."""
    base = pd.concat([rif.assign(origine="2005-2013"), recenti.assign(origine="dal 2025-11")])
    base = base[base["rif_numero"].notna() & base["via1"].notna() & base["x"].notna()].copy()
    base["dist_via"] = _distanze_dalla_via(base, idx, "x", "y")
    base = base[base["dist_via"] <= DIST_COERENTE_M]
    base["chiave"] = base["via1"].map(lambda v: "|".join(sorted(idx.risolvi_nome(v)[0])) or None)
    base = base.dropna(subset=["chiave"])
    base["civico"] = base["rif_numero"].astype(int)
    diz = base.groupby(["chiave", "civico"]).agg(x=("x", "median"), y=("y", "median"),
                                                 n=("x", "size")).reset_index()
    return diz


def ricolloca_civici(seg: pd.DataFrame, diz: pd.DataFrame, idx: IndiceIncroci) -> pd.DataFrame:
    seg = seg.copy()
    seg["x_civ"], seg["y_civ"], seg["metodo_civico"] = np.nan, np.nan, None
    per_via = {k: g.sort_values("civico") for k, g in diz.groupby("chiave")}
    m = seg["rif_tipo"].eq("civico") & seg["via1"].notna()
    for via, g in seg[m].groupby("via1"):
        chiavi, _ = idx.risolvi_nome(via)
        k = "|".join(sorted(chiavi))
        noti = per_via.get(k)
        if noti is None or noti.empty:
            continue
        geom = idx._unione(chiavi)
        lineare = getattr(geom, "geom_type", "") == "LineString"
        for i, num in zip(g.index, g["rif_numero"].astype(int)):
            esatto = noti[noti["civico"] == num]
            if len(esatto):
                seg.loc[i, ["x_civ", "y_civ", "metodo_civico"]] = [esatto["x"].iloc[0], esatto["y"].iloc[0], "civico noto"]
                continue
            lato = noti[noti["civico"] % 2 == num % 2]
            sotto, sopra = lato[lato["civico"] < num], lato[lato["civico"] > num]
            if len(sotto) and len(sopra):
                a, b = sotto.iloc[-1], sopra.iloc[0]
                if b["civico"] - a["civico"] > 200:
                    continue
                t = (num - a["civico"]) / (b["civico"] - a["civico"])
                if lineare:
                    pa, pb = geom.project(Point(a["x"], a["y"])), geom.project(Point(b["x"], b["y"]))
                    p = geom.interpolate(pa + t * (pb - pa))
                    x, y = p.x, p.y
                else:
                    x, y = a["x"] + t * (b["x"] - a["x"]), a["y"] + t * (b["y"] - a["y"])
                seg.loc[i, ["x_civ", "y_civ", "metodo_civico"]] = [x, y, "interpolato"]
    return seg


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from src.i01_intersezioni_osm import carica_osm

    cfg = config["intersezioni"]
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["incidenti"])
    ass = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    assegnati = set(ass.loc[ass["esito"] == "assegnato", "id_incidente"])
    seg = inc[~inc["id_incidente"].isin(assegnati)].copy()
    seg.loc[seg["rif_tipo"] == "intersezione", "rif_tipo"] = "intersezione_non_assegnata"
    log.info("Incidenti: %d; assegnati alle intersezioni: %d; lungo le strade o non assegnati: %d",
             len(inc), len(assegnati), len(seg))

    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], config["crs"]["metrico"])
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)

    seg["via_trovata"] = seg["via1"].map(lambda v: bool(idx.risolvi_nome(v)[0]) if isinstance(v, str) else False)
    seg["dist_via_m"] = _distanze_dalla_via(seg, idx, "x", "y")
    seg["coord_coerenti"] = seg["dist_via_m"] <= DIST_COERENTE_M
    seg["periodo_coord"] = np.where(seg["data"] >= pd.Timestamp(cfg["data_inizio_coordinate_affidabili"]),
                                    "affidabili (da nov 2025)", "non affidabili")

    # Dizionario dei civici e ricollocazione.
    p_civ = (RADICE_PROGETTO / cfg["paths"]["riferimento_posizioni"]).with_name(
        "posizioni_riferimento_civici.parquet")
    rif = pd.read_parquet(p_civ)
    recenti = seg[(seg["periodo_coord"] != "non affidabili") & seg["rif_tipo"].eq("civico")][
        ["id_incidente", "anno", "via1", "rif_numero", "x", "y"]]
    diz = dizionario_civici(rif, recenti, idx)
    log.info("Dizionario civici: %d civici su %d vie", len(diz), diz["chiave"].nunique())
    seg = ricolloca_civici(seg, diz, idx)

    seg["usabile_black_spot"] = seg["rif_tipo"].isin(TIPI_USABILI) & seg["x_civ"].notna()

    # Tabelle per anno.
    tab_tipo = seg.pivot_table(index="anno", columns="rif_tipo", values="id_incidente",
                               aggfunc="size", fill_value=0)
    tab_tipo["totale"] = tab_tipo.sum(axis=1)
    coer = (seg[seg["x"].notna()].groupby(["anno", "rif_tipo"])["coord_coerenti"].mean()
            .unstack().round(3))
    con_coord = seg.groupby(["anno", "rif_tipo"])["x"].apply(lambda s: s.notna().mean()).unstack().round(3)
    civ = seg[seg["rif_tipo"] == "civico"]
    ricoll = civ.groupby("anno")["metodo_civico"].value_counts().unstack().fillna(0).astype(int)
    ricoll["non ricollocati"] = civ.groupby("anno")["x_civ"].apply(lambda s: int(s.isna().sum()))
    ricoll["quota ricollocati"] = (1 - ricoll["non ricollocati"] / civ.groupby("anno").size()).round(3)
    # Spostamento tra coordinate originali e civico ricollocato.
    d = civ[civ["x_civ"].notna() & civ["x"].notna()]
    spost = d.assign(sp=np.hypot(d["x"] - d["x_civ"], d["y"] - d["y_civ"])).groupby("anno")["sp"].describe(
        percentiles=[.5, .9])[["count", "50%", "90%"]].round(0)
    a_parte = seg[~seg["usabile_black_spot"]]
    tab_parte = a_parte.pivot_table(index="anno", columns="rif_tipo", values="id_incidente",
                                    aggfunc="size", fill_value=0)
    tab_parte["totale a parte"] = tab_parte.sum(axis=1)
    tab_parte["usabili per i black spot"] = seg[seg["usabile_black_spot"]].groupby("anno").size()

    rep = RADICE_PROGETTO / "reports" / "segmenti_qualita_localizzazione.xlsx"
    with pd.ExcelWriter(rep) as xw:
        tab_tipo.to_excel(xw, sheet_name="per_anno_tipo")
        tab_parte.to_excel(xw, sheet_name="a_parte_per_anno")
        coer.to_excel(xw, sheet_name="coord_coerenti_con_via")
        con_coord.to_excel(xw, sheet_name="con_coordinate")
        ricoll.to_excel(xw, sheet_name="civici_ricollocati")
        spost.to_excel(xw, sheet_name="spostamento_su_civico_m")
    out = RADICE_PROGETTO / "data" / "interim" / "incidenti_segmenti.parquet"
    seg.to_parquet(out, index=False)
    log.info("Per anno e tipo:\n%s", tab_tipo.to_string())
    log.info("Coordinate coerenti con la via (<= %.0f m):\n%s", DIST_COERENTE_M, coer.to_string())
    log.info("Civici ricollocati:\n%s", ricoll.to_string())
    log.info("Spostamento coordinate -> civico (m):\n%s", spost.to_string())
    log.info("Salvati %s, %s", out, rep)


if __name__ == "__main__":
    main(carica_config())
