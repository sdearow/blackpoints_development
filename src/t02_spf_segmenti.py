"""Step t02 - SPF dei segmenti stradali ed eccesso EPDO degli ambiti.

Riprende la rete dei segmenti omogenei TomTom della pipeline originale (s02:
``data/interim/segmenti.gpkg``, con TGM, lunghezza, v85, dispersione delle
velocita', classifica PGTU) e la ricalibra sugli incidenti lungo le strade
geocodificati sul civico (t00):

1. ogni incidente geocodificato e' agganciato al segmento TomTom piu' vicino
   (entro ``RAGGIO_M``) della stessa via (nome abbinato come in t00);
2. SPF binomiale negativa per categoria (come s03: EXTRAURBANA, IQ (con S),
   IZ, Q, LOCALE), covariate log TGM e log lunghezza, estese con v85 e
   dispersione delle velocita' se migliorano l'AIC;
3. atteso di ogni ambito (t01) = somma degli attesi dei segmenti della stessa
   via in proporzione alla lunghezza coperta dall'ambito; alpha dell'ambito
   dalla varianza della somma;
4. Empirical Bayes, eccesso, eccesso EPDO (peso medio dell'ambito) ed eccesso
   EPDO vulnerabile (pedoni x ``vulnerabili.fattore_pedoni``).

Gli incidenti agganciati sono solo quelli geocodificati (circa meta' degli
incidenti lungo le strade): l'atteso e' quindi l'atteso di incidenti
geocodificati, coerente con i conteggi degli ambiti.

Output: colonne aggiunte a ``classifiche_segmenti.parquet`` e al layer
``ambiti`` (E, EB, eccesso, eccesso EPDO, ranghi), ``reports/spf_segmenti.csv``.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo
from src.s03_spf import calibra_nb2
from src.utils.incroci import IndiceIncroci

log = logging.getLogger("t02_spf_segmenti")
RAGGIO_M = 25.0
COV_BASE = ["log_tgm", "log_lunghezza"]
COV_ESTESE = ["log_tgm", "log_lunghezza", "v85_10", "iqr_velocita_medio"]


def categoria(r) -> str:
    if bool(r.get("is_extraurbana_cdr", False)):
        return "EXTRAURBANA"
    pgtu = r.get("pgtu_classifica")
    if isinstance(pgtu, str) and pgtu.strip():
        c = pgtu.strip().upper()
        return "IQ" if c == "S" else c
    return "LOCALE"


def aggancia(inc: pd.DataFrame, seg: gpd.GeoDataFrame, idx: IndiceIncroci) -> pd.Series:
    """id_segmento per ogni incidente: segmento piu' vicino entro RAGGIO_M
    con la stessa via; NaN se non c'e'."""
    chiave_seg = seg["toponimo"].map(lambda t: "|".join(sorted(idx.risolvi_nome(t)[0])) if isinstance(t, str) else "")
    # punti campione lungo i segmenti (ogni 10 m) per la ricerca dei vicini
    pts, owner = [], []
    for j, g in enumerate(seg.geometry):
        n = max(int(g.length // 10), 1)
        for t in np.linspace(0, g.length, n + 1):
            p = g.interpolate(t)
            pts.append((p.x, p.y))
            owner.append(j)
    owner = np.asarray(owner)
    albero = cKDTree(np.array(pts))
    out = pd.Series(np.nan, index=inc.index)
    k_inc = inc["via1"].map(lambda v: "|".join(sorted(idx.risolvi_nome(v)[0])) if isinstance(v, str) else "")
    vicini = albero.query_ball_point(np.c_[inc["x_civ"], inc["y_civ"]], RAGGIO_M + 10)
    for i, (ii, cand) in enumerate(zip(inc.index, vicini)):
        js = np.unique(owner[cand]) if cand else []
        best, dbest = None, RAGGIO_M
        p = Point(inc["x_civ"].iat[i], inc["y_civ"].iat[i])
        for j in js:
            if k_inc.iat[i] and chiave_seg.iat[j] and set(k_inc.iat[i].split("|")) & set(chiave_seg.iat[j].split("|")):
                d = seg.geometry.iat[j].distance(p)
                if d <= dbest:
                    best, dbest = j, d
        if best is not None:
            out.loc[ii] = seg["id_segmento"].iat[best]
    return out, chiave_seg


def costruisci_rete_segmenti(config: dict[str, Any]):
    """Segmenti omogenei della rete TomTom (stessa procedura di s02, senza
    l'abbinamento degli incidenti): catene di archi con lo stesso toponimo e
    TGM simile, interrotte agli incroci, spezzate oltre la lunghezza massima.
    Salva ``paths.interim.segmenti``. Serve quando la pipeline delle
    intersezioni gira senza s02."""
    from src.s02_matching import (costruisci_nodi, costruisci_segmenti, estrai_endpoint_archi,
                                  estrai_intersezioni, salva_segmenti)
    m = config["matching"]
    rete = gpd.read_file(RADICE_PROGETTO / config["paths"]["interim"]["rete_tomtom_prep"], layer="rete_prep")
    tol = float(m.get("tolleranza_nodo", 0.5))
    inter, archi_nodi = estrai_intersezioni(
        rete, tolleranza_m=tol, filtra_falsi_incroci=m.get("filtra_falsi_incroci", True),
        raggio_cluster_intersezioni_m=float(m.get("raggio_cluster_intersezioni", 30.0)),
        raggio_toponimi_m=float(m.get("raggio_toponimi_intersezione", 20.0)))
    nodi, _ = costruisci_nodi(estrai_endpoint_archi(rete), tolleranza_m=tol)
    seg, _ = costruisci_segmenti(
        rete, df_archi_nodi=archi_nodi, df_nodi=nodi,
        soglia_var_tgm=float(m["soglia_variazione_tgm_segmento"]),
        lung_min=float(m["lunghezza_min_segmento"]), lung_max=float(m["lunghezza_max_segmento"]),
        id_nodi_intersezione=set(inter["id_nodo"].tolist()))
    seg["has_semaforo_isolato"] = False
    out = RADICE_PROGETTO / config["paths"]["interim"]["segmenti"]
    out.parent.mkdir(parents=True, exist_ok=True)
    salva_segmenti(seg, out)
    log.info("Segmenti omogenei TomTom costruiti: %d", len(seg))


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from src.i01_intersezioni_osm import carica_osm
    from src.s04_empirical_bayes import calcola_eb

    crs = config["crs"]["metrico"]
    tut = pd.read_parquet(RADICE_PROGETTO / "data" / "interim" / "incidenti_segmenti.parquet")
    periodo, inizio, fine = date_periodo(config, tut["data"].max())
    n_anni = ((fine - inizio).days + 1) / 365.25
    inc = tut[tut["data"].between(inizio, fine) & tut["usabile_black_spot"].fillna(False).astype(bool)].copy()

    p_seg = RADICE_PROGETTO / config["paths"]["interim"]["segmenti"]
    if not p_seg.exists():
        log.info("Segmenti omogenei non trovati (%s): li costruisco dalla rete TomTom", p_seg)
        costruisci_rete_segmenti(config)
    seg = gpd.read_file(p_seg).to_crs(crs)
    seg = seg[~seg["is_extraurbana_altri_enti"].fillna(False).astype(bool)].reset_index(drop=True)
    osm = carica_osm(RADICE_PROGETTO / config["intersezioni"]["rete_osm"], crs)
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)
    inc["id_segmento"], chiave_seg = aggancia(inc, seg, idx)
    log.info("Periodo %s: incidenti geocodificati %d, agganciati a un segmento TomTom %d (%.0f%%)", periodo,
             len(inc), int(inc["id_segmento"].notna().sum()), 100 * inc["id_segmento"].notna().mean())

    # Dataset dei segmenti e SPF per categoria.
    conta = inc.groupby("id_segmento").size()
    seg["n_incidenti"] = seg["id_segmento"].map(conta).fillna(0).astype(int)
    seg["log_tgm"] = np.log(seg["tgm_medio"].clip(lower=1))
    seg["log_lunghezza"] = np.log(seg["lunghezza_m"].clip(lower=10))
    seg["v85_10"] = seg["v85_medio"].fillna(seg["v85_medio"].median()) / 10
    seg["iqr_velocita_medio"] = seg["iqr_velocita_medio"].fillna(seg["iqr_velocita_medio"].median())
    seg["log_n_anni"] = np.log(n_anni)
    seg["categoria_spf"] = seg.apply(categoria, axis=1)
    seg = seg[seg["tgm_medio"].notna()]
    seg["E_i"], seg["k_spf"] = np.nan, np.nan
    diag = []
    import statsmodels.api as sm
    for cat, d in seg.groupby("categoria_spf"):
        if len(d) < 50 or d["n_incidenti"].sum() < 30:
            log.info("  %-12s n=%d O=%d: troppo pochi, nessun modello", cat, len(d), int(d["n_incidenti"].sum()))
            continue
        base, est = calibra_nb2(d, COV_BASE), calibra_nb2(d, COV_ESTESE)
        m = est if (est.get("converged") and base.get("converged") and est["aic"] < base["aic"]
                    and est["coefficienti"].get("log_tgm", 0) > 0) else base
        X = sm.add_constant(d[m["nomi_covariate"]].to_numpy(float), has_constant="add")
        E = m["modello"].predict(X, offset=d["log_n_anni"].to_numpy(float))
        seg.loc[d.index, "E_i"], seg.loc[d.index, "k_spf"] = E, m["k"]
        O = d["n_incidenti"].to_numpy(float)
        pearson = float(np.sum((O - E) ** 2 / (E + m["k"] * E ** 2)) / (len(d) - 1))
        dec = pd.qcut(pd.Series(E), 10, labels=False, duplicates="drop")
        oe = pd.Series(O).groupby(dec).sum() / pd.Series(E).groupby(dec).sum()
        diag.append({"categoria": cat, "n_segmenti": len(d), "incidenti": int(O.sum()), "attesi": round(E.sum(), 1),
                     "alpha": round(m["k"], 3), "pearson_df": round(pearson, 2),
                     "OE_decili": " ".join(f"{v:.2f}" for v in oe.values),
                     "covariate": ", ".join(m["nomi_covariate"]),
                     "coefficienti": "; ".join(f"{k}={v:.3f}" for k, v in m["coefficienti"].items())})
        log.info("  %-12s n=%5d O=%5d E=%7.1f alpha=%.2f Pearson/df=%.2f O/E decili %s", cat, len(d), int(O.sum()),
                 E.sum(), m["k"], pearson, diag[-1]["OE_decili"])
    pd.DataFrame(diag).to_csv(con_periodo(RADICE_PROGETTO / "reports" / "spf_segmenti.csv", periodo), index=False)

    # Atteso degli ambiti: segmenti della stessa via in proporzione alla
    # lunghezza coperta dall'ambito (buffer 15 m).
    p_amb = con_periodo(RADICE_PROGETTO / "data" / "processed" / "ambiti_segmenti.gpkg", periodo)
    p_cls = con_periodo(RADICE_PROGETTO / "data" / "processed" / "classifiche_segmenti.parquet", periodo)
    amb = gpd.read_file(p_amb, layer="ambiti").to_crs(crs)
    cls = pd.read_parquet(p_cls)
    seg_ok = seg[seg["E_i"].notna()]
    sidx = seg_ok.sindex
    E_amb, k_amb = [], []
    for g, kv in zip(amb.geometry, amb["chiave_via"]):
        buf = g.buffer(15)
        Es, Ks = [], []
        for j in sidx.query(buf, predicate="intersects"):
            s = seg_ok.iloc[j]
            ck = chiave_seg.loc[s.name] if s.name in chiave_seg.index else ""
            if not (ck and set(ck.split("|")) & set(str(kv).split("|"))):
                continue
            quota = s.geometry.intersection(buf).length / max(s.geometry.length, 1)
            Es.append(s["E_i"] * min(quota, 1))
            Ks.append(s["k_spf"])
        if Es and sum(Es) > 0:
            Es, Ks = np.array(Es), np.array(Ks)
            E_amb.append(Es.sum())
            k_amb.append(float(np.sum(Ks * Es ** 2) / Es.sum() ** 2))
        else:
            E_amb.append(np.nan)
            k_amb.append(np.nan)
    amb["E_i"], amb["k_spf"] = E_amb, k_amb
    eb = calcola_eb(O_i=amb["n_incidenti"].to_numpy(float), E_i=amb["E_i"].to_numpy(float),
                    k=amb["k_spf"].to_numpy(float))
    for c, v in eb.items():
        amb[c] = v
    n = amb["n_incidenti"].astype(float)
    amb["excess_EPDO_i"] = amb["excess_i"] * amb["EPDO"] / n
    amb["excess_EPDO_vulnerabile"] = amb["excess_i"] * amb["EPDO_vulnerabile"] / n
    log.info("Ambiti con atteso: %d su %d; eccesso EPDO > 0: %d", int(amb["E_i"].notna().sum()), len(amb),
             int((amb["excess_EPDO_i"] > 0).sum()))
    for nome, col in [("eccesso_EPDO", "excess_EPDO_i"), ("eccesso_vulnerabile", "excess_EPDO_vulnerabile")]:
        o = amb[amb[col].notna()].sort_values(col, ascending=False, kind="stable").head(500)
        amb[f"rango_{nome}"] = amb["id_ambito"].map(dict(zip(o["id_ambito"], range(1, len(o) + 1))))
    agg = ["E_i", "k_spf", "w_i", "EB_i", "excess_i", "excess_EPDO_i", "excess_EPDO_vulnerabile",
           "rango_eccesso_EPDO", "rango_eccesso_vulnerabile"]
    cls = cls.drop(columns=[c for c in agg if c in cls]).merge(amb[["id_ambito"] + agg], on="id_ambito", how="left")
    cls.to_parquet(p_cls, index=False)
    if p_amb.exists():
        p_amb.unlink()
    amb.to_file(p_amb, driver="GPKG", layer="ambiti")
    rep = con_periodo(RADICE_PROGETTO / "reports" / "ambiti_segmenti.xlsx", periodo)
    with pd.ExcelWriter(rep, mode="a", if_sheet_exists="replace") as xw:
        for nome in ["eccesso_EPDO", "eccesso_vulnerabile"]:
            col = f"rango_{nome}"
            d = cls[cls[col].notna()].sort_values(col).drop(columns=["coords"], errors="ignore")
            d[[col] + [c for c in d.columns if c != col]].to_excel(xw, sheet_name=nome, index=False)
    log.info("Aggiornati %s, %s, %s", p_cls, p_amb, rep)


if __name__ == "__main__":
    main(carica_config())
