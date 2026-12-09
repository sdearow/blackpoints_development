"""Step i03 - SPF, Empirical Bayes e priorita' delle intersezioni.

Sulle intersezioni OSM (i01) con gli incidenti assegnati per nome (i02),
periodo ``intersezioni.data_inizio`` - ultimo incidente disponibile:

1. dataset per intersezione: conteggi per gravita' e pedoni, flusso
   entrante, classe di bracci (<=3 / 4 / 5+), classe della strada che
   incrocia (locale se non nota), categoria SPF:
   ``semaforizzata``, ``non_sem_principale`` (strada principale o
   secondaria), ``non_sem_locale``;
2. SPF binomiale negativa per categoria (riusa ``calibra_nb2`` di s03).
   Modello base: log flusso. Esteso: + log flusso^2 centrato, classi di
   bracci, flusso imputato, classe della strada che incrocia. L'esteso e' adottato solo se migliora l'AIC e
   i coefficienti hanno il segno atteso (flusso > 0, bracci >= 0);
3. diagnostica di calibrazione: O/E per decile, CURE sul flusso, Pearson;
4. Empirical Bayes con k = alpha, EPDO, costo sociale (riusa s04);
5. indice di priorita' e fasce (riusa s05), senza componente velocita'.

Le intersezioni con 1-2 bracci (punti dove una via cambia nome) restano
fuori dai modelli.

Output: ``data/processed/priorita_intersezioni.gpkg`` (layer
``intersezioni``), ``data/processed/spf_intersezioni.pkl``,
``reports/diagnostica_spf_intersezioni.csv``.
"""

from __future__ import annotations

import logging
from collections import defaultdict
import pickle
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo
from src.s03_spf import calibra_nb2
from src.s04_empirical_bayes import arricchisci_con_eb_epdo
from src.s05_indice_composito import assembla_priorita, riassumi_priorita

log = logging.getLogger("i03_spf_eb_intersezioni")

COV_BASE = ["log_flusso"]
COV_ESTESE = ["log_flusso", "log_flusso_sq", "bracci_4", "bracci_5p", "flusso_imputato",
              "incrocia_secondaria", "incrocia_principale", "incrocia_servizio",
              "pgtu_max_Q", "pgtu_max_IZ", "pgtu_max_IQ", "pgtu_max_S",
              "pgtu_min_Q", "pgtu_min_IZ", "pgtu_min_IQ",
              "rotatoria", "v85_10", "iqr_velocita", "fermata_tpl"]
SEGNO_ATTESO = {"log_flusso": 1, "bracci_4": 1, "bracci_5p": 1, "incrocia_secondaria": 1}
# Variabili facoltative: entrano nel modello di una categoria solo se
# significative (p < P_MAX_FACOLTATIVE), una alla volta a partire dalla meno
# significativa. v85 ha segno negativo: in citta' una v85 bassa indica tessuto
# denso, congestione, sosta e pedoni (contesto), non "velocita' che protegge".
FACOLTATIVE = ["incrocia_servizio", "rotatoria", "fermata_tpl", "iqr_velocita",
               "pgtu_max_Q", "pgtu_max_IZ", "pgtu_max_IQ", "pgtu_max_S",
               "pgtu_min_Q", "pgtu_min_IZ", "pgtu_min_IQ"]
P_MAX_FACOLTATIVE = 0.05
# Zona (distanza da Piazza Venezia): sempre nel modello, riferimento 7-12 km.
# Senza la zona v85 sovrastima il centro (v85 bassa) e sottostima la periferia.
CENTRO_ROMA = (12.4823, 41.8960)  # Piazza Venezia, WGS84
COV_ZONA = ["zona_centro", "zona_semicentro", "zona_periferia"]
COV_ESTESE = COV_ESTESE + COV_ZONA
# Classe della strada che incrocia (la meno importante): riferimento = locale,
# che vale anche quando la classe non e' nota. Una variabile 0/1 entra nel
# modello di una categoria solo se riguarda almeno MIN_SITI_VARIABILE siti.
MIN_SITI_VARIABILE = 20


def semafori_da_incidenti(df: gpd.GeoDataFrame, config: dict[str, Any]) -> gpd.GeoDataFrame:
    """Incroci grandi con i semafori del catasto oltre i 30 m di i01 (linee
    d'arresto su carreggiate separate): semaforizzati se un semaforo
    veicolare e' entro ``raggio_semaforo_esteso_m`` e almeno
    ``quota_semaforo_dichiarato`` degli incidenti (minimo
    ``min_incidenti_semaforo``) e' dichiarato a intersezione semaforizzata.
    Negli incroci semaforizzati del catasto la quota tipica e' 0,56; in
    quelli non semaforizzati 0 (mediana). Colonna ``semaforo_da_incidenti``."""
    from scipy.spatial import cKDTree
    cfg = config["intersezioni"]
    sem = gpd.read_file(RADICE_PROGETTO / config["paths"]["interim"]["semafori_prep"])
    sem = sem[sem.get("is_veicolare", True).fillna(False).astype(bool)].to_crs(df.crs)
    d, _ = cKDTree(np.c_[sem.geometry.x, sem.geometry.y]).query(np.c_[df.geometry.x, df.geometry.y])
    df["dist_semaforo_m"] = d
    nuovo = (~df["semaforizzata"].astype(bool)
             & (d <= float(cfg.get("raggio_semaforo_esteso_m", 100)))
             & (df["n_incidenti"] >= int(cfg.get("min_incidenti_semaforo", 5)))
             & (df["quota_sem_dichiarata"].fillna(0) >= float(cfg.get("quota_semaforo_dichiarato", 0.4))))
    df["semaforo_da_incidenti"] = nuovo
    df["semaforizzata"] = df["semaforizzata"].astype(bool) | nuovo
    log.info("Semaforizzate aggiunte (semaforo entro %s m + incidenti dichiarati semaforizzati): %d",
             cfg.get("raggio_semaforo_esteso_m", 100), int(nuovo.sum()))
    return df


def prepara_dataset(inter: gpd.GeoDataFrame, inc: pd.DataFrame, n_anni: float,
                    config: dict[str, Any]) -> gpd.GeoDataFrame:
    ass = inc[inc["esito"] == "assegnato"].copy()
    ass["mortale"] = ass["n_morti"] > 0
    ass["ferito"] = (ass["n_feriti"] > 0) & ~ass["mortale"]
    ped = ass["coinvolge_pedoni"].fillna(False).astype(bool)
    ass["ped_mortale"] = ped & ass["mortale"]
    ass["ped_ferito"] = ped & ass["ferito"]
    conta = ass.groupby("id_int").agg(
        n_incidenti=("id_incidente", "size"),
        n_mortali=("mortale", "sum"),
        n_feriti=("ferito", "sum"),
        n_pedoni=("coinvolge_pedoni", "sum"),
        n_pedoni_mortali=("ped_mortale", "sum"),
        n_pedoni_feriti=("ped_ferito", "sum"),
        n_incidenti_storico=("fonte", lambda s: int((s == "storico").sum())),
    )
    conta["n_solo_danni"] = conta["n_incidenti"] - conta["n_mortali"] - conta["n_feriti"]

    conta["quota_sem_dichiarata"] = ass.groupby("id_int")["semaforizzata_dichiarata"].mean()
    df = inter.join(conta, on="id_int")
    for c in ["n_incidenti", "n_mortali", "n_feriti", "n_pedoni", "n_solo_danni",
              "n_incidenti_storico", "n_pedoni_mortali", "n_pedoni_feriti"]:
        df[c] = df[c].fillna(0).astype(int)
    df = semafori_da_incidenti(df, config)
    df["n_anni"] = n_anni
    df["log_n_anni"] = np.log(n_anni)
    df["log_flusso"] = np.log(df["flusso_entrante"].clip(lower=1.0))
    df["log_flusso_sq"] = (df["log_flusso"] - df["log_flusso"].mean()) ** 2
    df["bracci_4"] = (df["n_bracci"] == 4).astype(float)
    df["bracci_5p"] = (df["n_bracci"] >= 5).astype(float)
    df["flusso_imputato"] = df["flusso_imputato"].astype(float)
    classe_min = df["classe_min"].fillna("locale")
    df["incrocia_secondaria"] = (classe_min == "secondaria").astype(float)
    df["incrocia_principale"] = (classe_min == "principale").astype(float)
    df["incrocia_servizio"] = classe_min.isin(["servizio", "pedonale"]).astype(float)
    # Classifica PGTU (0 locale, 1 Q, 2 IZ, 3 IQ, 4 S): della strada piu'
    # importante (una classe) e di quella che incrocia (almeno quella classe).
    for k, nome in [(1, "Q"), (2, "IZ"), (3, "IQ"), (4, "S")]:
        df[f"pgtu_max_{nome}"] = (df["pgtu_max"] == k).astype(float)
        if k < 4:
            df[f"pgtu_min_{nome}"] = (df["pgtu_min"] >= k).astype(float)
    df["rotatoria"] = df["rotatoria"].astype(float)
    df["v85_10"] = df["v85"] / 10.0
    df["iqr_velocita"] = df["iqr_velocita"].astype(float)
    df["fermata_tpl"] = (df["n_fermate_tpl"] > 0).astype(float)
    centro = gpd.GeoSeries(gpd.points_from_xy([CENTRO_ROMA[0]], [CENTRO_ROMA[1]]),
                           crs="EPSG:4326").to_crs(df.crs).iloc[0]
    df["dist_centro_km"] = df.geometry.distance(centro) / 1000
    df["zona_centro"] = (df["dist_centro_km"] < 3).astype(float)
    df["zona_semicentro"] = df["dist_centro_km"].between(3, 7, inclusive="left").astype(float)
    df["zona_periferia"] = (df["dist_centro_km"] >= 12).astype(float)
    df["categoria_spf"] = np.where(
        df["semaforizzata"], "semaforizzata",
        np.where(df["classe_max"].isin(["principale", "secondaria"]),
                 "non_sem_principale", "non_sem_locale"))
    # Fuori dai modelli: punti dove una via cambia nome (1-2 bracci) e
    # intersezioni su strade di altri enti (GRA, autostrade, tratti ANAS).
    df["in_modello"] = ~df["n_bracci"].isin([1, 2]) & ~df["altri_enti"].astype(bool)
    return df


def _segni_ok(coef: dict[str, float]) -> bool:
    return all(coef[c] * s >= 0 for c, s in SEGNO_ATTESO.items() if c in coef)


def calibra(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    modelli = {}
    for cat, d in df[df["in_modello"]].groupby("categoria_spf"):
        base = calibra_nb2(d, COV_BASE)
        # Variabili 0/1 con meno di MIN_SITI_VARIABILE siti (o costanti) escluse.
        cov_est = [c for c in COV_ESTESE
                   if d[c].nunique() > 2
                   or MIN_SITI_VARIABILE <= d[c].sum() <= len(d) - MIN_SITI_VARIABILE]
        est = calibra_nb2(d, cov_est)
        # Selezione all'indietro delle variabili facoltative non significative.
        while est.get("converged"):
            pv = est["modello"].pvalues
            nomi = ["const"] + list(est["nomi_covariate"]) + ["alpha"]
            cand = {n: p for n, p in zip(nomi, pv) if n in FACOLTATIVE and p > P_MAX_FACOLTATIVE}
            if not cand:
                break
            togli = max(cand, key=cand.get)
            cov_est = [c for c in cov_est if c != togli]
            est = calibra_nb2(d, cov_est)
        scelta, motivo = base, "base"
        if est.get("converged") and base.get("converged"):
            if est["aic"] < base["aic"] and _segni_ok(est["coefficienti"]):
                scelta, motivo = est, "esteso (AIC migliore, segni coerenti)"
            elif est["aic"] < base["aic"]:
                motivo = "base (esteso con segni incoerenti)"
        coef = {k: round(v, 3) for k, v in scelta["coefficienti"].items()}
        log.info("  %-20s n=%5d O=%6d  %s  alpha=%.3f  coef=%s", cat, len(d),
                 int(d["n_incidenti"].sum()), motivo, scelta["alpha"], coef)
        scelta["categoria"] = cat
        scelta["motivo"] = motivo
        modelli[cat] = scelta
    return modelli


def predici(df: pd.DataFrame, modelli: dict[str, dict[str, Any]]) -> pd.DataFrame:
    import statsmodels.api as sm
    df = df.copy()
    df["E_i"] = np.nan
    df["k_spf"] = np.nan
    for cat, m in modelli.items():
        # Previsione anche per i nodi fuori dai modelli (1-2 bracci): servono
        # quando entrano in un sito con altri nodi (i03, aggrega_piazze).
        mask = ~df["altri_enti"].astype(bool) & (df["categoria_spf"] == cat)
        X = sm.add_constant(df.loc[mask, m["nomi_covariate"]].to_numpy(float), has_constant="add")
        df.loc[mask, "E_i"] = m["modello"].predict(X, offset=df.loc[mask, "log_n_anni"].to_numpy(float))
        df.loc[mask, "k_spf"] = m["k"]
    return df


def diagnostica(df: pd.DataFrame) -> pd.DataFrame:
    righe = []
    for cat, d in df[df["in_modello"]].groupby("categoria_spf"):
        O, E, a = d["n_incidenti"].to_numpy(float), d["E_i"].to_numpy(float), d["k_spf"].iloc[0]
        r = O - E
        pearson = float(np.sum(r ** 2 / (E + a * E ** 2)) / (len(d) - 1))
        dec = pd.qcut(d["E_i"], 10, labels=False, duplicates="drop")
        oe = d.groupby(dec).apply(lambda g: g["n_incidenti"].sum() / g["E_i"].sum())
        o = np.argsort(d["log_flusso"].to_numpy(), kind="stable")
        c = np.cumsum(r[o])
        s2 = np.cumsum(r[o] ** 2)
        fuori = float(np.mean(np.abs(c) > 2 * np.sqrt(s2 * (1 - s2 / s2[-1]))))
        p0_oss = float((O == 0).mean())
        p0_att = float(np.mean((1 + a * E) ** (-1 / a)))
        righe.append({"categoria": cat, "n_siti": len(d), "O_tot": int(O.sum()),
                      "E_tot": round(float(E.sum()), 1), "alpha": round(float(a), 3),
                      "pearson_df": round(pearson, 2), "P0_osservata": round(p0_oss, 3),
                      "P0_attesa": round(p0_att, 3), "CURE_flusso_fuori_bande": round(fuori, 3),
                      "OE_decili": " ".join(f"{v:.2f}" for v in oe.values)})
        log.info("  %-20s Pearson/df=%.2f  P(0) %.2f vs %.2f  CURE fuori=%.0f%%  O/E decili: %s",
                 cat, pearson, p0_oss, p0_att, 100 * fuori, righe[-1]["OE_decili"])
    return pd.DataFrame(righe)


def fasce_su_eccesso(pr: pd.DataFrame) -> pd.Series:
    """Monitoraggio = nessun eccesso EPDO; i siti con eccesso positivo sono
    divisi in quartili di ICP (bassa / media / alta / altissima).

    Sostituisce le fasce a percentili fissi di s05, che con molti siti a
    pari ICP (eccesso nullo) lasciavano vuote alcune fasce."""
    out = pd.Series("monitoraggio", index=pr.index, dtype=object)
    pos = pr["excess_EPDO_i"] > 0
    if pos.sum() >= 4:
        q = pd.qcut(pr.loc[pos, "ICP"].rank(method="first"), 4,
                    labels=["bassa", "media", "alta", "altissima"])
        out.loc[pos] = q.astype(str)
    return out


PREFISSI_PIAZZA = ("piazza", "piazzale", "piazzetta", "largo")
DIAMETRO_MAX_INCROCIO_M = 150.0
SOMMATE = ["n_incidenti", "n_mortali", "n_feriti", "n_pedoni", "n_solo_danni",
           "n_pedoni_mortali", "n_pedoni_feriti",
           "n_incidenti_storico", "n_fermate_tpl"]


def metriche_vulnerabili(d: pd.DataFrame, pesi: dict[str, float], fattore: float) -> pd.DataFrame:
    """Utenti vulnerabili (pedoni).

    - ``EPDO_pedoni``: incidenti con pedoni pesati per gravita' (stessi pesi
      EPDO: mortale, ferito, solo danni);
    - ``EPDO_vulnerabile``: EPDO del sito con gli incidenti con pedoni pesati
      ``fattore`` volte (EPDO + (fattore - 1) * EPDO_pedoni);
    - ``excess_EPDO_vulnerabile``: eccesso EB (incidenti) per il peso medio
      vulnerabile per incidente, come ``excess_EPDO_i`` con il peso EPDO."""
    d = d.copy()
    pm = d["n_pedoni_mortali"].fillna(0)
    pf = d["n_pedoni_feriti"].fillna(0)
    pd_ = (d["n_pedoni"].fillna(0) - pm - pf).clip(lower=0)
    d["EPDO_pedoni"] = pesi["mortale"] * pm + pesi["feriti"] * pf + pesi["solo_danni"] * pd_
    d["EPDO_vulnerabile"] = d["EPDO_i"] + (fattore - 1) * d["EPDO_pedoni"]
    n = d["n_incidenti"].astype(float)
    peso = np.where(n > 0, d["EPDO_vulnerabile"] / n.where(n > 0, 1), 0.0)
    d["excess_EPDO_vulnerabile"] = d["excess_i"].fillna(0) * peso
    return d


def gruppi_piazze(df: gpd.GeoDataFrame, raggio_m: float,
                  raggio_stesse_vie_m: float = 100.0) -> tuple[pd.Series, pd.Series]:
    """Nodi della stessa piazza (o largo) entro ``raggio_m`` l'uno dall'altro
    (legame singolo), uniti anche tra piazze diverse che condividono un nodo.
    Restituisce l'id del gruppo per i nodi con almeno un compagno, NaN per
    gli altri. Le grandi piazze e i piazzali (es. Piazzale 25 Marzo 1957 sulla
    Colombo) sono spezzati da OSM in piu' incroci: separati, i loro incidenti
    si dividono e nessun nodo emerge, anche se la piazza nel suo insieme e'
    un punto nero.

    Restituisce anche, per ogni nodo, l'incrocio a cui appartiene: i nodi
    delle stesse due vie entro ``raggio_stesse_vie_m`` sono lo stesso
    incrocio spezzato (carreggiate separate) e ne condividono il traffico."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pos = {i: k for k, i in enumerate(df.index)}
    righe, colonne = [], []
    membri = defaultdict(list)
    for i, t in zip(df.index, df["toponimi"]):
        for n in str(t).split(" | "):
            if n.split(" ")[0].lower() in PREFISSI_PIAZZA:
                membri[n].append(i)
    for nome, ids in membri.items():
        if len(ids) < 2:
            continue
        xy = np.c_[df.loc[ids].geometry.x, df.loc[ids].geometry.y]
        for a, b in cKDTree(xy).query_pairs(raggio_m):
            righe.append(pos[ids[a]])
            colonne.append(pos[ids[b]])
    # Incroci tra le stesse due vie spezzati in piu' nodi (carreggiate
    # separate, svincoli a raso): es. Prenestina / Togliatti, dove un nodo
    # prende gli incidenti e quello a 90 m il traffico e il semaforo.
    xy_all = np.c_[df.geometry.x, df.geometry.y]
    chiavi = [set(str(c).split("|")) for c in df["chiavi"]]
    r_inc, c_inc = [], []
    for a, b in cKDTree(xy_all).query_pairs(raggio_stesse_vie_m):
        if len(chiavi[a] & chiavi[b]) >= 2:
            r_inc.append(a)
            c_inc.append(b)
    n = len(df)
    g = coo_matrix((np.ones(len(righe + r_inc)), (righe + r_inc, colonne + c_inc)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    lab = pd.Series(lab, index=df.index)
    dim = lab.map(lab.value_counts())
    gi = coo_matrix((np.ones(len(r_inc)), (r_inc, c_inc)), shape=(n, n))
    _, lab_inc = connected_components(gi, directed=False)
    # Vie parallele che si incrociano piu' volte formano catene: un incrocio
    # e' diviso dove la distanza media tra i nodi supera DIAMETRO_MAX_INCROCIO_M.
    from scipy.cluster.hierarchy import fcluster, linkage
    lab_inc = pd.Series(lab_inc, index=df.index).astype(str)
    for u, idx in lab_inc.groupby(lab_inc).groups.items():
        if len(idx) > 2:
            xy = np.c_[df.loc[idx].geometry.x, df.loc[idx].geometry.y]
            sub = fcluster(linkage(xy, "average"), DIAMETRO_MAX_INCROCIO_M, "distance")
            lab_inc.loc[idx] = [f"{u}_{k}" for k in sub]
    return lab.where(dim > 1), lab_inc


def dividi_gruppi_ampi(df: gpd.GeoDataFrame, diametro_max_m: float) -> pd.Series:
    """Il legame singolo concatena piazze vicine in siti troppo ampi (fino a
    450 m). Ogni gruppo e' diviso con legame completo in sotto-siti di
    diametro <= ``diametro_max_m``, misurato tra i centri degli incroci: i
    nodi dello stesso incrocio (colonna ``incrocio``, stesse due vie) restano
    sempre insieme. I nodi rimasti soli tornano singoli."""
    from scipy.cluster.hierarchy import fcluster, linkage
    out = pd.Series(np.nan, index=df.index)
    nuovo = 0
    for _, g in df[df["gruppo_piazza"].notna()].groupby("gruppo_piazza"):
        cx = g.geometry.x.groupby(g["incrocio"]).mean()
        cy = g.geometry.y.groupby(g["incrocio"]).mean()
        centri = pd.Series(list(zip(cx, cy)), index=cx.index)
        xy = np.c_[cx.to_numpy(), cy.to_numpy()]
        lab_u = (fcluster(linkage(xy, "complete"), diametro_max_m, "distance")
                 if len(xy) > 1 else np.array([1]))
        lab = g["incrocio"].map(dict(zip(centri.index, lab_u)))
        for l in np.unique(lab_u):
            idx = g.index[lab == l]
            if len(idx) > 1:
                out.loc[idx] = nuovo
                nuovo += 1
    return out


def aggrega_piazze(df: gpd.GeoDataFrame, raggio_m: float,
                   raggio_stesse_vie_m: float = 100.0, diametro_max_m: float = 80.0) -> gpd.GeoDataFrame:
    """Un sito per piazza o per incrocio spezzato in piu' nodi. Osservati
    sommati; atteso = somma, sugli incroci distinti del sito, dell'atteso
    del nodo principale di ciascun incrocio (i nodi dello stesso incrocio
    hanno lo stesso traffico: sommarli lo conterebbe due volte); alpha dalla
    varianza della somma (sum alpha E^2 / (sum E)^2); attributi descrittivi
    dal nodo con piu' incidenti attesi. I nodi con 1-2 bracci (fuori dai
    modelli) entrano solo se uniti ad altri nodi: es. Prenestina / Togliatti,
    dove il nodo con il semaforo e il traffico ha 2 bracci nel conteggio OSM.
    I nodi isolati restano siti a se'. Colonne aggiunte: ``n_nodi``, ``id_nodi``."""
    df = df.copy()
    df["gruppo_piazza"], df["incrocio"] = gruppi_piazze(df, raggio_m, raggio_stesse_vie_m)
    df["gruppo_piazza"] = dividi_gruppi_ampi(df, diametro_max_m)
    singoli = df[df["gruppo_piazza"].isna() & df["in_modello"].astype(bool)].copy()
    singoli["n_nodi"] = 1
    singoli["id_nodi"] = singoli["id_int"].astype(str)
    righe = []
    nuovo_id = int(df["id_int"].max()) + 1
    for _, g in df[df["gruppo_piazza"].notna()].groupby("gruppo_piazza"):
        princ = g.loc[g["E_i"].idxmax()].copy()
        for c in SOMMATE:
            if c in g:
                princ[c] = g[c].sum()
        rapp = g.loc[g.groupby("incrocio")["E_i"].idxmax()]
        E = rapp["E_i"].to_numpy(float)
        princ["E_i"] = E.sum()
        princ["k_spf"] = float(np.sum(rapp["k_spf"].to_numpy(float) * E ** 2) / E.sum() ** 2)
        princ["n_incroci"] = len(rapp)
        nomi = sorted({n for t in g["toponimi"] for n in str(t).split(" | ")})
        princ["toponimi"] = " | ".join(nomi)
        princ["chiavi"] = "|".join(sorted({k for t in g["chiavi"] for k in str(t).split("|")}))
        princ["semaforizzata"] = bool(g["semaforizzata"].any())
        princ["n_semafori"] = int(g["n_semafori"].sum())
        princ["rotatoria"] = float(g["rotatoria"].max())
        princ["geometry"] = g.geometry.union_all().centroid
        princ["n_nodi"] = len(g)
        princ["id_nodi"] = "|".join(str(i) for i in g["id_int"])
        princ["id_int"] = nuovo_id
        nuovo_id += 1
        righe.append(princ)
    agg = gpd.GeoDataFrame(righe, geometry="geometry", crs=df.crs)
    singoli["n_incroci"] = 1
    out = pd.concat([singoli, agg], ignore_index=True).drop(columns=["gruppo_piazza", "incrocio"])
    return gpd.GeoDataFrame(out, geometry="geometry", crs=df.crs)


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    inter = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"])
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    periodo, inizio, fine = date_periodo(config, inc["data"].max())
    inc = inc[inc["data"].between(inizio, fine)]
    n_anni = ((fine - inizio).days + 1) / 365.25
    log.info("Periodo di analisi: %s", periodo)
    log.info("Periodo %s -> %s (%.2f anni)", inizio.date(), fine.date(), n_anni)

    df = prepara_dataset(inter, inc, n_anni, config)
    log.info("Intersezioni: %d (nei modelli %d); incidenti assegnati: %d (nei modelli %d)",
             len(df), int(df["in_modello"].sum()), int(df["n_incidenti"].sum()),
             int(df.loc[df["in_modello"], "n_incidenti"].sum()))
    log.info("Categorie: %s", df[df["in_modello"]]["categoria_spf"].value_counts().to_dict())

    log.info("=== Calibrazione SPF ===")
    modelli = calibra(df)
    df = predici(df, modelli)
    log.info("=== Diagnostica ===")
    diag = diagnostica(df)

    df = arricchisci_con_eb_epdo(df, config["epdo"]["pesi"], config["epdo"]["costi_sociali_eur"])
    # Costo sociale dell'eccesso riportato all'anno (periodo di n_anni).
    df["costo_sociale_eccesso_eur_anno"] = df["costo_sociale_eccesso_eur"] / n_anni
    sub = df[df["in_modello"]]
    log.info("EB: O=%d E=%.1f EB=%.1f | siti con eccesso positivo: %d | excess_EPDO p99=%.1f max=%.1f",
             int(sub["n_incidenti"].sum()), sub["E_i"].sum(), sub["EB_i"].sum(),
             int((sub["excess_i"] > 0).sum()), sub["excess_EPDO_i"].quantile(.99),
             sub["excess_EPDO_i"].max())

    ic = config["indice_composito"]
    df["D"] = 0.0

    def priorita(d: pd.DataFrame) -> pd.DataFrame:
        p = assembla_priorita(d, "intersezione", ic["pesi"],
                              config["classificazione"]["soglie_percentili"],
                              float(ic["percentile_min"]), float(ic["percentile_max"]))
        p["fascia_priorita"] = fasce_su_eccesso(p)
        p = p.rename(columns={"categoria_spf": "spf_categoria", "semaforizzata": "is_semaforizzata"})
        p["toponimo"] = p["toponimi"].str.replace(" | ", " / ", regex=False)
        p["id_nodo"] = p["id_int"]
        return p

    # Layer "intersezioni": un record per nodo (calibrazione, i04).
    fattore_ped = float(config.get("vulnerabili", {}).get("fattore_pedoni", 5))
    pr = metriche_vulnerabili(priorita(df[df["in_modello"]]), config["epdo"]["pesi"], fattore_ped)
    log.info("Priorita' per nodo: %s", riassumi_priorita(pr))
    # Layer "siti": nodi della stessa piazza uniti (lista, dashboard, i05).
    raggio = float(cfg.get("raggio_piazza_m", 150))
    siti = aggrega_piazze(gpd.GeoDataFrame(df[~df["altri_enti"].astype(bool)], geometry="geometry", crs=inter.crs),
                          raggio, float(cfg.get("raggio_stesse_vie_m", 100)),
                          float(cfg.get("diametro_max_sito_m", 80)))
    siti = arricchisci_con_eb_epdo(siti, config["epdo"]["pesi"], config["epdo"]["costi_sociali_eur"])
    siti["costo_sociale_eccesso_eur_anno"] = siti["costo_sociale_eccesso_eur"] / n_anni
    siti = metriche_vulnerabili(priorita(siti), config["epdo"]["pesi"], fattore_ped)
    piazze = siti[siti["n_nodi"] > 1]
    log.info("Nodi uniti (piazze, stesse vie): %d siti da %d nodi (entro %.0f m); siti totali %d. Primi 200: %d piazze",
             len(piazze), int(piazze["n_nodi"].sum()), raggio, len(siti),
             int((siti.nlargest(200, "ICP")["n_nodi"] > 1).sum()))
    out = con_periodo(RADICE_PROGETTO / cfg["paths"]["priorita"], periodo)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    gpd.GeoDataFrame(pr, geometry="geometry", crs=inter.crs).to_file(
        out, driver="GPKG", layer="intersezioni")
    gpd.GeoDataFrame(siti, geometry="geometry", crs=inter.crs).to_file(
        out, driver="GPKG", layer="siti")
    with open(con_periodo(RADICE_PROGETTO / cfg["paths"]["spf"], periodo), "wb") as fh:
        pickle.dump({c: {k: v for k, v in m.items() if k != "predetti"} for c, m in modelli.items()}, fh)
    rep = con_periodo(RADICE_PROGETTO / "reports" / "diagnostica_spf_intersezioni.csv", periodo)
    diag.to_csv(rep, index=False)
    log.info("Salvati %s, %s", out, rep)


if __name__ == "__main__":
    main(carica_config())
