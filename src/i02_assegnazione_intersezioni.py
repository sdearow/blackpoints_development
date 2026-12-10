"""Step i02 - Ricollocazione e assegnazione degli incidenti alle intersezioni.

Usa solo gli incidenti registrati "all'intersezione" con via1 e via2. La
posizione non viene presa dalle coordinate (sbagliate per gran parte del
2014 - ott 2025) ma ricostruita dai nomi delle vie sulla rete OSM
(:mod:`src.utils.incroci`). Regole, validate sugli incidenti del periodo con
coordinate affidabili (entro 50 m dalla loro posizione):

- incrocio trovato con nome esatto o differenze evidenti (Via/Viale,
  preposizioni, ordine delle parole, nomi troncati), unico: accettato (98%);
- vie che si toccano solo per vicinanza (< 30 m): accettato (100%);
- vie che non si toccano ma passano entro ``raggio_vicinanza_m``: punto di
  massimo avvicinamento (80%);
- nucleo stabile: tra le posizioni affidabili della coppia di vie (incidenti
  2005-2013 e dal ``data_inizio_coordinate_affidabili``), il gruppo piu'
  numeroso entro ``raggio_nucleo_m``; se ha almeno
  ``min_incidenti_affidabili`` incidenti e almeno ``quota_nucleo_min`` di
  quelli affidabili, la sua mediana e' la posizione dell'incrocio e prevale
  sul calcolo (scioglie anche i casi con piu' incroci tra le stesse vie);
- piu' incroci possibili tra le stesse vie: si sceglie quello vicino alle
  coordinate solo se l'incidente e' del periodo affidabile;
- altrimenti l'incidente resta ``da_verificare`` (vedi
  reports/verifica_incroci_complessi.xlsx) e non entra nell'analisi.

Le correzioni manuali (``correzioni_manuali``, CSV con colonne via1, via2,
lat, lon oppure escludi=si) prevalgono sulla ricollocazione; le correzioni
del singolo incidente fatte dalla dashboard (``correzioni_incidenti``, vedi
src/correzioni.py) prevalgono su tutto.

Il punto ricollocato viene assegnato all'intersezione OSM (step i01) che
contiene entrambe le vie entro ``raggio_assegnazione_nomi_m``, altrimenti alla
piu' vicina entro
``raggio_assegnazione_m``.

Output: ``data/interim/incidenti_intersezioni.parquet``.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.ops import nearest_points

from src.config import RADICE_PROGETTO, carica_config
from src.i01_intersezioni_osm import carica_osm
from src.utils.incroci import IndiceIncroci, chiave

log = logging.getLogger("i02_assegnazione_intersezioni")

EVIDENTI = {"nome", "denominazione", "parole", "compatto", "suffisso", "simile"}


def _coppia(v1: pd.Series, v2: pd.Series):
    """Coppia di vie non ordinata (A x B == B x A), sui nomi normalizzati:
    "Piazza Pio XI" e "Piazza Pio Xi" sono la stessa via, cosi' i loro
    incidenti e le loro posizioni affidabili si sommano."""
    a = v1.map(chiave).fillna("")
    b = v2.map(chiave).fillna("")
    scambia = a > b
    return np.where(scambia, b, a), np.where(scambia, a, b)


def calcola_incroci(inc: pd.DataFrame, idx: IndiceIncroci,
                    raggio_vicinanza: float) -> pd.DataFrame:
    """Per ogni coppia di vie: livello, incroci candidati, distanza tra le vie."""
    coppie = inc.groupby(["va", "vb"]).size().rename("n").reset_index()
    livelli, candidati, dist_vie, punto_vic = [], [], [], []
    for va, vb in zip(coppie["va"], coppie["vb"]):
        pts, lv = idx.incroci(va, vb)
        d, pv = np.nan, None
        if lv == "non_si_incrociano":
            c1, _ = idx.risolvi_nome(va)
            c2, _ = idx.risolvi_nome(vb)
            u1, u2 = idx._unione(c1), idx._unione(c2)
            d = u1.distance(u2)
            if d <= raggio_vicinanza:
                p1, p2 = nearest_points(u1, u2)
                pv = ((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
        livelli.append(lv)
        candidati.append(pts)
        dist_vie.append(d)
        punto_vic.append(pv)
    coppie["livello"] = livelli
    coppie["candidati"] = candidati
    coppie["dist_vie_m"] = dist_vie
    coppie["punto_vicinanza"] = punto_vic
    return coppie


def _nucleo(xy: np.ndarray, raggio: float) -> np.ndarray:
    """Indici del gruppo piu' numeroso di punti entro ``raggio`` da un punto."""
    vicini = cKDTree(xy).query_ball_point(xy, raggio)
    return np.asarray(vicini[int(np.argmax([len(v) for v in vicini]))])


def posizione_nucleo_stabile(punti: pd.DataFrame, min_n: int, raggio: float,
                             quota_min: float) -> pd.DataFrame:
    """Posizione dell'incrocio dal nucleo stabile delle posizioni affidabili.

    ``punti``: va, vb, x, y degli incidenti con coordinate affidabili.
    Restituisce, per le coppie con un nucleo valido: xa, ya (mediana del
    nucleo), n_aff, n_nucleo.
    """
    righe = {}
    for (va, vb), g in punti.groupby(["va", "vb"]):
        if len(g) < min_n:
            continue
        xy = g[["x", "y"]].to_numpy(float)
        nucleo = _nucleo(xy, raggio)
        if len(nucleo) >= min_n and len(nucleo) / len(xy) >= quota_min:
            c = np.median(xy[nucleo], axis=0)
            righe[(va, vb)] = {"xa": c[0], "ya": c[1], "n_aff": len(xy),
                               "n_nucleo": len(nucleo)}
    out = pd.DataFrame.from_dict(righe, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["va", "vb"])
    return out


def nuclei_sulle_vie(nuclei: pd.DataFrame, idx: IndiceIncroci, dist_max: float) -> pd.DataFrame:
    """Tiene i nuclei entro ``dist_max`` da entrambe le vie dichiarate.

    Anche nei periodi affidabili il vecchio geocodificatore usava a volte un
    punto di riferimento fisso, ripetuto per decine di incidenti (es. 45
    incidenti "Via Tuscolana / Via Rocca di Papa" del 2005-2013 sulla stessa
    coordinata, a 15 km dall'incrocio e lontana da ogni strada). Un nucleo
    lontano dalle due vie non e' una posizione reale."""
    tieni = []
    for va, vb in nuclei.index:
        c1, _ = idx.risolvi_nome(va)
        c2, _ = idx.risolvi_nome(vb)
        if not c1 or not c2:
            tieni.append(False)
            continue
        p = gpd.points_from_xy([nuclei.at[(va, vb), "xa"]], [nuclei.at[(va, vb), "ya"]])[0]
        tieni.append(idx._unione(c1).distance(p) <= dist_max
                     and idx._unione(c2).distance(p) <= dist_max)
    tieni = np.array(tieni, dtype=bool)
    log.info("Nuclei stabili scartati perche' lontani dalle vie dichiarate: %d su %d",
             int((~tieni).sum()), len(tieni))
    return nuclei[tieni]


def confronta_periodi(punti: pd.DataFrame, min_n: int, raggio: float,
                      quota_min: float) -> None:
    """Coerenza tra il nucleo 2005-2013 e quello recente, dove ci sono entrambi."""
    a = posizione_nucleo_stabile(punti[punti["periodo"] == "storico"], min_n, raggio, quota_min)
    b = posizione_nucleo_stabile(punti[punti["periodo"] == "recente"], min_n, raggio, quota_min)
    comuni = a.index.intersection(b.index)
    if len(comuni):
        d = np.hypot(a.loc[comuni, "xa"] - b.loc[comuni, "xa"],
                     a.loc[comuni, "ya"] - b.loc[comuni, "ya"])
        log.info("Nucleo 2005-2013 vs recente su %d incroci: distanza mediana %.0f m, "
                 "entro 30 m %.0f%%, entro 50 m %.0f%%", len(comuni), d.median(),
                 100 * (d <= 30).mean(), 100 * (d <= 50).mean())


def ricolloca(inc: pd.DataFrame, coppie: pd.DataFrame, affidabili: pd.DataFrame) -> pd.DataFrame:
    inc = inc.join(coppie.set_index(["va", "vb"])[
        ["livello", "candidati", "dist_vie_m", "punto_vicinanza"]], on=["va", "vb"])
    inc = inc.join(affidabili[["xa", "ya"]], on=["va", "vb"])
    xs, ys, metodi = [], [], []
    for r in inc.itertuples():
        x = y = np.nan
        metodo = "da_verificare"
        n_cand = len(r.candidati) if isinstance(r.candidati, list) else 0
        if np.isfinite(r.xa):
            x, y, metodo = r.xa, r.ya, "nucleo_stabile"
        elif r.livello in EVIDENTI and n_cand == 1:
            (x, y), metodo = r.candidati[0], "incrocio_nomi"
        elif r.livello == "vicinanza" and n_cand == 1:
            (x, y), metodo = r.candidati[0], "vicinanza"
        elif r.livello == "non_si_incrociano" and r.punto_vicinanza is not None:
            (x, y), metodo = r.punto_vicinanza, "avvicinamento_vie"
        elif r.livello in EVIDENTI and n_cand > 1 and r.coord_affidabili and np.isfinite(r.x):
            arr = np.array(r.candidati)
            d = np.hypot(arr[:, 0] - r.x, arr[:, 1] - r.y)
            if d.min() <= 50:
                (x, y), metodo = arr[int(np.argmin(d))], "incrocio_nomi_scelto"
        elif r.livello in ("via1_assente", "via2_assente"):
            metodo = "via_assente"
        xs.append(x)
        ys.append(y)
        metodi.append(metodo)
    inc["x_ric"] = xs
    inc["y_ric"] = ys
    inc["metodo"] = metodi
    return inc


def applica_correzioni(inc: pd.DataFrame, percorso, crs: str) -> pd.DataFrame:
    if not percorso.exists():
        return inc
    cor = pd.read_csv(percorso, dtype=str)
    cor["va"], cor["vb"] = _coppia(cor["via1"], cor["via2"])
    escludi = cor.get("escludi", pd.Series("", index=cor.index)).fillna("").str.lower().isin(["si", "sì", "1", "true"])
    pos = cor[~escludi & cor["lat"].notna() & cor["lon"].notna()].copy()
    pts = gpd.GeoSeries(gpd.points_from_xy(pos["lon"].astype(float), pos["lat"].astype(float)),
                        crs="EPSG:4326").to_crs(crs)
    pos["xc"], pos["yc"] = pts.x.to_numpy(), pts.y.to_numpy()
    mappa = pos.set_index(["va", "vb"])[["xc", "yc"]]
    j = inc.join(mappa, on=["va", "vb"])
    m = j["xc"].notna()
    inc.loc[m, ["x_ric", "y_ric"]] = j.loc[m, ["xc", "yc"]].to_numpy()
    inc.loc[m, "metodo"] = "correzione_manuale"
    esc = set(zip(cor.loc[escludi, "va"], cor.loc[escludi, "vb"]))
    m_esc = [(a, b) in esc for a, b in zip(inc["va"], inc["vb"])]
    inc.loc[m_esc, ["x_ric", "y_ric"]] = np.nan
    inc.loc[m_esc, "metodo"] = "escluso_manuale"
    log.info("Correzioni manuali: %d incidenti ricollocati, %d esclusi", int(m.sum()), int(sum(m_esc)))
    return inc


METODI_POSIZIONE_AFFIDABILE = {"nucleo_stabile", "correzione_manuale"}


def applica_correzioni_incidenti(inc: pd.DataFrame, config: dict[str, Any], crs: str) -> pd.DataFrame:
    """Correzioni del singolo incidente fatte dalla dashboard (src/correzioni.py):
    prevalgono su tutto il resto."""
    from src import correzioni
    cor = correzioni.leggi(correzioni.percorso(config, RADICE_PROGETTO))
    if cor.empty:
        return inc
    cor = correzioni.in_metrico(cor, crs).set_index("id_incidente")
    sp = inc["id_incidente"].map(cor["xc"]).notna()
    inc.loc[sp, "x_ric"] = inc.loc[sp, "id_incidente"].map(cor["xc"]).to_numpy()
    inc.loc[sp, "y_ric"] = inc.loc[sp, "id_incidente"].map(cor["yc"]).to_numpy()
    inc.loc[sp, "metodo"] = "spostamento_manuale"
    esc = inc["id_incidente"].map(cor["escludi"]).fillna(False).astype(bool)
    inc.loc[esc, ["x_ric", "y_ric"]] = np.nan
    inc.loc[esc, "metodo"] = "escluso_manuale"
    log.info("Correzioni dalla dashboard: %d incidenti spostati, %d esclusi", int(sp.sum()), int(esc.sum()))
    return inc


def assegna(inc: pd.DataFrame, inter: gpd.GeoDataFrame, idx: IndiceIncroci,
            raggio: float, raggio_nomi: float, raggio_affidabile: float) -> pd.DataFrame:
    """Intersezione che contiene entrambe le vie entro ``raggio_nomi`` (largo:
    nelle grandi piazze il centro dell'intersezione dista dal punto degli
    incidenti anche 100 m), altrimenti la piu' vicina entro ``raggio``, o
    entro ``raggio_affidabile`` se la posizione viene da un nucleo stabile o
    da una correzione manuale (es. Piazzale Numa Pompilio / Terme di
    Caracalla: gli incidenti affidabili cadono sul nodo Terme di Caracalla /
    Largo Cavalieri di Colombo, che OSM nomina diversamente)."""
    xy = np.c_[inter.geometry.x, inter.geometry.y]
    albero = cKDTree(xy)
    chiavi_int = [set(c.split("|")) for c in inter["chiavi"]]
    ids = inter["id_int"].to_numpy()
    id_out, d_out = [], []
    for r in inc.itertuples():
        if not np.isfinite(r.x_ric):
            id_out.append(pd.NA)
            d_out.append(np.nan)
            continue
        if r.metodo == "spostamento_manuale":
            # Spostato a mano: conta il punto scelto, non i nomi delle vie.
            d, j = albero.query((r.x_ric, r.y_ric))
            ok = d <= raggio
            id_out.append(ids[j] if ok else pd.NA)
            d_out.append(float(d) if ok else np.nan)
            continue
        c1, _ = idx.risolvi_nome(r.via1)
        c2, _ = idx.risolvi_nome(r.via2)
        scelto = None
        for j in albero.query_ball_point((r.x_ric, r.y_ric), raggio_nomi):
            if chiavi_int[j] & c1 and chiavi_int[j] & c2:
                d = float(np.hypot(*(xy[j] - (r.x_ric, r.y_ric))))
                if scelto is None or d < scelto[1]:
                    scelto = (j, d)
        if scelto is None:
            d, j = albero.query((r.x_ric, r.y_ric))
            limite = raggio_affidabile if r.metodo in METODI_POSIZIONE_AFFIDABILE else raggio
            if d <= limite:
                scelto = (j, float(d))
        id_out.append(ids[scelto[0]] if scelto else pd.NA)
        d_out.append(scelto[1] if scelto else np.nan)
    inc["id_int"] = pd.array(id_out, dtype="Int64")
    inc["dist_intersezione_m"] = d_out
    return inc


def crea_intersezioni_da_dati(inc: pd.DataFrame, inter: gpd.GeoDataFrame,
                              osm: gpd.GeoDataFrame, config: dict[str, Any]) -> gpd.GeoDataFrame:
    """Intersezioni mancanti in OSM, dove si concentrano incidenti affidabili.

    Coppie di vie con posizione affidabile (nucleo stabile o correzione
    manuale) ma nessuna intersezione OSM entro il raggio di assegnazione
    (buchi della rete, es. Via Tuscolana / Via Rocca di Papa): si crea
    un'intersezione nella posizione mediana, con gli stessi attributi di
    quelle OSM (bracci, semaforo, flusso). Le nuove intersezioni esistono
    solo perche' hanno incidenti: sono poche e marcate ``origine =
    dati_incidenti``.
    """
    from src.i01_intersezioni_osm import RANGO_CLASSE, calcola_attributi

    cfg = config["intersezioni"]
    cand = inc[(inc["esito"] == "nessuna_intersezione_vicina")
               & inc["metodo"].isin(METODI_POSIZIONE_AFFIDABILE)]
    if cand.empty:
        return inter.assign(origine=inter.get("origine", "osm"))
    pos = cand.groupby(["va", "vb"]).agg(
        x=("x_ric", "median"), y=("y_ric", "median"),
        nome1=("via1", lambda s: s.mode().iloc[0]), nome2=("via2", lambda s: s.mode().iloc[0]),
    ).reset_index()
    nome_rango = {v: k for k, v in RANGO_CLASSE.items()}
    # Classe di ciascuna via nel suo insieme (Via Tuscolana = principale).
    rango_via = osm.groupby("chiave")["rango"].max()
    righe = []
    for r in pos.itertuples():
        ranghi = [int(rango_via.get(k, RANGO_CLASSE["locale"])) for k in (r.va, r.vb)]
        rmax, rmin = max(ranghi), min(ranghi)
        righe.append({"chiavi": "|".join(sorted({r.va, r.vb})),
                      "toponimi": " | ".join(sorted({r.nome1, r.nome2})),
                      "n_vie": 2, "rango_max": rmax, "rango_min": rmin,
                      "classe_max": nome_rango[rmax], "classe_min": nome_rango[rmin],
                      "x": r.x, "y": r.y})
    nuove = gpd.GeoDataFrame(pd.DataFrame(righe), crs=inter.crs,
                             geometry=gpd.points_from_xy([r["x"] for r in righe],
                                                         [r["y"] for r in righe]))
    nuove = nuove.drop(columns=["x", "y"])
    nuove.insert(0, "id_int", np.arange(len(nuove)) + int(inter["id_int"].max()) + 1)
    nuove["origine"] = "dati_incidenti"
    base = inter.assign(origine=inter["origine"] if "origine" in inter else "osm")
    tutte = pd.concat([base, nuove], ignore_index=True)
    tutte = gpd.GeoDataFrame(tutte, geometry="geometry", crs=inter.crs)
    # Attributi ricalcolati su tutte: l'imputazione del flusso usa le
    # mediane per classe di strada dell'insieme completo.
    tutte = calcola_attributi(tutte, osm, config)
    log.info("Intersezioni create dai dati (buchi della rete OSM): %d", len(nuove))
    return tutte


def escludi_altri_enti(inc: pd.DataFrame, osm: gpd.GeoDataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Incidenti non assegnati su GRA, autostrade, svincoli e complanari:
    strade di altri enti, fuori dall'analisi come i segmenti (s03). Le
    consolari (nomi che iniziano con "via") restano: dentro il GRA sono di
    Roma Capitale."""
    from src.i01_intersezioni_osm import vie_altri_enti

    chiavi, _ = vie_altri_enti(
        osm, RADICE_PROGETTO / config["paths"]["raw"]["strade_extraurbane_altri_enti"],
        config["crs"]["metrico"])
    autostrade = {k for k in chiavi if not k.startswith("via ")}
    m = (inc["esito"] != "assegnato") & (inc["va"].isin(autostrade) | inc["vb"].isin(autostrade))
    inc.loc[m, "esito"] = "escluso_altri_enti"
    log.info("Incidenti non assegnati su GRA/autostrade esclusi: %d", int(m.sum()))
    return inc


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    crs = config["crs"]["metrico"]

    tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["incidenti"])
    inc = tutti[tutti["all_intersezione"]].copy()
    inc["va"], inc["vb"] = _coppia(inc["via1"], inc["via2"])
    inc["coord_affidabili"] = inc["data"] >= pd.Timestamp(cfg["data_inizio_coordinate_affidabili"])
    log.info("Incidenti all'intersezione con via1/via2: %d su %d", len(inc), len(tutti))

    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], crs)
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)
    coppie = calcola_incroci(inc, idx, float(cfg["raggio_vicinanza_m"]))
    rif = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["riferimento_posizioni"])
    rif["va"], rif["vb"] = _coppia(rif["via1"], rif["via2"])
    punti = pd.concat([
        rif.assign(periodo="storico")[["va", "vb", "x", "y", "periodo"]],
        inc[inc["coord_affidabili"] & inc["x"].notna()].assign(periodo="recente")[
            ["va", "vb", "x", "y", "periodo"]],
    ], ignore_index=True)
    par = (int(cfg["min_incidenti_affidabili"]), float(cfg["raggio_nucleo_m"]),
           float(cfg["quota_nucleo_min"]))
    confronta_periodi(punti, *par)
    affidabili = posizione_nucleo_stabile(punti, *par)
    affidabili = nuclei_sulle_vie(affidabili, idx, float(cfg["distanza_nucleo_vie_m"]))
    log.info("Coppie di vie: %d; con nucleo stabile di posizioni affidabili: %d "
             "(punti di riferimento: %d dal 2005-2013, %d recenti)", len(coppie),
             len(affidabili), int((punti["periodo"] == "storico").sum()),
             int((punti["periodo"] == "recente").sum()))

    inc = ricolloca(inc, coppie, affidabili)
    inc = applica_correzioni(inc, RADICE_PROGETTO / cfg["correzioni_manuali"], crs)
    inc = applica_correzioni_incidenti(inc, config, crs)

    inter = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni"])
    inc = assegna(inc, inter, idx, float(cfg["raggio_assegnazione_m"]),
                  float(cfg["raggio_assegnazione_nomi_m"]),
                  float(cfg["raggio_assegnazione_affidabile_m"]))
    inc["esito"] = np.where(inc["id_int"].notna(), "assegnato",
                            np.where(inc["x_ric"].notna(), "nessuna_intersezione_vicina",
                                     "non_ricollocato"))
    inc = escludi_altri_enti(inc, osm, config)

    # Buchi della rete OSM: intersezioni create dove si concentrano gli
    # incidenti affidabili, poi seconda assegnazione su tutte.
    inter = crea_intersezioni_da_dati(inc, inter, osm, config)
    da_rifare = inc["esito"] == "nessuna_intersezione_vicina"
    if da_rifare.any():
        sub = assegna(inc.loc[da_rifare].copy(), inter, idx, float(cfg["raggio_assegnazione_m"]),
                      float(cfg["raggio_assegnazione_nomi_m"]),
                      float(cfg["raggio_assegnazione_affidabile_m"]))
        inc.loc[da_rifare, "id_int"] = sub["id_int"].to_numpy()
        inc.loc[da_rifare, "dist_intersezione_m"] = sub["dist_intersezione_m"].to_numpy()
        inc.loc[da_rifare & inc["id_int"].notna(), "esito"] = "assegnato"
    out_int = RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"]
    if out_int.exists():
        out_int.unlink()
    inter.to_file(out_int, driver="GPKG", layer="intersezioni")

    tot = len(inc)
    log.info("Metodo di ricollocazione: %s",
             {k: f"{v} ({100 * v / tot:.1f}%)" for k, v in inc["metodo"].value_counts().items()})
    log.info("Esito: %s",
             {k: f"{v} ({100 * v / tot:.1f}%)" for k, v in inc["esito"].value_counts().items()})
    log.info("Assegnati per anno (%%): %s",
             (100 * inc.groupby("anno")["esito"].apply(lambda s: (s == "assegnato").mean())).round(1).to_dict())
    agg = inc[inc["esito"] == "assegnato"]
    log.info("Intersezioni con almeno un incidente: %d su %d", agg["id_int"].nunique(), len(inter))

    out = RADICE_PROGETTO / cfg["paths"]["assegnati"]
    inc.drop(columns=["candidati", "punto_vicinanza"]).to_parquet(out, index=False)
    log.info("Salvato %s", out)
    esporta_da_verificare(inc, crs, RADICE_PROGETTO / "reports" / "verifica_incroci_complessi.xlsx")


PROBLEMI = {
    "da_verificare": "le due vie si incrociano in piu' punti e i dati affidabili non indicano quale: scegli la mappa giusta",
    "via_assente": "una delle due vie non esiste nella rete OSM: scrivi il nome corretto o 'non esiste'",
    "non_si_incrociano": "le due vie nella rete non si toccano: indica dove si incrociano o 'dato errato'",
    "nessuna_intersezione_vicina": "posizione trovata, ma lontana da ogni intersezione: controlla la mappa",
}


def esporta_da_verificare(inc: pd.DataFrame, crs: str, percorso, n_max: int = 300) -> None:
    """Excel con le coppie di vie non risolte, ordinate per numero di
    incidenti. Le risposte vanno riportate in ``correzioni_manuali``."""
    from openpyxl import load_workbook
    from pyproj import Transformer

    aperti = inc[inc["esito"] != "assegnato"].copy()
    if aperti.empty:
        return
    aperti["problema"] = np.where(
        aperti["esito"] == "nessuna_intersezione_vicina", "nessuna_intersezione_vicina",
        np.where(aperti["livello"] == "non_si_incrociano", "non_si_incrociano",
                 np.where(aperti["metodo"] == "via_assente", "via_assente", "da_verificare")))
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def link(x, y):
        lo, la = tr.transform(x, y)
        return f"https://www.google.com/maps?q={la:.6f},{lo:.6f}"

    righe = []
    for (va, vb), g in aperti.groupby(["va", "vb"]):
        r = g.iloc[0]
        punti = (list(r["candidati"]) if isinstance(r["candidati"], list) and r["candidati"]
                 else [r["punto_vicinanza"]] if isinstance(r["punto_vicinanza"], tuple)
                 else [(r["x_ric"], r["y_ric"])] if np.isfinite(r["x_ric"]) else [])
        mappe = [link(x, y) for x, y in punti[:3]]
        righe.append({
            "via1": g["via1"].mode().iloc[0], "via2": g["via2"].mode().iloc[0],
            "n_incidenti": len(g), "problema": PROBLEMI[r["problema"]],
            "distanza tra le vie (m)": round(r["dist_vie_m"]) if np.isfinite(r["dist_vie_m"]) else "",
            "mappa 1": mappe[0] if len(mappe) > 0 else "",
            "mappa 2": mappe[1] if len(mappe) > 1 else "",
            "mappa 3": mappe[2] if len(mappe) > 2 else "",
            "risposta (es. 'mappa 2', 'Via X', 'non esiste')": "",
        })
    df = pd.DataFrame(righe).sort_values("n_incidenti", ascending=False)
    leggimi = pd.DataFrame({"Contenuto": [
        f"Incidenti all'intersezione 2019-2026: {len(inc)}; assegnati in automatico: "
        f"{int((inc['esito'] == 'assegnato').sum())} ({100 * (inc['esito'] == 'assegnato').mean():.1f}%).",
        f"Non risolti: {len(aperti)} incidenti in {len(df)} coppie di vie. Qui le prime {min(n_max, len(df))}, "
        "ordinate per numero di incidenti: bastano le prime righe.",
        "Per ogni riga apri le mappe e scrivi nell'ultima colonna la risposta. "
        "Gli incroci non risolti restano fuori dall'analisi.",
        "Le coordinate imprecise (2014 - ott 2025) non servono a scegliere tra piu' incroci: "
        "provato, indovinano il 48% delle volte.",
    ]})
    percorso.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(percorso) as w:
        leggimi.to_excel(w, sheet_name="LEGGIMI", index=False)
        df.head(n_max).to_excel(w, sheet_name="incroci_da_verificare", index=False)
    wb = load_workbook(percorso)
    s = wb["incroci_da_verificare"]
    for col, larg in zip("ABCDEFGHI", (32, 32, 11, 70, 12, 11, 11, 11, 40)):
        s.column_dimensions[col].width = larg
    for col in "FGH":
        for c in s[col][1:]:
            if c.value:
                c.hyperlink, c.value, c.style = c.value, "apri", "Hyperlink"
    s.freeze_panes = "A2"
    wb["LEGGIMI"].column_dimensions["A"].width = 150
    wb.save(percorso)
    log.info("Da verificare: %d coppie (%d incidenti) -> %s", len(df), len(aperti), percorso)


if __name__ == "__main__":
    main(carica_config())
