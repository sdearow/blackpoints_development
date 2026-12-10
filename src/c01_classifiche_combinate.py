"""Step c01 - Classifiche dei black spot per la dashboard (intersezioni e tratti).

Mette insieme i siti delle intersezioni (i03/i05) e gli ambiti lungo la via
(t01/t02). Gli incidenti non si contano due volte: gli ambiti usano solo
incidenti non assegnati alle intersezioni.

Due viste:

- ``I``: solo intersezioni;
- ``IS``: intersezioni + tratti di strada.

Per ogni vista si prendono i ``N_POOL`` siti con piu' incidenti e tra questi
si ordina per uno dei quattro criteri:

1. ``eccesso``: eccesso EPDO (atteso dalla SPF delle intersezioni o dei
   segmenti);
2. ``incidenti``: numero di incidenti;
3. ``vulnerabili``: priorita' agli utenti vulnerabili, eccesso EPDO con gli
   incidenti con pedoni pesati ``vulnerabili.fattore_pedoni`` volte;
4. ``pedoni``: solo utenti vulnerabili, incidenti con pedoni pesati per
   gravita' (EPDO pedoni). Per questo criterio il gruppo di partenza sono i
   ``N_POOL`` siti con piu' incidenti con pedoni (``POOL_PER_CRITERIO``):
   altrimenti gli incroci con pochi incidenti ma quasi tutti con pedoni
   (es. Piazza Vittorio Emanuele II / Via Mamiani) restano sempre fuori.

Output (con il nome del periodo in coda per periodi diversi da "completo"):

- ``data/processed/classifiche_siti.parquet``: un record per sito in almeno
  una classifica, con ranghi ``rango_<vista>_<criterio>``, geometria (nodi
  degli incroci, linea dei tratti) e controlli;
- ``data/processed/incidenti_siti.parquet``: incidenti di quei siti nella
  posizione usata dal modello (incrocio assegnato o civico geocodificato) e,
  se le coordinate sono affidabili, in quella registrata;
- ``reports/classifiche_siti.xlsx``: un foglio per vista e criterio.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo

log = logging.getLogger("c01_classifiche_combinate")

N_POOL = 500
CATEGORIE = {"semaforizzata": "Intersezione semaforizzata",
             "non_sem_principale": "Intersezione non semaforizzata, rete principale",
             "non_sem_locale": "Intersezione non semaforizzata, strade locali"}
CRITERI = {"eccesso": ["eccesso_EPDO", "EPDO"], "incidenti": ["n_incidenti", "EPDO"],
           "vulnerabili": ["eccesso_EPDO_vulnerabile", "EPDO_vulnerabile"],
           "pedoni": ["EPDO_pedoni", "n_pedoni", "EPDO"]}
# Gruppo di partenza (pool) per criterio: colonne con cui scegliere i N_POOL siti.
POOL_STANDARD = ["n_incidenti", "EPDO"]
POOL_PER_CRITERIO = {"pedoni": ["n_pedoni", "EPDO_pedoni", "n_incidenti"]}
VISTE = {"I": ["intersezione"], "IS": ["intersezione", "tratto di strada"]}


BRACCIO_M = 30.0      # tronco di ogni strada attorno al nodo (= raggio_assegnazione_m)
MEZZA_SEZIONE_M = 7.0  # allargamento dei tronchi (mezza carreggiata + marciapiede)


def aree_incroci(siti_nodi: list[np.ndarray], siti_vie: list[set], osm: gpd.GeoDataFrame, crs: str,
                 braccio: float = BRACCIO_M, mezza: float = MEZZA_SEZIONE_M) -> list[list[list[float]]]:
    """Area dell'incrocio che segue le strade: tronchi delle vie carrabili OSM
    che formano l'incrocio (``siti_vie``, chiavi dei nomi) entro ``braccio``
    metri da ogni nodo del sito, piu' lo spazio tra i nodi
    (piazze, carreggiate separate), allargati di ``mezza`` metri. Restituisce
    gli anelli esterni in WGS84 (lon, lat), uno per parte del poligono."""
    from shapely import STRtree
    from shapely.geometry import MultiPoint, Point
    from shapely.ops import unary_union

    carr = osm[osm["carrabile"]]
    linee = carr.geometry.to_numpy()
    nomi = carr["chiave"].to_numpy()
    albero = STRtree(linee)
    poligoni = []
    for xy, vie in zip(siti_nodi, siti_vie):
        if len(xy) == 0:
            poligoni.append(None)
            continue
        pts = [Point(x, y) for x, y in xy]
        interno = MultiPoint(pts).convex_hull.buffer(mezza)
        ritaglio = unary_union([p.buffer(braccio) for p in pts] + [interno])
        tutti_nodi = MultiPoint(pts)
        dentro = MultiPoint(pts).convex_hull.buffer(2.0)
        pezzi = []
        for i in albero.query(ritaglio):
            g = linee[i].intersection(ritaglio)
            stessa_via = nomi[i] in vie
            for parte in getattr(g, "geoms", [g]):
                # Solo le vie dell'incrocio (anche con carreggiate separate) o i
                # tronchi che passano per un nodo o stanno tra i nodi: le altre
                # strade vicine restano fuori.
                if (not parte.is_empty and parte.length > 0
                        and (stessa_via or parte.distance(tutti_nodi) <= 1.0 or parte.within(dentro))):
                    pezzi.append(parte.buffer(mezza, cap_style="flat"))
        area = unary_union(pezzi + [interno, *[p.buffer(mezza * 1.5) for p in pts]])
        if area.geom_type == "MultiPolygon":
            # Pezzi staccati lontani dai nodi (altre strade con lo stesso nome).
            area = unary_union([q for q in area.geoms if q.distance(tutti_nodi) <= 15.0])
        poligoni.append(area.simplify(1.0))
    out = gpd.GeoSeries([g if g is not None else Point(0, 0).buffer(1) for g in poligoni], crs=crs).to_crs("EPSG:4326")
    anelli = []
    for g, orig in zip(out, poligoni):
        if orig is None:
            anelli.append([])
            continue
        parti = g.geoms if g.geom_type == "MultiPolygon" else [g]
        anelli.append([[[round(x, 6), round(y, 6)] for x, y in q.exterior.coords] for q in parti])
    return anelli


def municipi_dei_siti(d: pd.DataFrame, percorso) -> pd.Series:
    """Municipio (numero romano) in cui ricade il punto del sito (incrocio:
    nodo principale; tratto: punto medio)."""
    if not percorso.exists():
        log.warning("Perimetri dei municipi non trovati (%s): colonna municipio vuota", percorso)
        return pd.Series("", index=d.index)
    mun = gpd.read_file(percorso).to_crs("EPSG:4326")
    col = "Attuale" if "Attuale" in mun else mun.columns[0]
    pts = gpd.GeoDataFrame(index=d.index, geometry=gpd.points_from_xy(d["lon"], d["lat"]), crs="EPSG:4326")
    j = gpd.sjoin(pts, mun[[col, "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out = j[col].reindex(d.index)
    # Punti appena fuori dal perimetro (bordo, fiume): municipio piu' vicino.
    manc = out.isna()
    if manc.any():
        m = mun.to_crs(3857)
        p = pts.loc[manc].to_crs(3857)
        vic = gpd.sjoin_nearest(p, m[[col, "geometry"]], how="left", max_distance=500)
        vic = vic[~vic.index.duplicated()]
        out.loc[manc] = vic[col].reindex(p.index)
    log.info("Siti per municipio: %s", out.fillna("fuori Roma").value_counts().to_dict())
    return out.fillna("fuori Roma").astype(str)


def _wgs(xy: np.ndarray, crs: str) -> list[list[float]]:
    p = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=crs).to_crs("EPSG:4326")
    return [[round(a, 6), round(b, 6)] for a, b in zip(p.x, p.y)]


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    crs = config["crs"]["metrico"]
    proc = RADICE_PROGETTO / "data" / "processed"
    inc_int = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    periodo, inizio, fine = date_periodo(config, inc_int["data"].max())
    etichetta_periodo = f"{periodo} ({inizio.date()} - {fine.date()})"

    # --- Intersezioni (siti di i03, controlli di i05) ---
    siti = gpd.read_file(con_periodo(RADICE_PROGETTO / cfg["paths"]["priorita"], periodo), layer="siti")
    p_ver = con_periodo(proc / "classifiche_intersezioni.parquet", periodo)
    ver = pd.read_parquet(p_ver).set_index("id_int") if p_ver.exists() else pd.DataFrame()
    tutte = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"]).set_index("id_int")
    wgs = siti.to_crs("EPSG:4326")

    def motivi(i):
        if i not in ver.index:
            return ""
        r = ver.loc[i]
        return "; ".join(x for x in [r.get("motivi_controllo"), r.get("anomalie_geometria_assegnazione")]
                         if isinstance(x, str) and x)

    I = pd.DataFrame({
        "tipo": "intersezione", "id": "I" + siti["id_int"].astype(str), "id_orig": siti["id_int"],
        "sito": siti["toponimo"], "categoria": siti["spf_categoria"].map(CATEGORIE),
        "n_nodi": siti["n_nodi"], "id_nodi": siti["id_nodi"].astype(str),
        "n_incidenti": siti["n_incidenti"], "n_mortali": siti["n_mortali"], "n_pedoni": siti["n_pedoni"],
        "EPDO": siti["EPDO_i"], "EPDO_pedoni": siti["EPDO_pedoni"], "EPDO_vulnerabile": siti["EPDO_vulnerabile"],
        "atteso": siti["E_i"], "eccesso_EPDO": siti["excess_EPDO_i"],
        "eccesso_EPDO_vulnerabile": siti["excess_EPDO_vulnerabile"], "lunghezza_m": np.nan,
        "lat": wgs.geometry.y.round(6), "lon": wgs.geometry.x.round(6)})
    I["andamento"] = I["id_orig"].map(ver["andamento"]) if "andamento" in ver else None
    I["intervento"] = I["id_orig"].map(ver["intervento"]).fillna("") if "intervento" in ver else ""
    I["verifica"] = I["id_orig"].map(ver["verifica"]).fillna("ok") if "verifica" in ver else "ok"
    I["motivi"] = I["id_orig"].map(motivi)

    # --- Tratti di strada (t01/t02) ---
    p_seg = con_periodo(proc / "classifiche_segmenti.parquet", periodo)
    S = pd.DataFrame()
    if p_seg.exists():
        s = pd.read_parquet(p_seg)
        ver_s = s["verifica"] if "verifica" in s else pd.Series("ok", index=s.index)
        S = pd.DataFrame({
            "tipo": "tratto di strada", "id": "S" + s["id_ambito"].astype(str), "id_orig": s["id_ambito"],
            "sito": s["via"] + " (civici " + s["civici"] + ")", "categoria": "Tratto di strada",
            "n_nodi": np.nan, "id_nodi": "", "n_incidenti": s["n_incidenti"], "n_mortali": s["n_mortali"],
            "n_pedoni": s["n_pedoni"], "EPDO": s["EPDO"], "EPDO_pedoni": s["EPDO_pedoni"],
            "EPDO_vulnerabile": s["EPDO_vulnerabile"], "atteso": s.get("E_i", np.nan),
            "eccesso_EPDO": s.get("excess_EPDO_i", np.nan),
            "eccesso_EPDO_vulnerabile": s.get("excess_EPDO_vulnerabile", np.nan),
            "lunghezza_m": s["lunghezza_m"], "lat": s["lat"], "lon": s["lon"],
            "andamento": None, "intervento": "", "verifica": ver_s,
            "motivi": np.where(ver_s == "da controllare",
                               "numerazione civica incoerente con la lunghezza del tratto", ""),
            "coords": s["coords"]})
    d = pd.concat([I, S], ignore_index=True)

    # --- Classifiche: pool dei 500 siti con piu' incidenti (con pedoni per 'pedoni') ---
    for vista, tipi in VISTE.items():
        v = d[d["tipo"].isin(tipi)]
        for crit, ordine in CRITERI.items():
            pool = v.sort_values(POOL_PER_CRITERIO.get(crit, POOL_STANDARD), ascending=False,
                                 kind="stable").head(N_POOL)
            o = pool[pool[ordine[0]].notna()].sort_values(ordine, ascending=False, kind="stable")
            d[f"rango_{vista}_{crit}"] = d["id"].map(dict(zip(o["id"], range(1, len(o) + 1))))
    rc = [c for c in d if c.startswith("rango_")]
    d = d[d[rc].notna().any(axis=1)].copy()

    # Geometria per la mappa: nodi degli incroci (contorno) e linea dei tratti.
    geo, nodi_xy, nodi_vie = [], [], []
    coords = d["coords"] if "coords" in d else pd.Series([None] * len(d), index=d.index)
    for t, idn, c in zip(d["tipo"], d["id_nodi"], coords):
        if t == "intersezione":
            ids = [int(n) for n in str(idn).split("|") if n]
            xy = np.array([[tutte.loc[i].geometry.x, tutte.loc[i].geometry.y] for i in ids if i in tutte.index])
            geo.append(_wgs(xy, crs) if len(xy) else [])
            nodi_xy.append(xy)
            nodi_vie.append({k for i in ids if i in tutte.index for k in str(tutte.loc[i, "chiavi"]).split("|")})
        else:
            geo.append([[float(p[0]), float(p[1])] for p in (c.tolist() if hasattr(c, "tolist") else c)])
    d["geometria"] = geo
    # Area degli incroci lungo le strade (per disegnarli in dashboard).
    from src.i01_intersezioni_osm import carica_osm
    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], crs)
    aree = iter(aree_incroci(nodi_xy, nodi_vie, osm, crs))
    d["area"] = [json.dumps(next(aree)) if t == "intersezione" else "" for t in d["tipo"]]
    d = d.drop(columns=["coords"], errors="ignore")
    d["municipio"] = municipi_dei_siti(d, RADICE_PROGETTO / cfg.get("municipi", "data/raw/municipi/municipi_2013.shp"))
    d["periodo"] = etichetta_periodo
    d.to_parquet(con_periodo(proc / "classifiche_siti.parquet", periodo), index=False)

    # --- Incidenti dei siti ---
    righe = []
    nodo_sito = {}
    ii = d[d["tipo"] == "intersezione"]
    for sid, idn in zip(ii["id"], ii["id_nodi"]):
        for n in str(idn).split("|"):
            if n:
                nodo_sito[int(n)] = sid
    a = inc_int[(inc_int["esito"] == "assegnato") & inc_int["data"].between(inizio, fine)
                & inc_int["id_int"].isin(list(nodo_sito))].copy()
    a["id"] = a["id_int"].map(nodo_sito)
    a["civico"] = np.nan
    righe.append(a)
    p_amb = con_periodo(proc / "incidenti_ambiti.parquet", periodo)
    if p_amb.exists():
        amb_inc = pd.read_parquet(p_amb)
        amb_inc["id"] = "S" + amb_inc["id_ambito"].astype(str)
        amb_inc = amb_inc[amb_inc["id"].isin(d["id"])]
        seg = pd.read_parquet(RADICE_PROGETTO / "data" / "interim" / "incidenti_segmenti.parquet")
        b = seg.merge(amb_inc[["id_incidente", "id"]], on="id_incidente")
        b["civico"] = b["rif_numero"]
        righe.append(b)
    inc = pd.concat(righe, ignore_index=True)
    # Posizione usata nel modello: incrocio a cui l'incidente e' assegnato
    # (x_ric) o civico geocodificato lungo la via (x_civ). La posizione
    # registrata si tiene solo dove le coordinate sono affidabili.
    inc["xm"] = inc["x_ric"] if "x_ric" in inc else np.nan
    if "x_civ" in inc:
        inc["xm"] = inc["xm"].fillna(inc["x_civ"])
        inc["ym"] = (inc["y_ric"] if "y_ric" in inc else pd.Series(np.nan, index=inc.index)).fillna(inc["y_civ"])
    else:
        inc["ym"] = inc["y_ric"]
    inc["coord_affidabili"] = inc["coord_affidabili"].astype("boolean") if "coord_affidabili" in inc else pd.NA
    if "coord_coerenti" in inc:
        inc["coord_affidabili"] = inc["coord_affidabili"].fillna(inc["coord_coerenti"].astype("boolean"))

    def _a_wgs(x, y, ok):
        lat = pd.Series(np.nan, index=inc.index)
        lon = pd.Series(np.nan, index=inc.index)
        if ok.any():
            p = gpd.GeoSeries(gpd.points_from_xy(x[ok], y[ok]), crs=crs).to_crs("EPSG:4326")
            lat[ok], lon[ok] = p.y.round(6).to_numpy(), p.x.round(6).to_numpy()
        return lat, lon

    inc["lat"], inc["lon"] = _a_wgs(inc["xm"], inc["ym"], inc["xm"].notna())
    ok_reg = inc["x"].notna() & inc["coord_affidabili"].fillna(False).astype(bool)
    inc["lat_reg"], inc["lon_reg"] = _a_wgs(inc["x"], inc["y"], ok_reg)
    inc["gravita"] = np.select([inc["n_morti"] > 0, inc["n_feriti"] > 0], ["mortale", "con feriti"], "solo danni")
    cols = ["id", "id_incidente", "data", "via1", "via2", "civico", "gravita", "coinvolge_pedoni",
            "coord_affidabili", "lat", "lon", "lat_reg", "lon_reg"]
    inc = inc[[c for c in cols if c in inc]]
    inc.to_parquet(con_periodo(proc / "incidenti_siti.parquet", periodo), index=False)

    rep = con_periodo(RADICE_PROGETTO / "reports" / "classifiche_siti.xlsx", periodo)
    with pd.ExcelWriter(rep) as xw:
        for vista in VISTE:
            for crit in CRITERI:
                col = f"rango_{vista}_{crit}"
                o = d[d[col].notna()].sort_values(col).drop(columns=["geometria", "id_nodi", "area"])
                o[[col] + [c for c in o.columns if not c.startswith("rango_")]].to_excel(
                    xw, sheet_name=f"{vista}_{crit}"[:31], index=False)
    for crit in CRITERI:
        top = d[d[f"rango_IS_{crit}"] <= 100]
        log.info("Intersezioni + tratti, primi 100 per %-11s %s", crit, top["tipo"].value_counts().to_dict())
    log.info("Siti in almeno una classifica: %d; incidenti per la mappa: %d", len(d), len(inc))
    log.info("Salvati classifiche_siti, incidenti_siti, %s", rep)


if __name__ == "__main__":
    main(carica_config())
