"""Step i01 - Intersezioni dalla rete OSM completa.

La rete TomTom contiene solo le ~6.900 vie con dati di traffico: molti
incroci con strade locali non esistono. Qui le intersezioni si costruiscono
sulla rete OpenStreetMap (16.000+ vie con nome):

1. un vertice OSM e' un punto d'incrocio se vi passano almeno due vie con
   nome diverso, di cui almeno una carrabile;
2. i punti entro ``raggio_cluster_m`` vengono fusi in un'unica
   intersezione (carreggiate separate, piazze, rotatorie);
3. attributi: vie (nomi), numero di bracci (strade carrabili che escono da
   un cerchio di 40 m), classe della strada principale/secondaria,
   semaforo (catasto, tipo V), flusso entrante dai TGM TomTom, classifica
   funzionale PGTU e velocita' (v85, dispersione) degli archi TomTom,
   rotatoria (dalla geometria), fermate TPL ATAC entro 50 m.

Il flusso entrante = somma TGM degli archi TomTom con un estremo vicino
all'intersezione / 2 (stessa definizione di s03). Dove TomTom non copre
l'incrocio (strade locali) e' imputato con la mediana delle intersezioni con
la stessa coppia di classi di strada (``flusso_imputato = True``).

Output: ``data/interim/intersezioni_osm.gpkg`` (layer ``intersezioni``).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point

from src.config import RADICE_PROGETTO, carica_config
from src.utils.incroci import chiave

log = logging.getLogger("i01_intersezioni_osm")

RANGO_CLASSE = {"principale": 4, "secondaria": 3, "locale": 2,
                "servizio": 1, "pedonale": 0}
RAGGIO_BRACCI_M = 40.0
# Classifica funzionale PGTU: S scorrimento, IQ interquartiere, IZ
# interzonale, Q quartiere; 0 = strada locale (non classificata).
RANGO_PGTU = {"S": 4, "IQ": 3, "IZ": 2, "Q": 1}
NON_CARRABILI = {"pedestrian", "footway", "path", "cycleway", "steps", "track",
                 "service", "services", "rest_area"}


def carica_osm(percorso, crs: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(percorso)
    g = g[g["nome"].notna()].copy()
    g["chiave"] = g["nome"].map(chiave)
    g = g[g["chiave"].notna()]
    g["carrabile"] = g["carrabile"].fillna("").str.lower().isin(["sì", "si", "yes", "true"])
    g["rango"] = g["categoria_mappa"].map(RANGO_CLASSE).fillna(1).astype(int)
    return g.to_crs(crs)


def punti_incrocio(osm: gpd.GeoDataFrame) -> pd.DataFrame:
    """Vertici condivisi da vie con nome diverso (almeno una carrabile)."""
    chiavi = defaultdict(set)
    carr = defaultdict(bool)
    rango = defaultdict(list)
    xy = {}
    for geom, k, c, r in zip(osm.geometry, osm["chiave"], osm["carrabile"], osm["rango"]):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        for ln in linee:
            for p in ln.coords:
                v = (round(p[0], 2), round(p[1], 2))
                chiavi[v].add(k)
                if c:
                    carr[v] = True
                    rango[v].append(r)
                xy[v] = (p[0], p[1])
    righe = [
        {"x": xy[v][0], "y": xy[v][1], "chiavi": ks,
         "rango_max": max(rango[v]), "rango_min": min(rango[v])}
        for v, ks in chiavi.items() if len(ks) >= 2 and carr[v]
    ]
    return pd.DataFrame(righe)


def incroci_tramite_raccordi(percorso, crs: str, osm: gpd.GeoDataFrame,
                             lung_max: float = 150.0) -> pd.DataFrame:
    """Incroci tra vie con nome collegate da raccordi senza nome.

    Rampe, bretelle e brevi collegamenti senza nome (carrabili, < 150 m)
    uniscono spesso due vie che non condividono un vertice (es. Via Emilio
    Longoni / Via Prenestina). Ogni gruppo connesso di raccordi che tocca
    almeno due vie con nome diverso diventa un punto d'incrocio nel
    baricentro dei punti di contatto. I passi carrai toccano una sola via e
    vengono ignorati.
    """
    g = gpd.read_file(percorso)
    g["carrabile"] = g["carrabile"].fillna("").str.lower().isin(["sì", "si", "yes", "true"])
    racc = g[g["nome"].isna() & g["carrabile"]].to_crs(crs)
    racc = racc[racc.geometry.length <= lung_max]

    vertici_nome = {}
    for geom, k, r in zip(osm.geometry, osm["chiave"], osm["rango"]):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        for ln in linee:
            for p in ln.coords:
                vertici_nome.setdefault((round(p[0], 2), round(p[1], 2)), []).append((k, r))

    # Componenti connesse dei raccordi (vertici condivisi).
    padre = list(range(len(racc)))

    def trova(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    primo = {}
    vert_racc = []
    for i, geom in enumerate(racc.geometry):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        vs = [(round(p[0], 2), round(p[1], 2)) for ln in linee for p in ln.coords]
        vert_racc.append(vs)
        for v in vs:
            if v in primo:
                a, b = trova(i), trova(primo[v])
                if a != b:
                    padre[a] = b
            else:
                primo[v] = i
    comp = defaultdict(list)
    for i in range(len(racc)):
        comp[trova(i)].append(i)

    righe = []
    for membri in comp.values():
        contatti = defaultdict(list)
        ranghi = []
        for i in membri:
            for v in vert_racc[i]:
                for k, r in vertici_nome.get(v, []):
                    contatti[k].append(v)
                    ranghi.append(r)
        if len(contatti) >= 2:
            pts = np.array([v for vs in contatti.values() for v in vs])
            righe.append({"x": pts[:, 0].mean(), "y": pts[:, 1].mean(),
                          "chiavi": set(contatti), "rango_max": max(ranghi),
                          "rango_min": min(ranghi)})
    return pd.DataFrame(righe)


def incroci_con_spazio(osm: gpd.GeoDataFrame, toll: float = 15.0) -> pd.DataFrame:
    """Errori di topologia OSM: una via che termina a pochi metri da
    un'altra senza esservi collegata. Un estremo libero di una via carrabile
    con nome entro ``toll`` metri da una via carrabile con nome diverso
    diventa un punto d'incrocio."""
    carr = osm[osm["carrabile"]].reset_index(drop=True)
    conta = defaultdict(int)
    estremi = []
    for i, geom in enumerate(carr.geometry):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        for ln in linee:
            cs = list(ln.coords)
            for p in cs:
                conta[(round(p[0], 2), round(p[1], 2))] += 1
            estremi += [(i, cs[0]), (i, cs[-1])]
    sindex = carr.sindex
    righe = []
    for i, p in estremi:
        if conta[(round(p[0], 2), round(p[1], 2))] > 1:
            continue  # estremo gia' collegato ad altre vie
        pt = Point(p)
        for j in sindex.query(pt.buffer(toll), predicate="intersects"):
            if carr.at[j, "chiave"] == carr.at[i, "chiave"]:
                continue
            if carr.geometry.iloc[j].distance(pt) <= toll:
                righe.append({"x": p[0], "y": p[1],
                              "chiavi": {carr.at[i, "chiave"], carr.at[j, "chiave"]},
                              "rango_max": max(carr.at[i, "rango"], carr.at[j, "rango"]),
                              "rango_min": min(carr.at[i, "rango"], carr.at[j, "rango"])})
    return pd.DataFrame(righe)


def clusterizza(punti: pd.DataFrame, raggio: float) -> np.ndarray:
    """Union-find dei punti entro ``raggio`` metri: etichetta di cluster."""
    xy = punti[["x", "y"]].to_numpy()
    padre = np.arange(len(xy))

    def trova(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i, j in cKDTree(xy).query_pairs(raggio):
        ri, rj = trova(i), trova(j)
        if ri != rj:
            padre[ri] = rj
    radici = np.array([trova(i) for i in range(len(xy))])
    _, etichette = np.unique(radici, return_inverse=True)
    return etichette


def conta_bracci(centri: gpd.GeoSeries, osm: gpd.GeoDataFrame) -> np.ndarray:
    """Strade carrabili che attraversano un cerchio di 40 m attorno al centro."""
    carr = osm[osm["carrabile"]]
    sindex = carr.sindex
    out = np.zeros(len(centri), dtype=int)
    for i, c in enumerate(centri):
        bordo = c.buffer(RAGGIO_BRACCI_M).boundary
        idx = sindex.query(bordo, predicate="intersects")
        n = 0
        for g in carr.geometry.iloc[idx]:
            inter = g.intersection(bordo)
            n += len(getattr(inter, "geoms", [inter])) if not inter.is_empty else 0
        out[i] = n
    return out


def flusso_tomtom(centri: gpd.GeoSeries, rete: gpd.GeoDataFrame, raggio: float):
    """Somma TGM degli archi TomTom con un estremo entro ``raggio`` / 2."""
    estremi, tgm = [], []
    for geom, t in zip(rete.geometry, rete["tgm"]):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        a, b = linee[0].coords[0], linee[-1].coords[-1]
        estremi += [(a[0], a[1]), (b[0], b[1])]
        tgm += [t, t]
    arco = np.repeat(np.arange(len(rete)), 2)
    albero = cKDTree(np.array(estremi))
    tgm = np.asarray(tgm, dtype=float)
    flussi = np.full(len(centri), np.nan)
    n_archi = np.zeros(len(centri), dtype=int)
    for i, (x, y) in enumerate(zip(centri.x, centri.y)):
        vicini = albero.query_ball_point((x, y), raggio)
        if vicini:
            archi = {}
            for j in vicini:
                archi[arco[j]] = tgm[j]
            n_archi[i] = len(archi)
            flussi[i] = np.nansum(list(archi.values())) / 2.0
    return flussi, n_archi


def attributi_tomtom(centri: gpd.GeoSeries, rete: gpd.GeoDataFrame, raggio: float) -> pd.DataFrame:
    """Dagli archi TomTom con un estremo entro ``raggio`` / 2: classifica
    PGTU massima e minima (0 = locale), v85 e dispersione delle velocita'
    (iqr normalizzato) medie pesate per il TGM. NaN dove TomTom non copre."""
    estremi, arco = [], []
    for i, geom in enumerate(rete.geometry):
        linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        estremi += [linee[0].coords[0][:2], linee[-1].coords[-1][:2]]
        arco += [i, i]
    arco = np.asarray(arco)
    albero = cKDTree(np.array(estremi))
    pg = rete["pgtu_classifica"].map(RANGO_PGTU).fillna(0).to_numpy()
    peso = np.nan_to_num(rete["tgm"].to_numpy(float)) + 1.0
    v85 = rete["v_85"].to_numpy(float)
    iqr = rete["iqr_norm"].to_numpy(float)
    righe = []
    for x, y in zip(centri.x, centri.y):
        a = np.unique(arco[albero.query_ball_point((x, y), raggio)]).astype(int)
        if len(a) == 0:
            righe.append((0, 0, np.nan, np.nan))
            continue
        righe.append((pg[a].max(), pg[a].min(), np.average(v85[a], weights=peso[a]),
                      np.average(iqr[a], weights=peso[a])))
    return pd.DataFrame(righe, columns=["pgtu_max", "pgtu_min", "v85", "iqr_velocita"],
                        index=centri.index)


def rotatorie(percorso, crs: str, circolarita_min: float, diametro_m) -> gpd.GeoSeries:
    """Rotatorie dalla geometria OSM (il file non ha il tag junction):
    poligoni chiusi dalla rete carrabile, quasi circolari e di diametro
    plausibile. Cattura anche le rotatorie spezzate in piu' tratti e le
    piazze circolari, che funzionano allo stesso modo."""
    from shapely.ops import polygonize, unary_union
    o = gpd.read_file(percorso).to_crs(crs)
    o = o[~o["highway"].isin(NON_CARRABILI) & (o["area"].fillna("") != "yes")]
    poligoni = gpd.GeoSeries(list(polygonize(unary_union(list(o.geometry)))), crs=crs)
    circ = 4 * np.pi * poligoni.area / poligoni.length ** 2
    diam = 2 * np.sqrt(poligoni.area / np.pi)
    return poligoni[(circ > circolarita_min) & (diam > diametro_m[0]) & (diam < diametro_m[1])]


def fermate_tpl(centri: gpd.GeoSeries, percorso, raggio: float) -> np.ndarray:
    """Numero di fermate TPL attive entro ``raggio``."""
    f = gpd.read_file(percorso)
    f = f[(f["Attivo"].astype(str).str.upper() == "TRUE")
          & (f["Soppressa"].astype(str).str.upper() != "TRUE")].to_crs(centri.crs)
    albero = cKDTree(np.c_[f.geometry.x, f.geometry.y])
    return np.array([len(v) for v in albero.query_ball_point(np.c_[centri.x, centri.y], raggio)])


def vie_altri_enti(osm: gpd.GeoDataFrame, percorso, crs: str,
                   buffer_m: float = 30.0, quota_min: float = 0.5):
    """Vie OSM delle strade di altri enti (GRA, autostrade, tratti ANAS delle
    consolari fuori GRA) e la loro area (buffer del file
    Strade_Extraurbane_Altri_Enti).

    Sono di altri enti: (a) le vie nominate nel file (es. Via Salaria,
    Grande Raccordo Anulare); (b) le autostrade OSM (motorway e relative rampe;
    le superstrade solo se nominate nel file) con almeno ``quota_min`` della
    lunghezza dentro l'area (es. "Strada dei Parchi" = A24, "Diramazione
    Roma Nord"). Un criterio solo spaziale includerebbe le strade locali che
    corrono accanto al GRA. Restituisce (chiavi, area)."""
    import re
    ae = gpd.read_file(percorso).to_crs(crs)
    area = ae.geometry.buffer(buffer_m).union_all()
    nomi_file = set()
    for col in ("Nome", "nome", "denominazione", "Toponomast"):
        if col in ae.columns:
            for n in ae[col].dropna().astype(str):
                k = chiave(re.sub(r"\(.*?\)", "", n))
                if k:
                    nomi_file.add(k)
    veloci = osm[osm["highway"].isin(["motorway", "motorway_link"])]
    lung = veloci.geometry.length
    dentro = veloci.geometry.intersection(area).length
    per_via = pd.DataFrame({"chiave": veloci["chiave"], "lung": lung, "dentro": dentro}) \
        .groupby("chiave")[["lung", "dentro"]].sum()
    chiavi_veloci = set(per_via.index[(per_via["dentro"] / per_via["lung"].clip(lower=1)) >= quota_min])
    return (nomi_file & set(osm["chiave"])) | chiavi_veloci, area


def calcola_attributi(gdf: gpd.GeoDataFrame, osm: gpd.GeoDataFrame,
                      config: dict[str, Any]) -> gpd.GeoDataFrame:
    """Bracci, semafori, flusso entrante (con imputazione) e flag delle
    strade di altri enti. Usata sia per le intersezioni OSM (i01) sia per
    quelle create dai dati in i02."""
    cfg = config["intersezioni"]
    crs = config["crs"]["metrico"]
    gdf = gdf.copy()
    gdf["n_bracci"] = conta_bracci(gdf.geometry, osm)

    # Semafori veicolari del catasto (s01).
    sem = gpd.read_file(RADICE_PROGETTO / config["paths"]["interim"]["semafori_prep"])
    sem = sem[sem.get("is_veicolare", True).fillna(False).astype(bool)].to_crs(crs)
    j = gpd.sjoin_nearest(sem[["geometry"]], gdf[["id_int", "geometry"]],
                          max_distance=float(cfg["raggio_semaforo_m"]), distance_col="d")
    n_sem = j.groupby("id_int").size()
    gdf["n_semafori"] = gdf["id_int"].map(n_sem).fillna(0).astype(int)
    gdf["semaforizzata"] = gdf["n_semafori"] > 0
    log.info("Semafori veicolari associati: %d su %d -> %d intersezioni semaforizzate",
             len(j), len(sem), int(gdf["semaforizzata"].sum()))

    # Flusso entrante da TomTom, con imputazione dove manca.
    rete = gpd.read_file(RADICE_PROGETTO / config["paths"]["interim"]["rete_tomtom_prep"],
                         columns=["tgm", "pgtu_classifica", "v_85", "iqr_norm"]).to_crs(crs)
    flussi, n_archi = flusso_tomtom(gdf.geometry, rete, float(cfg["raggio_tgm_m"]))
    gdf["n_archi_tomtom"] = n_archi
    gdf["flusso_entrante"] = flussi
    gdf["flusso_imputato"] = ~np.isfinite(gdf["flusso_entrante"]) | (gdf["flusso_entrante"] <= 0)
    oss = gdf[~gdf["flusso_imputato"]]
    med_coppia = oss.groupby(["classe_max", "classe_min"])["flusso_entrante"].median()
    med_max = oss.groupby("classe_max")["flusso_entrante"].median()
    imp = gdf.loc[gdf["flusso_imputato"]]
    valori = [med_coppia.get((a, b), med_max.get(a, oss["flusso_entrante"].median()))
              for a, b in zip(imp["classe_max"], imp["classe_min"])]
    gdf.loc[gdf["flusso_imputato"], "flusso_entrante"] = valori
    log.info("Flusso entrante: osservato da TomTom %d, imputato %d (%.0f%%)",
             int((~gdf["flusso_imputato"]).sum()), int(gdf["flusso_imputato"].sum()),
             100 * gdf["flusso_imputato"].mean())

    # Classifica PGTU e velocita' TomTom; velocita' imputate (mediana per
    # classe della strada principale) dove TomTom non copre l'incrocio.
    tt = attributi_tomtom(gdf.geometry, rete, float(cfg["raggio_tgm_m"]))
    for c in ["pgtu_max", "pgtu_min"]:
        gdf[c] = tt[c].astype(int)
    for c in ["v85", "iqr_velocita"]:
        med = tt[c].groupby(gdf["classe_max"]).transform("median")
        gdf[c] = tt[c].fillna(med).fillna(tt[c].median())
    log.info("Classifica PGTU (max): %s", gdf["pgtu_max"].value_counts().sort_index().to_dict())

    # Rotatorie (geometria OSM) e fermate TPL.
    rot = rotatorie(RADICE_PROGETTO / cfg["rete_osm"], crs,
                    float(cfg.get("rotatoria_circolarita_min", 0.85)),
                    cfg.get("rotatoria_diametro_m", [12, 150]))
    area_rot = rot.buffer(float(cfg.get("raggio_rotatoria_m", 15))).union_all()
    gdf["rotatoria"] = gdf.geometry.within(area_rot)
    log.info("Rotatorie riconosciute: %d -> %d intersezioni", len(rot), int(gdf["rotatoria"].sum()))
    if cfg.get("fermate_tpl") and (RADICE_PROGETTO / cfg["fermate_tpl"]).exists():
        gdf["n_fermate_tpl"] = fermate_tpl(gdf.geometry, RADICE_PROGETTO / cfg["fermate_tpl"],
                                           float(cfg.get("raggio_fermate_m", 50)))
    else:
        log.warning("Fermate TPL non trovate: n_fermate_tpl = 0")
        gdf["n_fermate_tpl"] = 0
    log.info("Intersezioni con fermata TPL entro %s m: %d", cfg.get("raggio_fermate_m", 50),
             int((gdf["n_fermate_tpl"] > 0).sum()))

    # Strade di altri enti: intersezione vicina (30 m) a una di esse e che
    # la contiene tra le sue vie. Escluse dai modelli (i03), come i segmenti.
    chiavi_ae, area = vie_altri_enti(
        osm, RADICE_PROGETTO / config["paths"]["raw"]["strade_extraurbane_altri_enti"], crs)
    vicine = gdf.geometry.within(area)
    con_via = gdf["chiavi"].apply(lambda c: bool(set(c.split("|")) & chiavi_ae))
    gdf["altri_enti"] = vicine & con_via
    log.info("Vie OSM di altri enti: %d; intersezioni su strade di altri enti: %d",
             len(chiavi_ae), int(gdf["altri_enti"].sum()))
    return gdf


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    crs = config["crs"]["metrico"]

    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], crs)
    nome_per_chiave = osm.groupby("chiave")["nome"].agg(lambda s: s.mode().iloc[0]).to_dict()
    log.info("Rete OSM: %d linee con nome, %d vie", len(osm), osm["chiave"].nunique())

    punti = punti_incrocio(osm)
    log.info("Punti d'incrocio tra vie diverse: %d", len(punti))
    raccordi = incroci_tramite_raccordi(RADICE_PROGETTO / cfg["rete_osm"], crs, osm)
    log.info("Incroci tramite raccordi senza nome (rampe, bretelle): %d", len(raccordi))
    spazi = incroci_con_spazio(osm)
    log.info("Incroci con vie non collegate a meno di 15 m (topologia OSM): %d", len(spazi))
    punti = pd.concat([punti, raccordi, spazi], ignore_index=True)
    punti["cluster"] = clusterizza(punti, float(cfg["raggio_cluster_m"]))

    righe = []
    for cl, g in punti.groupby("cluster"):
        ks = set().union(*g["chiavi"])
        nomi = sorted(nome_per_chiave.get(k, k) for k in ks)
        righe.append({
            "x": g["x"].mean(), "y": g["y"].mean(),
            "chiavi": "|".join(sorted(ks)),
            "toponimi": " | ".join(nomi),
            "n_vie": len(ks),
            "rango_max": int(g["rango_max"].max()),
            "rango_min": int(g["rango_min"].min()),
        })
    inter = pd.DataFrame(righe)
    nome_rango = {v: k for k, v in RANGO_CLASSE.items()}
    inter["classe_max"] = inter["rango_max"].map(nome_rango)
    inter["classe_min"] = inter["rango_min"].map(nome_rango)
    gdf = gpd.GeoDataFrame(inter, geometry=gpd.points_from_xy(inter["x"], inter["y"]), crs=crs)
    gdf.insert(0, "id_int", np.arange(1, len(gdf) + 1))
    log.info("Intersezioni (dopo fusione entro %s m): %d", cfg["raggio_cluster_m"], len(gdf))

    gdf["origine"] = "osm"
    gdf = calcola_attributi(gdf, osm, config)
    log.info("Per classe della strada principale: %s",
             gdf["classe_max"].value_counts().to_dict())
    log.info("Bracci: %s", gdf["n_bracci"].clip(upper=8).value_counts().sort_index().to_dict())

    out = RADICE_PROGETTO / cfg["paths"]["intersezioni"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    gdf.drop(columns=["x", "y"]).to_file(out, driver="GPKG", layer="intersezioni")
    log.info("Salvato %s (%d intersezioni)", out, len(gdf))


if __name__ == "__main__":
    main(carica_config())
