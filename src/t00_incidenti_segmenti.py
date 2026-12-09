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

Geocodifica dei civici con un geocoder locale sugli indirizzi di
OpenStreetMap (``segmenti.indirizzi_osm``, CSV esportato da Overpass): il
civico presente in OSM prende la sua posizione; quelli mancanti sono
interpolati lungo la via tra i due civici OSM dello stesso lato (pari /
dispari) piu' vicini per numero. Le coordinate degli incidenti non sono usate
per posizionare i civici.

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

from src.config import RADICE_PROGETTO, carica_config
from src.utils.incroci import IndiceIncroci

log = logging.getLogger("t00_incidenti_segmenti")

DIST_COERENTE_M = 50.0
PREFISSI_VIA = {"via", "viale", "piazza", "piazzale", "largo", "lungotevere", "circonvallazione",
                "corso", "vicolo", "salita", "clivo", "borgo", "galleria", "ponte", "strada", "v.", "v.le", "p.zza"}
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


def _numero(civico) -> float:
    """Parte numerica iniziale di un civico OSM ("12A", "12/14" -> 12)."""
    import re
    m = re.match(r"\s*(\d+)", str(civico))
    return float(m.group(1)) if m else np.nan


def _indirizzi_da_pbf(percorso) -> pd.DataFrame:
    """Civici (addr:street + addr:housenumber) da un estratto OSM .pbf (es.
    BBBike Roma): nodi con la loro posizione, edifici e aree con il
    baricentro dei vertici."""
    import osmium

    righe = []

    class Lettore(osmium.SimpleHandler):
        def _tieni(self, tags, lat, lon):
            if "addr:housenumber" in tags and "addr:street" in tags:
                righe.append((str(lat), str(lon), tags["addr:street"], tags["addr:housenumber"]))

        def node(self, n):
            if n.location.valid():
                self._tieni(n.tags, n.location.lat, n.location.lon)

        def way(self, w):
            if "addr:housenumber" not in w.tags:
                return
            pts = [(nd.lat, nd.lon) for nd in w.nodes if nd.location.valid()]
            if pts:
                self._tieni(w.tags, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    Lettore().apply_file(str(percorso), locations=True)
    return pd.DataFrame(righe, columns=["lat", "lon", "street", "housenumber"])


def carica_indirizzi(percorso, crs: str, idx: IndiceIncroci) -> pd.DataFrame:
    """Indirizzi OSM (addr:street, addr:housenumber) esportati da Overpass in
    CSV (``@id;@lat;@lon;addr:street;addr:housenumber``), proiettati e
    collegati alle vie della rete OSM per nome."""
    import json

    import geopandas as gpd
    if str(percorso).lower().endswith(".pbf"):
        ind = _indirizzi_da_pbf(percorso)
    elif str(percorso).lower().endswith((".json", ".geojson")):
        # JSON di Overpass (elements con lat/lon o center e tags).
        el = json.load(open(percorso, encoding="utf-8")).get("elements", [])
        ind = pd.DataFrame([{
            "lat": str(e.get("lat", e.get("center", {}).get("lat", ""))),
            "lon": str(e.get("lon", e.get("center", {}).get("lon", ""))),
            "street": e.get("tags", {}).get("addr:street", ""),
            "housenumber": e.get("tags", {}).get("addr:housenumber", ""),
        } for e in el])
        if ind.empty:
            raise ValueError(f"{percorso}: nessun indirizzo (elements vuoto)")
    else:
        # CSV di Overpass @id;@lat;@lon;addr:street;addr:housenumber. Il
        # civico puo' contenere ';' (piu' civici: "1;3"): si tiene tutto cio'
        # che segue la via, poi il primo numero.
        righe = []
        with open(percorso, encoding="utf-8") as fh:
            next(fh)
            for riga in fh:
                parti = riga.rstrip("\n").split(";")
                if len(parti) >= 5:
                    righe.append((parti[1], parti[2], parti[3].strip('"'), ";".join(parti[4:]).strip('"')))
        ind = pd.DataFrame(righe, columns=["lat", "lon", "street", "housenumber"])
    ind["civico"] = ind["housenumber"].map(_numero)
    ind = ind[ind["civico"].notna() & (ind["street"].str.strip() != "")
              & (ind["lat"] != "") & (ind["lon"] != "")].copy()
    pts = gpd.GeoSeries(gpd.points_from_xy(ind["lon"].astype(float), ind["lat"].astype(float)),
                        crs="EPSG:4326").to_crs(crs)
    ind["x"], ind["y"] = pts.x.to_numpy(), pts.y.to_numpy()
    chiavi = {v: "|".join(sorted(idx.risolvi_nome(v)[0])) for v in ind["street"].unique()}
    ind["chiave"] = ind["street"].map(chiavi)
    ind = ind[ind["chiave"] != ""]
    return ind.groupby(["chiave", "civico"]).agg(x=("x", "median"), y=("y", "median")).reset_index()


def geocodifica_civici(seg: pd.DataFrame, ind: pd.DataFrame, idx: IndiceIncroci,
                       max_salto: int = 60, max_vicino: int = 10) -> pd.DataFrame:
    """Geocoder locale sugli indirizzi OSM: civico presente -> sua posizione;
    altrimenti interpolazione lungo la via tra i due civici OSM dello stesso
    lato (pari / dispari) piu' vicini per numero, se distano al massimo
    ``max_salto`` numeri. Colonne ``x_civ``, ``y_civ``, ``metodo_civico``."""
    seg = seg.copy()
    seg["x_civ"], seg["y_civ"], seg["metodo_civico"] = np.nan, np.nan, None
    for k in ("x_civ", "y_civ"):
        seg[k] = seg[k].astype(float)
    seg["metodo_civico"] = seg["metodo_civico"].astype(object)
    per_via = {k: g.sort_values("civico") for k, g in ind.groupby("chiave")}
    m = seg["rif_tipo"].eq("civico") & seg["via1"].notna()
    for via, g in seg[m].groupby("via1"):
        chiavi, _ = idx.risolvi_nome(via)
        noti = per_via.get("|".join(sorted(chiavi)))
        if noti is None and via.split(" ")[0].lower() not in PREFISSI_VIA:
            # "Trionfale", "Ostiense": nome senza "Via" (o "Viale"...)
            for pref in ("Via", "Viale", "Piazza", "Largo"):
                c2, _ = idx.risolvi_nome(f"{pref} {via}")
                if "|".join(sorted(c2)) in per_via:
                    chiavi, noti = c2, per_via["|".join(sorted(c2))]
                    break
        if noti is None or noti.empty:
            continue
        geom = idx._unione(chiavi)
        massimo = noti["civico"].max()
        for i, num in zip(g.index, g["rif_numero"].astype(float)):
            if num > max(2 * massimo, massimo + 200):
                seg.loc[i, "metodo_civico"] = "civico fuori scala"
                continue
            esatto = noti[noti["civico"] == num]
            if len(esatto):
                seg.loc[i, ["x_civ", "y_civ"]] = [esatto["x"].iloc[0], esatto["y"].iloc[0]]
                seg.loc[i, "metodo_civico"] = "civico OSM"
                continue
            # Interpolazione: prima sullo stesso lato (pari / dispari), poi con
            # i civici di entrambi i lati; altrimenti il civico piu' vicino se
            # dista al massimo ``max_vicino`` numeri.
            coppia = None
            for lato in (noti[noti["civico"] % 2 == num % 2], noti):
                sotto, sopra = lato[lato["civico"] < num], lato[lato["civico"] > num]
                if len(sotto) and len(sopra) and sopra.iloc[0]["civico"] - sotto.iloc[-1]["civico"] <= max_salto:
                    coppia = (sotto.iloc[-1], sopra.iloc[0])
                    break
            if coppia is None:
                vic = noti.iloc[(noti["civico"] - num).abs().argsort()[:1]]
                if len(vic) and abs(vic["civico"].iloc[0] - num) <= max_vicino:
                    seg.loc[i, ["x_civ", "y_civ"]] = [vic["x"].iloc[0], vic["y"].iloc[0]]
                    seg.loc[i, "metodo_civico"] = "civico vicino"
                continue
            a, b = coppia
            t = (num - a["civico"]) / (b["civico"] - a["civico"])
            pa, pb = Point(a["x"], a["y"]), Point(b["x"], b["y"])
            linea = geom
            if geom.geom_type == "MultiLineString":
                linea = min(geom.geoms, key=lambda l: l.distance(pa) + l.distance(pb))
            da, db = linea.project(pa), linea.project(pb)
            if abs(db - da) > 0:
                p = linea.interpolate(da + t * (db - da))
                # sul lato dei civici: spostamento laterale medio dei due civici noti
                off_x = ((pa.x - linea.interpolate(da).x) + (pb.x - linea.interpolate(db).x)) / 2
                off_y = ((pa.y - linea.interpolate(da).y) + (pb.y - linea.interpolate(db).y)) / 2
                x, y = p.x + off_x, p.y + off_y
            else:
                x, y = pa.x + t * (pb.x - pa.x), pa.y + t * (pb.y - pa.y)
            seg.loc[i, ["x_civ", "y_civ"]] = [x, y]
            seg.loc[i, "metodo_civico"] = "interpolato"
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

    # Geocodifica dei civici sugli indirizzi OSM (geocoder locale).
    p_ind = RADICE_PROGETTO / config.get("segmenti", {}).get("indirizzi_osm", "data/raw/osm/indirizzi_roma.csv")
    for alt in (p_ind.with_suffix(".json"), p_ind.with_name("Roma.osm.pbf")):
        if not p_ind.exists() and alt.exists():
            p_ind = alt
    if p_ind.exists():
        ind = carica_indirizzi(p_ind, config["crs"]["metrico"], idx)
        log.info("Indirizzi OSM: %d civici su %d vie", len(ind), ind["chiave"].nunique())
        seg = geocodifica_civici(seg, ind, idx)
    else:
        log.warning("Indirizzi OSM non trovati (%s): civici non geocodificati", p_ind)
        seg["x_civ"], seg["y_civ"], seg["metodo_civico"] = np.nan, np.nan, None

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
