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

Geocodifica dei civici con un geocoder locale, in due passi:

1. indirizzi di OpenStreetMap (``segmenti.indirizzi_osm``): civico presente,
   interpolato tra civici noti o civico vicino;
2. per i civici rimasti, agli indirizzi OSM si aggiungono le posizioni dei
   civici ricavate dagli incidenti delle finestre con coordinate buone
   (``segmenti.periodi_coordinate_buone``: gennaio 2019 - marzo 2022 e da
   novembre 2025), a meno di 50 m dalla via dichiarata.

I nomi delle vie sono abbinati tollerando piccole differenze (RisolutoreVie).

Output:
- ``data/interim/incidenti_segmenti.parquet``: incidenti lungo le strade con
  ``rif_tipo``, distanza dalla via, posizione ricollocata e metodo;
- ``reports/segmenti_qualita_localizzazione.xlsx``: tabelle per anno.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point

from src.config import RADICE_PROGETTO, carica_config
from src.utils.incroci import IndiceIncroci, chiave as chiave_norm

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


def _chiave_net(idx: IndiceIncroci, nome: str) -> str:
    return "|".join(sorted(idx.risolvi_nome(nome)[0])) if isinstance(nome, str) else ""


class RisolutoreVie:
    """Abbina i nomi delle vie degli incidenti ai nomi delle vie degli
    indirizzi, tollerando piccole differenze come per le intersezioni:

    1. stessa via della rete OSM (``IndiceIncroci.risolvi_nome``: nome,
       denominazione senza DUG, parole, compatto, suffisso, simile);
    2. nome senza "Via"/"Viale"... ("Trionfale", "Ostiense");
    3. stesso nome normalizzato tra le vie degli indirizzi non presenti nella
       rete;
    4. stessa denominazione (nome senza DUG) di una sola via degli indirizzi.

    La ricerca per similarita' (rapidfuzz) e' fatta solo sulla rete OSM
    (livello "simile" di risolvi_nome): sulle sole vie degli indirizzi dava
    abbinamenti sbagliati (82% dei civici lontani dalla via dichiarata)."""

    SOGLIA, MARGINE = 88, 4

    def __init__(self, idx: IndiceIncroci, chiavi_note: dict[str, str]):
        from src.utils.incroci import _chiavi_derivate, parole_norm
        self.idx = idx
        self.note = chiavi_note            # chiave -> nome di esempio
        self._der = _chiavi_derivate
        self._par = parole_norm
        self.denom = defaultdict(set)
        for k, nome in chiavi_note.items():
            d = _chiavi_derivate(parole_norm(nome))[0]
            if d:
                self.denom[d].add(k)
        self._lista = list(self.denom)
        self._cache: dict[str, tuple[str | None, str]] = {}

    def chiave(self, via: str) -> tuple[str | None, str]:
        if via in self._cache:
            return self._cache[via]
        out = self._risolvi(via)
        self._cache[via] = out
        return out

    def _risolvi(self, via: str) -> tuple[str | None, str]:
        if not isinstance(via, str) or not via.strip():
            return None, "vuoto"
        chiavi, lv = self.idx.risolvi_nome(via)
        k = "|".join(sorted(chiavi))
        if k in self.note:
            return k, lv
        if via.split(" ")[0].lower() not in PREFISSI_VIA:
            for pref in ("Via", "Viale", "Piazza", "Largo"):
                k2 = _chiave_net(self.idx, f"{pref} {via}")
                if k2 in self.note:
                    return k2, "prefisso"
        k3 = "A:" + (chiave_norm(via) or "")
        if k3 in self.note:
            return k3, "nome indirizzi"
        d = self._der(self._par(via))[0]
        if d and d in self.denom and len(self.denom[d]) == 1:
            return next(iter(self.denom[d])), "denominazione indirizzi"
        return None, "assente"


def carica_indirizzi(percorso, crs: str, idx: IndiceIncroci) -> pd.DataFrame:
    """Indirizzi OSM (addr:street, addr:housenumber) esportati da Overpass in
    CSV (``@id;@lat;@lon;addr:street;addr:housenumber``), JSON o estratto
    .pbf, proiettati e collegati alle vie della rete OSM per nome (anche con
    piccole differenze); le vie non trovate nella rete restano con il proprio
    nome normalizzato (chiave "A:...")."""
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
    chiavi = {}
    for v in ind["street"].unique():
        k = _chiave_net(idx, v)
        chiavi[v] = k if k else "A:" + (chiave_norm(v) or "")
    ind["chiave"] = ind["street"].map(chiavi)
    ind = ind[~ind["chiave"].isin(["", "A:"])]
    out = ind.groupby(["chiave", "civico"]).agg(x=("x", "median"), y=("y", "median"),
                                                nome=("street", "first")).reset_index()
    out["origine"] = "osm"
    return out


def civici_da_incidenti(seg: pd.DataFrame, ris: "RisolutoreVie", periodi) -> pd.DataFrame:
    """(via, civico) -> posizione dagli incidenti con coordinate buone
    (finestre ``periodi``) e a meno di DIST_COERENTE_M dalla via dichiarata:
    mediana delle posizioni."""
    sel = pd.Series(False, index=seg.index)
    for da, a in periodi:
        sel |= seg["data"].between(pd.Timestamp(da), pd.Timestamp(a) if a else seg["data"].max())
    b = seg[sel & seg["rif_tipo"].eq("civico") & seg["coord_coerenti"].fillna(False).astype(bool)
            & seg["x"].notna() & seg["rif_numero"].notna()].copy()
    # Coordinate "di default": lo stesso punto (entro 5 m) per almeno 3 civici
    # diversi della stessa via (es. Via Portuense, 58 civici in un punto).
    cella = (b["x"] / 5).round().astype(int).astype(str) + "_" + (b["y"] / 5).round().astype(int).astype(str)
    n_civ = b.groupby([b["via1"], cella])["rif_numero"].transform("nunique")
    log.info("Civici dagli incidenti: esclusi %d incidenti in punti di default (>= 3 civici nello stesso punto)",
             int((n_civ >= 3).sum()))
    b = b[n_civ < 3]
    b["chiave"] = b["via1"].map(lambda v: ris.chiave(v)[0])
    b = b.dropna(subset=["chiave"])
    b["civico"] = b["rif_numero"].astype(float)
    out = b.groupby(["chiave", "civico"]).agg(x=("x", "median"), y=("y", "median"), nome=("via1", "first"),
                                              n=("x", "size")).reset_index()
    out["origine"] = "incidenti"
    return out


def geocodifica_civici(seg: pd.DataFrame, ind: pd.DataFrame, idx: IndiceIncroci, ris: "RisolutoreVie",
                       righe: pd.Series | None = None, suffisso: str = "",
                       max_salto: int = 60, max_vicino: int = 10) -> pd.DataFrame:
    """Geocoder locale: civico presente -> sua posizione; altrimenti
    interpolazione lungo la via tra i due civici noti piu' vicini per numero
    (prima dello stesso lato, poi di entrambi), se distano al massimo
    ``max_salto`` numeri; altrimenti il civico noto piu' vicino entro
    ``max_vicino`` numeri. Solo sulle ``righe`` indicate (default: tutti i
    civici). Colonne ``x_civ``, ``y_civ``, ``metodo_civico``, ``livello_via``."""
    seg = seg.copy()
    for k in ("x_civ", "y_civ"):
        if k not in seg:
            seg[k] = np.nan
        seg[k] = seg[k].astype(float)
    for k in ("metodo_civico", "livello_via"):
        if k not in seg:
            seg[k] = None
        seg[k] = seg[k].astype(object)
    per_via = {k: g.sort_values("civico") for k, g in ind.groupby("chiave")}
    m = seg["rif_tipo"].eq("civico") & seg["via1"].notna()
    if righe is not None:
        m &= righe
    for via, g in seg[m].groupby("via1"):
        k, livello = ris.chiave(via)
        noti = per_via.get(k) if k else None
        if noti is None or noti.empty:
            continue
        seg.loc[g.index, "livello_via"] = livello
        geom = idx._unione(set(k.split("|"))) if not k.startswith("A:") else None
        massimo = noti["civico"].max()
        for i, num in zip(g.index, g["rif_numero"].astype(float)):
            if num > max(2 * massimo, massimo + 200):
                seg.loc[i, "metodo_civico"] = "civico fuori scala"
                continue
            esatto = noti[noti["civico"] == num]
            if len(esatto):
                seg.loc[i, ["x_civ", "y_civ"]] = [esatto["x"].iloc[0], esatto["y"].iloc[0]]
                seg.loc[i, "metodo_civico"] = ("civico OSM" if esatto["origine"].iloc[0] == "osm"
                                               else "civico da incidenti")
                continue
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
                    seg.loc[i, "metodo_civico"] = "civico vicino" + suffisso
                continue
            a, b = coppia
            t = (num - a["civico"]) / (b["civico"] - a["civico"])
            pa, pb = Point(a["x"], a["y"]), Point(b["x"], b["y"])
            x, y = pa.x + t * (pb.x - pa.x), pa.y + t * (pb.y - pa.y)
            if geom is not None:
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
            seg.loc[i, ["x_civ", "y_civ"]] = [x, y]
            seg.loc[i, "metodo_civico"] = "interpolato" + suffisso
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
    cfg_s = config.get("segmenti", {})
    if p_ind.exists():
        ind = carica_indirizzi(p_ind, config["crs"]["metrico"], idx)
        log.info("Indirizzi OSM: %d civici su %d vie (%d fuori dalla rete OSM)", len(ind),
                 ind["chiave"].nunique(), int(ind["chiave"].str.startswith("A:").sum()))
    else:
        log.warning("Indirizzi OSM non trovati (%s)", p_ind)
        ind = pd.DataFrame(columns=["chiave", "civico", "x", "y", "nome", "origine"])
    note = ind.groupby("chiave")["nome"].first().to_dict()
    ris = RisolutoreVie(idx, note)
    # 1) indirizzi OSM.
    seg = geocodifica_civici(seg, ind, idx, ris)
    # 2) per i civici rimasti: indirizzi OSM + posizioni dei civici dagli
    #    incidenti con coordinate buone (finestre segmenti.periodi_coordinate_buone).
    periodi = cfg_s.get("periodi_coordinate_buone", [["2019-01-01", "2022-03-31"], ["2025-11-01", None]])
    civ_inc = civici_da_incidenti(seg, ris, periodi)
    note.update(civ_inc.groupby("chiave")["nome"].first().to_dict())
    ris2 = RisolutoreVie(idx, note)
    comb = pd.concat([ind, civ_inc[~civ_inc.set_index(["chiave", "civico"]).index.isin(
        ind.set_index(["chiave", "civico"]).index)]], ignore_index=True)
    log.info("Civici dagli incidenti %s: %d (nuovi rispetto a OSM %d)", periodi, len(civ_inc), len(comb) - len(ind))
    rimasti = seg["x_civ"].isna() & seg["metodo_civico"].ne("civico fuori scala")
    seg = geocodifica_civici(seg, comb, idx, ris2, righe=rimasti, suffisso=" (con civici da incidenti)")
    log.info("Abbinamento vie (livello): %s", seg.loc[seg["rif_tipo"].eq("civico"), "livello_via"]
             .value_counts(dropna=False).to_dict())

    seg["usabile_black_spot"] = seg["rif_tipo"].isin(TIPI_USABILI) & seg["x_civ"].notna()

    # Correzioni del singolo incidente dalla dashboard (src/correzioni.py).
    from src import correzioni
    cor = correzioni.leggi(correzioni.percorso(config, RADICE_PROGETTO))
    if len(cor):
        cor = correzioni.in_metrico(cor, config["crs"]["metrico"]).set_index("id_incidente")
        sp = seg["id_incidente"].map(cor["xc"]).notna()
        seg.loc[sp, "x_civ"] = seg.loc[sp, "id_incidente"].map(cor["xc"]).to_numpy()
        seg.loc[sp, "y_civ"] = seg.loc[sp, "id_incidente"].map(cor["yc"]).to_numpy()
        seg.loc[sp, "metodo_civico"] = "correzione manuale"
        seg.loc[sp, "usabile_black_spot"] = True
        esc = seg["id_incidente"].map(cor["escludi"]).fillna(False).astype(bool)
        seg.loc[esc, "metodo_civico"] = "escluso manualmente"
        seg.loc[esc, "usabile_black_spot"] = False
        log.info("Correzioni dalla dashboard lungo le strade: %d spostati, %d esclusi", int(sp.sum()), int(esc.sum()))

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
