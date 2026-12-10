"""Step t01 - Ambiti incidentali lungo le strade (cluster lungo la via).

Usa solo gli incidenti lungo le strade geocodificati sul civico (t00,
``usabile_black_spot``). Ogni incidente e' proiettato sulla sua via (rete
OSM, per nome): un ambito e' un tratto continuo della stessa via in cui gli
incidenti consecutivi distano al massimo ``segmenti.distanza_max_m``, con
almeno ``segmenti.min_incidenti`` incidenti. A differenza di un cluster nello
spazio, non unisce vie parallele o incroci vicini.

Per ogni ambito: geometria (tratto di via, con 10 m oltre il primo e l'ultimo
incidente), lunghezza, incidenti, mortali, feriti, pedoni, EPDO, EPDO pedoni,
incidenti per 100 m, incidenti per anno. Classifiche: incidenti, EPDO,
EPDO pedoni.

Output: ``data/processed/ambiti_segmenti.gpkg`` (layer ``ambiti``),
``data/processed/classifiche_segmenti.parquet``,
``reports/ambiti_segmenti.xlsx``. Il periodo e' quello di src/periodo.py.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import linemerge, substring

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo
from src.utils.incroci import IndiceIncroci

log = logging.getLogger("t01_cluster_segmenti")
MARGINE_M = 10.0


def proietta_sulle_vie(inc: pd.DataFrame, idx: IndiceIncroci) -> pd.DataFrame:
    """Per ogni incidente: via (chiave), tratto continuo della via (parte) e
    posizione lungo il tratto (m)."""
    righe = []
    parti_via = {}
    for via, g in inc.groupby("via1"):
        chiavi, _ = idx.risolvi_nome(via)
        if not chiavi:
            continue
        k = "|".join(sorted(chiavi))
        if k not in parti_via:
            u = idx._unione(chiavi)
            m = linemerge(u) if u.geom_type == "MultiLineString" else u
            parti_via[k] = list(m.geoms) if m.geom_type == "MultiLineString" else [m]
        parti = parti_via[k]
        for i, x, y in zip(g.index, g["x_civ"], g["y_civ"]):
            p = Point(x, y)
            j = int(np.argmin([l.distance(p) for l in parti]))
            mp = parti[j].project(p)
            righe.append((i, k, j, mp, parti[j].distance(p), mp < 1 or mp > parti[j].length - 1))
    pos = pd.DataFrame(righe, columns=["idx", "chiave_via", "parte", "m", "dist_civico_via_m",
                                       "in_fondo_al_tratto"]).set_index("idx")
    return inc.join(pos, how="inner"), parti_via


def _dividi(m: np.ndarray, lunghezza_max: float) -> list[np.ndarray]:
    """Divide un gruppo ordinato per posizione nel distacco piu' grande finche'
    ogni parte e' lunga al massimo ``lunghezza_max``."""
    if len(m) < 2 or m[-1] - m[0] <= lunghezza_max:
        return [np.arange(len(m))]
    j = int(np.argmax(np.diff(m))) + 1
    sx, dx = _dividi(m[:j], lunghezza_max), _dividi(m[j:], lunghezza_max)
    return sx + [p + j for p in dx]


def cluster_lungo_via(inc: pd.DataFrame, parti_via: dict, distanza_max: float,
                      min_incidenti: int, pesi: dict[str, float],
                      lunghezza_max: float = 300.0) -> gpd.GeoDataFrame:
    inc = inc.sort_values(["chiave_via", "parte", "m"])
    nuovo = (inc["chiave_via"] != inc["chiave_via"].shift()) | (inc["parte"] != inc["parte"].shift()) \
        | (inc["m"].diff() > distanza_max)
    gruppo = nuovo.cumsum().to_numpy()
    # Catene troppo lunghe (vie trafficate su 8 anni) divise nel distacco
    # piu' grande.
    out = np.empty(len(inc), dtype=int)
    nid = 0
    mm = inc["m"].to_numpy()
    for g in np.unique(gruppo):
        pos = np.flatnonzero(gruppo == g)
        for parte in _dividi(mm[pos], lunghezza_max):
            out[pos[parte]] = nid
            nid += 1
    inc["gruppo"] = out
    mortale = inc["n_morti"] > 0
    ferito = (inc["n_feriti"] > 0) & ~mortale
    ped = inc["coinvolge_pedoni"].fillna(False).astype(bool)
    peso = np.select([mortale, ferito], [pesi["mortale"], pesi["feriti"]], pesi["solo_danni"])
    inc = inc.assign(mortale=mortale, ferito=ferito, ped=ped, epdo=peso, epdo_ped=np.where(ped, peso, 0))
    righe = []
    for gid, g in inc.groupby("gruppo"):
        if len(g) < min_incidenti:
            continue
        linea = parti_via[g["chiave_via"].iloc[0]][int(g["parte"].iloc[0])]
        a, b = max(g["m"].min() - MARGINE_M, 0), min(g["m"].max() + MARGINE_M, linea.length)
        geom = substring(linea, a, b)
        righe.append({
            "id_ambito": int(gid), "via": g["via1"].mode().iloc[0], "chiave_via": g["chiave_via"].iloc[0],
            "da_m": round(a), "a_m": round(b), "lunghezza_m": round(b - a, 1),
            "civici": f"{int(g['rif_numero'].min())}-{int(g['rif_numero'].max())}",
            "n_incidenti": len(g), "n_mortali": int(g["mortale"].sum()), "n_feriti": int(g["ferito"].sum()),
            "n_pedoni": int(g["ped"].sum()), "EPDO": int(g["epdo"].sum()), "EPDO_pedoni": int(g["epdo_ped"].sum()),
            "incidenti_per_100m": round(100 * len(g) / max(b - a, 20), 2),
            # Civici troppo distanti per numero rispetto alla lunghezza del
            # tratto: numerazione OSM incoerente o vie omonime da verificare.
            "verifica": ("da controllare" if (g["rif_numero"].max() - g["rif_numero"].min())
                         > max(100, 2 * (b - a)) else "ok"),
            **{f"inc_{a_}": int((g["anno"] == a_).sum()) for a_ in sorted(inc["anno"].unique())},
            "geometry": geom,
        })
    amb = gpd.GeoDataFrame(righe, geometry="geometry", crs=None)
    # Incidenti di ogni ambito (per la mappa della dashboard).
    inc_amb = inc.loc[inc["gruppo"].isin(amb["id_ambito"] if len(amb) else []),
                      ["id_incidente", "gruppo"]].rename(columns={"gruppo": "id_ambito"})
    return amb, inc_amb


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from src.i01_intersezioni_osm import carica_osm

    cfg_s = config.get("segmenti", {})
    crs = config["crs"]["metrico"]
    seg = pd.read_parquet(RADICE_PROGETTO / "data" / "interim" / "incidenti_segmenti.parquet")
    periodo, inizio, fine = date_periodo(config, seg["data"].max())
    seg = seg[seg["data"].between(inizio, fine)]
    usa = seg[seg["usabile_black_spot"].fillna(False).astype(bool)]
    log.info("Periodo %s: incidenti lungo le strade %d, geocodificati sul civico %d (%.0f%%)",
             periodo, len(seg), len(usa), 100 * len(usa) / max(len(seg), 1))
    if usa.empty:
        log.warning("Nessun incidente geocodificato: eseguire t00 con gli indirizzi OSM.")
        return

    osm = carica_osm(RADICE_PROGETTO / config["intersezioni"]["rete_osm"], crs)
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)
    inc, parti_via = proietta_sulle_vie(usa, idx)
    # Posizione geocodificata lontana dalla via dichiarata (civico di
    # un'omonima o della via sbagliata): proiettata finirebbe in fondo al
    # tratto e creerebbe ambiti fittizi.
    # Gli edifici possono essere arretrati (consolari): fino a 150 m la
    # proiezione sulla via e' corretta; oltre 50 m e' sospetta solo se cade
    # in fondo al tratto di via.
    lontani = (inc["dist_civico_via_m"] > 150) | ((inc["dist_civico_via_m"] > 50) & inc["in_fondo_al_tratto"])
    log.info("Incidenti con civico lontano dalla via (oltre 150 m, o oltre 50 m in fondo al tratto): %d (esclusi)",
             int(lontani.sum()))
    inc = inc[~lontani]
    amb, inc_amb = cluster_lungo_via(inc, parti_via, float(cfg_s.get("distanza_max_m", 50)),
                            int(cfg_s.get("min_incidenti", 5)), config["epdo"]["pesi"],
                            float(cfg_s.get("lunghezza_max_m", 300)))
    amb = amb.set_crs(crs)
    log.info("Ambiti: %d (incidenti negli ambiti %d su %d geocodificati)", len(amb),
             int(amb["n_incidenti"].sum()) if len(amb) else 0, len(inc))

    # Utenti vulnerabili: pedoni pesati come nelle intersezioni (i03).
    fattore = float(config.get("vulnerabili", {}).get("fattore_pedoni", 5))
    amb["EPDO_vulnerabile"] = amb["EPDO"] + (fattore - 1) * amb["EPDO_pedoni"]
    for nome, ordine in [("incidenti", ["n_incidenti", "EPDO"]), ("EPDO", ["EPDO", "n_incidenti"]),
                         ("vulnerabile", ["EPDO_vulnerabile", "EPDO"]),
                         ("pedoni_EPDO", ["EPDO_pedoni", "n_pedoni", "EPDO"]),
                         ("densita", ["incidenti_per_100m", "n_incidenti"])]:
        d = amb.sort_values(ordine, ascending=False, kind="stable")
        if nome == "pedoni_EPDO":
            d = d[d["EPDO_pedoni"] > 0]
        amb[f"rango_{nome}"] = amb["id_ambito"].map(dict(zip(d["id_ambito"], range(1, len(d) + 1))))
    wgs = amb.to_crs("EPSG:4326")
    c = amb.geometry.interpolate(0.5, normalized=True).to_crs("EPSG:4326")
    amb["lat"], amb["lon"] = c.y.round(6).to_numpy(), c.x.round(6).to_numpy()
    amb["coords"] = [list(map(list, np.round(np.asarray(g.coords)[:, :2], 6))) for g in wgs.geometry]
    amb["periodo"] = f"{periodo} ({inizio.date()} - {fine.date()})"

    if inc_amb is not None:
        inc_amb.to_parquet(con_periodo(RADICE_PROGETTO / "data" / "processed" / "incidenti_ambiti.parquet", periodo),
                           index=False)
    out = con_periodo(RADICE_PROGETTO / "data" / "processed" / "ambiti_segmenti.gpkg", periodo)
    if out.exists():
        out.unlink()
    amb.drop(columns=["coords"]).to_file(out, driver="GPKG", layer="ambiti")
    amb.drop(columns="geometry").to_parquet(
        con_periodo(RADICE_PROGETTO / "data" / "processed" / "classifiche_segmenti.parquet", periodo), index=False)
    rep = con_periodo(RADICE_PROGETTO / "reports" / "ambiti_segmenti.xlsx", periodo)
    with pd.ExcelWriter(rep) as xw:
        for nome in ["incidenti", "EPDO", "pedoni_EPDO", "vulnerabile", "densita"]:
            col = f"rango_{nome}"
            d = amb[amb[col].notna()].sort_values(col).drop(columns=["geometry", "coords"])
            d[[col] + [c for c in d.columns if c != col]].head(500).to_excel(xw, sheet_name=nome, index=False)
    log.info("Salvati %s, %s", out, rep)


if __name__ == "__main__":
    main(carica_config())
