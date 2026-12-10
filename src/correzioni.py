"""Correzioni manuali della posizione dei singoli incidenti.

Si fanno dalla dashboard (scheda Classifiche, "Correggi posizioni") e si
salvano in ``intersezioni.correzioni_incidenti`` (CSV, una riga per
incidente: id_incidente, lat, lon, escludi, nota, sito, data_modifica).

Gli step le applicano cosi':

- i02: l'incidente spostato viene assegnato all'incrocio piu' vicino entro
  ``raggio_assegnazione_m``, senza guardare i nomi delle vie; se non c'e' un
  incrocio cosi' vicino resta lungo la strada. Con ``escludi`` non viene
  assegnato a nessun incrocio;
- t00: lungo le strade la posizione corretta sostituisce quella del civico
  e l'incidente entra nei tratti; con ``escludi`` resta fuori.

Dopo aver corretto, si rilancia ``run_pipeline_correzioni``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

COLONNE = ["id_incidente", "lat", "lon", "escludi", "nota", "sito", "data_modifica"]


def percorso(config: dict, radice: Path) -> Path:
    rel = config["intersezioni"].get("correzioni_incidenti", "data/raw/correzioni_incidenti.csv")
    return radice / rel


def leggi(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame(columns=COLONNE)
    d = pd.read_csv(p, dtype={"id_incidente": str, "nota": str, "sito": str, "data_modifica": str})
    for c in COLONNE:
        if c not in d:
            d[c] = np.nan
    d["escludi"] = d["escludi"].astype(str).str.lower().isin(["si", "sì", "1", "true"])
    return d[COLONNE].drop_duplicates("id_incidente", keep="last")


def scrivi(p: Path, d: pd.DataFrame) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    d = d.copy()
    d["escludi"] = np.where(d["escludi"].astype(bool), "si", "")
    tmp = p.with_suffix(".tmp")
    d[COLONNE].to_csv(tmp, index=False)
    tmp.replace(p)


def aggiungi(p: Path, ids: list[str], lat: float | None, lon: float | None,
             escludi: bool, nota: str, sito: str) -> int:
    """Salva (o sostituisce) le correzioni per gli incidenti ``ids``."""
    d = leggi(p)
    ora = datetime.now().strftime("%Y-%m-%d %H:%M")
    nuove = pd.DataFrame({"id_incidente": ids, "lat": np.nan if escludi else lat,
                          "lon": np.nan if escludi else lon, "escludi": escludi,
                          "nota": nota or "", "sito": sito or "", "data_modifica": ora})
    d = pd.concat([d[~d["id_incidente"].isin(ids)], nuove], ignore_index=True)
    scrivi(p, d)
    return len(nuove)


def rimuovi(p: Path, ids: list[str]) -> int:
    d = leggi(p)
    n = int(d["id_incidente"].isin(ids).sum())
    if n:
        scrivi(p, d[~d["id_incidente"].isin(ids)])
    return n


def in_metrico(d: pd.DataFrame, crs: str) -> pd.DataFrame:
    """Aggiunge xc, yc (CRS metrico) alle correzioni con posizione."""
    d = d.copy()
    d["xc"] = np.nan
    d["yc"] = np.nan
    ok = ~d["escludi"] & d["lat"].notna() & d["lon"].notna()
    if ok.any():
        p = gpd.GeoSeries(gpd.points_from_xy(d.loc[ok, "lon"].astype(float), d.loc[ok, "lat"].astype(float)),
                          crs="EPSG:4326").to_crs(crs)
        d.loc[ok, "xc"], d.loc[ok, "yc"] = p.x.to_numpy(), p.y.to_numpy()
    return d
