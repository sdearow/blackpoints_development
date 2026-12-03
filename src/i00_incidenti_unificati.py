"""Step i00 - Archivio incidenti unificato per l'analisi delle intersezioni.

Unisce due tracciati in un record per incidente:

- **storico** (``data/raw/incidenti/Incidenti_*.csv``, vecchio tracciato,
  caricato con le funzioni di :mod:`src.s00_pulizia_incidenti`) fino a
  ``intersezioni.anno_ultimo_storico``;
- **RSM / Polizia Locale** (``data/raw/incidenti_rsm/*.csv``, nuovo
  tracciato: separatore ``;``, una riga per persona/veicolo, coordinate
  WGS84 con virgola decimale) dagli anni successivi.

Non si applica il filtro di qualita' delle coordinate di s00: per le
intersezioni la posizione viene ricostruita da via1/via2 (step i02), quindi
servono anche gli incidenti con coordinate sbagliate.

Output: ``data/interim/incidenti_unificati.parquet``.
"""

from __future__ import annotations

import glob
import logging
import os
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import RADICE_PROGETTO, carica_config
from src.s00_pulizia_incidenti import (
    carica_incidenti_grezzi,
    parsa_datetime,
    standardizza_colonne,
)

log = logging.getLogger("i00_incidenti_unificati")

COLONNE = ["id_incidente", "fonte", "data", "anno", "via1", "via2",
           "localizzazione", "all_intersezione", "semaforizzata_dichiarata",
           "n_morti", "n_feriti", "natura_incidente", "coinvolge_pedoni",
           "confermato", "x", "y"]


def _localizzazione(serie: pd.Series) -> pd.Series:
    s = serie.fillna("").astype(str).str.lower()
    out = pd.Series("altro", index=s.index)
    out[s.str.contains("prossim")] = "in_prossimita"
    out[s.str.contains("corrispondenza")] = "in_corrispondenza"
    out[s.str.contains("specificare")] = "da_specificare"
    out[s.str.contains("intersezione")] = "intersezione"
    return out


def _vuoto_a_nan(serie: pd.Series) -> pd.Series:
    s = serie.astype("string").str.strip()
    return s.where(s.notna() & (s != ""), pd.NA)


def _proietta(x: pd.Series, y: pd.Series, crs_da: str, crs_a: str):
    ok = x.notna() & y.notna()
    out_x = pd.Series(np.nan, index=x.index)
    out_y = pd.Series(np.nan, index=x.index)
    if ok.any():
        pts = gpd.GeoSeries(gpd.points_from_xy(x[ok], y[ok]), crs=crs_da).to_crs(crs_a)
        out_x[ok] = pts.x.to_numpy()
        out_y[ok] = pts.y.to_numpy()
    return out_x, out_y


def carica_storico(config: dict[str, Any], anno_inizio: int, anno_fine: int) -> pd.DataFrame:
    """Vecchio tracciato, un record per incidente (dedup di s00)."""
    df = carica_incidenti_grezzi(config)
    df = standardizza_colonne(df)
    df = parsa_datetime(df)
    df = df[df["anno"].between(anno_inizio, anno_fine)].copy()

    out = pd.DataFrame(index=df.index)
    out["id_incidente"] = "S" + df["id_incidente"].astype(str)
    out["fonte"] = "storico"
    out["data"] = df["data_ora"].dt.normalize()
    out["anno"] = df["anno"].astype(int)
    out["via1"] = _vuoto_a_nan(df["strada1"])
    out["via2"] = _vuoto_a_nan(df["strada2"])
    loc = df.get("localizzazione2", pd.Series("", index=df.index))
    out["localizzazione"] = _localizzazione(loc)
    out["semaforizzata_dichiarata"] = loc.fillna("").str.lower().str.contains("semaforizzata")
    out["n_morti"] = df["n_morti"].fillna(0).astype(int)
    out["n_feriti"] = df["n_feriti"].fillna(0).astype(int)
    out["natura_incidente"] = df.get("natura_incidente")
    out["coinvolge_pedoni"] = out["natura_incidente"].fillna("").str.contains(
        "pedon", case=False)
    out["confermato"] = pd.NA
    out["x"], out["y"] = _proietta(df["x"], df["y"], config["crs"]["dato_incidenti"],
                                   config["crs"]["metrico"])
    return out


def carica_rsm(config: dict[str, Any], anno_inizio: int) -> pd.DataFrame:
    """Nuovo tracciato RSM: aggrega le righe persona/veicolo per Protocollo."""
    cfg = config["intersezioni"]
    pattern = str(RADICE_PROGETTO / cfg["incidenti_rsm_dir"] / cfg["incidenti_rsm_glob"])
    parti = []
    for f in sorted(glob.glob(pattern)):
        # index_col=False: le righe hanno un ';' finale che l'intestazione
        # non ha, senza il quale pandas scala le colonne di una posizione
        # (il campo vuoto in piu' viene scartato: avviso atteso).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)
            d = pd.read_csv(f, sep=";", dtype=str, encoding="utf-8",
                            keep_default_na=False, index_col=False)
        d["_file"] = os.path.basename(f)
        parti.append(d)
        log.info("Lettura %s: %d righe", os.path.basename(f), len(d))
    if not parti:
        raise FileNotFoundError(f"Nessun file RSM trovato con {pattern}")
    righe = pd.concat(parti, ignore_index=True)

    pedoni = (righe["TipoPersona"].str.strip().str.lower() == "pedone").groupby(
        righe["Protocollo"]).any()
    # Gli stessi protocolli compaiono in file con periodi sovrapposti.
    df = righe.drop_duplicates("Protocollo").set_index("Protocollo", drop=False)
    log.info("RSM: %d righe, %d incidenti distinti", len(righe), len(df))

    out = pd.DataFrame(index=df.index)
    out["id_incidente"] = "R" + df["Protocollo"].astype(str)
    out["fonte"] = "rsm"
    out["data"] = pd.to_datetime(df["DataIncidente"], format="%d/%m/%Y", errors="coerce")
    out = out[out["data"].dt.year >= anno_inizio]
    df = df.loc[out.index]
    out["anno"] = out["data"].dt.year.astype(int)
    out["via1"] = _vuoto_a_nan(df["STRADA1"])
    out["via2"] = _vuoto_a_nan(df["STRADA2"])
    out["localizzazione"] = _localizzazione(df["Localizzazione2"])
    out["semaforizzata_dichiarata"] = df["Localizzazione2"].str.lower().str.contains("semaforizzata")
    num = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)  # noqa: E731
    out["n_morti"] = num("NUM_MORTI")
    out["n_feriti"] = num("NUM_FERITI")
    out["natura_incidente"] = _vuoto_a_nan(df["NaturaIncidente"])
    out["coinvolge_pedoni"] = (
        out["natura_incidente"].fillna("").str.contains("pedon", case=False)
        | pedoni.reindex(out.index).fillna(False).astype(bool))
    out["confermato"] = df["Confermato"]
    lat = pd.to_numeric(df["Latitudine"].str.replace(",", "."), errors="coerce")
    lon = pd.to_numeric(df["Longitudine"].str.replace(",", "."), errors="coerce")
    fuori = ~(lat.between(41.5, 42.3) & lon.between(12.1, 13.0))
    lat[fuori] = np.nan
    lon[fuori] = np.nan
    out["x"], out["y"] = _proietta(lon, lat, "EPSG:4326", config["crs"]["metrico"])
    return out.reset_index(drop=True)


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    inizio = pd.Timestamp(cfg["data_inizio"])
    ultimo_storico = int(cfg["anno_ultimo_storico"])

    rif_da, rif_a = cfg.get("anni_coordinate_affidabili_storico", [inizio.year, inizio.year - 1])
    storico_tutto = carica_storico(config, min(int(rif_da), inizio.year), ultimo_storico)
    storico = storico_tutto[storico_tutto["anno"] >= inizio.year]
    rif = storico_tutto[storico_tutto["anno"].between(int(rif_da), int(rif_a))
                        & (storico_tutto["localizzazione"] == "intersezione")
                        & storico_tutto["via1"].notna() & storico_tutto["via2"].notna()
                        & storico_tutto["x"].notna()]
    out_rif = RADICE_PROGETTO / cfg["paths"]["riferimento_posizioni"]
    out_rif.parent.mkdir(parents=True, exist_ok=True)
    rif[["id_incidente", "anno", "via1", "via2", "x", "y"]].to_parquet(out_rif, index=False)
    log.info("Posizioni di riferimento %s-%s (incidenti all'intersezione): %d",
             rif_da, rif_a, len(rif))
    rsm = carica_rsm(config, ultimo_storico + 1)
    df = pd.concat([storico, rsm], ignore_index=True)
    df["all_intersezione"] = ((df["localizzazione"] == "intersezione")
                              & df["via1"].notna() & df["via2"].notna())
    df = df[COLONNE]
    df = df[df["data"] >= inizio]
    if cfg.get("data_fine"):
        df = df[df["data"] <= pd.Timestamp(cfg["data_fine"])]

    log.info("Incidenti unificati: %d (storico %d, rsm %d)", len(df),
             int((df["fonte"] == "storico").sum()), int((df["fonte"] == "rsm").sum()))
    log.info("  per anno: %s", df.groupby("anno").size().to_dict())
    log.info("  all'intersezione con via1+via2: %d", int(df["all_intersezione"].sum()))
    log.info("  periodo: %s -> %s", df["data"].min().date(), df["data"].max().date())

    out = RADICE_PROGETTO / cfg["paths"]["incidenti"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("Salvato %s", out)


if __name__ == "__main__":
    main(carica_config())
