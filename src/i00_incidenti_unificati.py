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
import re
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
           "confermato", "rif_campo", "rif_testo", "rif_tipo", "rif_numero", "x", "y"]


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


_RE_CIVICO = re.compile(r"(?:\bciv(?:ico)?\.?|\bn\.|\bnr\.?|\bnumero)\s*(\d{1,5})", re.I)
_RE_VIA_NUMERO = re.compile(r"^\s*(?:via|viale|piazza|largo|lungotevere|circonvallazione|corso|piazzale)\b[^\d]{2,60}?\s(\d{1,5})\b", re.I)
_RE_KM = re.compile(r"\bkm\.?\s*\d|chilometr", re.I)
_RE_PALO = re.compile(r"\bpalo\b", re.I)


def classifica_riferimento(out: pd.DataFrame) -> pd.DataFrame:
    """Tipo di riferimento lungo la via per gli incidenti non all'intersezione.

    ``rif_tipo``: civico | palo | chilometrica | descrittiva | nessuno (e
    ``intersezione`` per quelli all'intersezione); ``rif_numero``: civico,
    numero del palo o chilometrica. Il campo strutturato (storico strada02,
    RSM Corrispondenza) prevale; se e' vuoto si legge il testo libero
    (``Civ 169``, ``Prossimita' civico 280``, ``Via Casilina 1214``)."""
    campo = out["rif_campo"].fillna("").astype(str).str.lower()
    testo = out["rif_testo"].fillna("").astype(str)
    num = pd.to_numeric(out["rif_numero_raw"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    tipo = pd.Series("nessuno", index=out.index, dtype=object)
    numero = pd.Series(np.nan, index=out.index)
    m_civ = campo.str.contains("civico")
    m_palo = campo.str.contains("palo")
    m_km = campo.str.contains("chilometr")
    tipo[m_civ & (num > 0)] = "civico"
    tipo[m_palo] = "palo"
    tipo[m_km] = "chilometrica"
    numero[m_civ | m_palo | m_km] = num[m_civ | m_palo | m_km]
    # Campo strutturato vuoto (o civico senza numero): testo libero.
    resto = (tipo == "nessuno") & (testo.str.strip() != "")
    civ_t = testo.str.extract(_RE_CIVICO)[0]
    via_t = testo.str.extract(_RE_VIA_NUMERO)[0]
    n_t = pd.to_numeric(civ_t.fillna(via_t), errors="coerce")
    km_t = testo.str.contains(_RE_KM)
    palo_t = testo.str.contains(_RE_PALO)
    sel = resto & n_t.gt(0) & ~km_t & ~palo_t
    tipo[sel], numero[sel] = "civico", n_t[sel]
    tipo[resto & ~sel & km_t] = "chilometrica"
    tipo[resto & ~sel & ~km_t & palo_t] = "palo"
    tipo[resto & (tipo == "nessuno")] = "descrittiva"
    # Senza riferimento lungo la via ma con una seconda via: vicino a un
    # incrocio ("in prossimita'" / "in corrispondenza" di via2).
    tipo[(tipo == "nessuno") & out["via2"].notna()] = "vicino_incrocio"
    tipo[out["localizzazione"] == "intersezione"] = "intersezione"
    out = out.copy()
    out["rif_tipo"] = tipo
    out["rif_numero"] = numero
    return out.drop(columns=["rif_numero_raw"])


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
    # Riferimento lungo la via (incidenti non all'intersezione): tipo
    # ("del civico n.", "del palo della luce n.", "della chilometrica"),
    # numero (nel campo chilometrica per tutti i tipi) e testo libero.
    out["rif_campo"] = df.get("strada02")
    out["rif_numero_raw"] = df.get("chilometrica")
    out["rif_testo"] = df.get("da_specificare")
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
    corr = df["Corrispondenza"].fillna("")
    out["rif_campo"] = _vuoto_a_nan(corr)
    out["rif_numero_raw"] = np.where(corr.str.lower().str.contains("chilometr"), df["Chilometrica"],
                                     np.where(df["Civico"].str.strip() != "", df["Civico"], df["Chilometrica"]))
    out["rif_testo"] = _vuoto_a_nan(df["DaSpecificare"])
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
    storico_tutto = classifica_riferimento(
        carica_storico(config, min(int(rif_da), inizio.year), ultimo_storico))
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
    # Posizioni 2005-2013 degli incidenti riferiti a un civico: base per
    # ricollocare sui civici gli incidenti degli anni con coordinate incerte.
    civ = storico_tutto[storico_tutto["anno"].between(int(rif_da), int(rif_a))
                        & (storico_tutto["rif_tipo"] == "civico")
                        & storico_tutto["via1"].notna() & storico_tutto["x"].notna()]
    civ[["id_incidente", "anno", "via1", "rif_numero", "x", "y"]].to_parquet(
        out_rif.with_name("posizioni_riferimento_civici.parquet"), index=False)
    log.info("Posizioni di riferimento %s-%s (incidenti a un civico): %d", rif_da, rif_a, len(civ))
    rsm = classifica_riferimento(carica_rsm(config, ultimo_storico + 1))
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
    log.info("  riferimento lungo la via: %s", df["rif_tipo"].value_counts().to_dict())
    log.info("  periodo: %s -> %s", df["data"].min().date(), df["data"].max().date())

    out = RADICE_PROGETTO / cfg["paths"]["incidenti"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("Salvato %s", out)


if __name__ == "__main__":
    main(carica_config())
