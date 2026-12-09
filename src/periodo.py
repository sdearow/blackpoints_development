"""Periodo di analisi delle intersezioni (step i03-i06).

I periodi sono definiti in ``intersezioni.periodi`` (config.yaml), con
``data_inizio`` / ``data_fine`` oppure ``ultimi_anni`` (gli ultimi N anni fino
all'ultimo incidente disponibile). Il periodo usato e' ``intersezioni.periodo``
oppure, se impostata, la variabile d'ambiente ``BP_PERIODO``:

    BP_PERIODO=ultimi_3_anni python -m src.i03_spf_eb_intersezioni

Lettura e assegnazione degli incidenti (i00-i02) non dipendono dal periodo.
I risultati del periodo ``completo`` hanno i nomi di sempre; quelli degli
altri periodi hanno il nome del periodo in coda (es.
``priorita_intersezioni_ultimi_3_anni.gpkg``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

PREDEFINITO = "completo"


def nome_periodo(config: dict[str, Any]) -> str:
    return os.environ.get("BP_PERIODO") or config["intersezioni"].get("periodo", PREDEFINITO)


def date_periodo(config: dict[str, Any], ultimo_dato: pd.Timestamp) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """(nome, inizio, fine) del periodo attivo."""
    cfg = config["intersezioni"]
    nome = nome_periodo(config)
    periodi = cfg.get("periodi") or {PREDEFINITO: {"data_inizio": cfg["data_inizio"],
                                                   "data_fine": cfg.get("data_fine")}}
    if nome not in periodi:
        raise KeyError(f"Periodo '{nome}' non definito in intersezioni.periodi: {list(periodi)}")
    p = periodi[nome] or {}
    fine = pd.Timestamp(p["data_fine"]) if p.get("data_fine") else pd.Timestamp(ultimo_dato)
    if p.get("ultimi_anni"):
        inizio = fine - pd.DateOffset(years=int(p["ultimi_anni"])) + pd.Timedelta(days=1)
    else:
        inizio = pd.Timestamp(p.get("data_inizio") or cfg["data_inizio"])
    inizio = max(inizio, pd.Timestamp(cfg["data_inizio"]))
    return nome, inizio.normalize(), fine.normalize()


def con_periodo(percorso: Path, nome: str) -> Path:
    """Percorso di un risultato per il periodo ``nome``."""
    percorso = Path(percorso)
    if nome == PREDEFINITO:
        return percorso
    return percorso.with_name(f"{percorso.stem}_{nome}{percorso.suffix}")
