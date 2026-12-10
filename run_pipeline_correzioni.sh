#!/usr/bin/env bash
# Applica le correzioni fatte nella dashboard (data/raw/correzioni_incidenti.csv):
# i02 e t00, poi modello, controlli e classifiche per ogni periodo.
set -euo pipefail
cd "$(dirname "$0")"
for s in src.i02_assegnazione_intersezioni src.t00_incidenti_segmenti; do
  echo "Esecuzione: $s"; python -m "$s"
done
for p in $(python -c "from src.config import carica_config; print(' '.join(carica_config()['intersezioni']['periodi']))"); do
  for s in src.i03_spf_eb_intersezioni src.i04_valutazione_calibrazione src.i06_controllo_assegnazione \
           src.i05_verifica_priorita src.t01_cluster_segmenti src.t02_spf_segmenti src.c01_classifiche_combinate; do
    echo "Esecuzione: $s [periodo $p]"; BP_PERIODO="$p" python -m "$s"
  done
done
