#!/usr/bin/env bash
# Pipeline Black Point Roma - analisi delle intersezioni (vedi .bat).
# Gli step i03-i05 girano per ogni periodo di intersezioni.periodi
# (config.yaml): i risultati dei periodi diversi da "completo" hanno il nome
# del periodo in coda al file.
set -euo pipefail
cd "$(dirname "$0")"
for step in src.s01_preparazione_rete src.i00_incidenti_unificati \
            src.i01_intersezioni_osm src.i02_assegnazione_intersezioni \
            src.t00_incidenti_segmenti; do
  echo "=== $step ==="
  python3 -m "$step"
done
for periodo in $(python3 -c "from src.config import carica_config; print(' '.join(carica_config()['intersezioni']['periodi']))"); do
  for step in src.i03_spf_eb_intersezioni src.i04_valutazione_calibrazione \
              src.i06_controllo_assegnazione src.i05_verifica_priorita \
              src.t01_cluster_segmenti src.t02_spf_segmenti \
              src.c01_classifiche_combinate; do
    echo "=== $step (periodo $periodo) ==="
    BP_PERIODO="$periodo" python3 -m "$step"
  done
done
echo "Pipeline intersezioni completata: data/processed/priorita_intersezioni*.gpkg"
