#!/usr/bin/env bash
# Pipeline Black Point Roma - analisi delle intersezioni (vedi .bat).
set -euo pipefail
cd "$(dirname "$0")"
for step in src.s01_preparazione_rete src.i00_incidenti_unificati \
            src.i01_intersezioni_osm src.i02_assegnazione_intersezioni \
            src.i03_spf_eb_intersezioni src.i04_valutazione_calibrazione \
            src.i06_controllo_assegnazione src.i05_verifica_priorita; do
  echo "=== $step ==="
  python3 -m "$step"
done
echo "Pipeline intersezioni completata: data/processed/priorita_intersezioni.gpkg"
