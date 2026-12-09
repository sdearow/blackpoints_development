@echo off
REM ============================================================
REM  Pipeline Black Point Roma - ANALISI DELLE INTERSEZIONI
REM  Doppio click su questo file, oppure dal terminale:
REM      run_pipeline_intersezioni
REM
REM  Dati richiesti:
REM    data\raw\incidenti\Incidenti_*.csv      (storico, fino al 2023)
REM    data\raw\incidenti_rsm\*.csv            (tracciato RSM, dal 2024)
REM    data\raw\osm\rete_osm_Roma.geojson      (rete OpenStreetMap)
REM    data\raw\rete_tomtom.gpkg, semafori.gpkg, PGTU (per s01)
REM ============================================================

SETLOCAL ENABLEDELAYEDEXPANSION
cd /d "%~dp0"

echo.
echo  ============================================================
echo   Black Point Roma - Pipeline intersezioni
echo  ============================================================
echo.

python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERRORE] Python non trovato nel PATH.
    pause
    exit /b 1
)

echo  Verifica dipendenze...
python -m pip install -r requirements.txt --quiet
IF ERRORLEVEL 1 (
    echo [ERRORE] Installazione dipendenze fallita.
    echo          Esegui manualmente: python -m pip install -r requirements.txt
    pause
    exit /b 1
)

REM s01: rete TomTom (flussi) e catasto semafori preparati.
REM i00: incidenti unificati 2019-2026 (storico + RSM).
REM i01: intersezioni dalla rete OSM.
REM i02: ricollocazione per via1/via2 e assegnazione alle intersezioni.
REM i03: SPF, Empirical Bayes, priorita'.
REM t02: SPF dei segmenti stradali (rete TomTom) ed eccesso EPDO degli ambiti.
REM c01: classifiche combinate intersezioni + tratti di strada (utenti vulnerabili).
REM t00: incidenti lungo le strade e geocodifica dei civici (indirizzi OSM). t01: ambiti lungo la via.
REM i04: valutazione della calibrazione. i06: controllo dell'assegnazione con le coordinate affidabili. i05: lista e verifica.
SET STEPS=src.s01_preparazione_rete src.i00_incidenti_unificati src.i01_intersezioni_osm src.i02_assegnazione_intersezioni src.t00_incidenti_segmenti
SET STEPS_PERIODO=src.i03_spf_eb_intersezioni src.i04_valutazione_calibrazione src.i06_controllo_assegnazione src.i05_verifica_priorita src.t01_cluster_segmenti src.t02_spf_segmenti src.c01_classifiche_combinate

FOR %%S IN (%STEPS%) DO (
    echo.
    echo   Esecuzione: %%S
    python -m %%S
    IF ERRORLEVEL 1 GOTO :errore
    echo   [OK] %%S completato.
)

REM Gli step i03-i05 girano per ogni periodo di intersezioni.periodi (config.yaml).
FOR /F "usebackq delims=" %%P IN (`python -c "from src.config import carica_config; print(chr(10).join(carica_config()['intersezioni']['periodi']))"`) DO (
    SET BP_PERIODO=%%P
    FOR %%S IN (%STEPS_PERIODO%) DO (
        echo.
        echo   Esecuzione: %%S  [periodo %%P]
        python -m %%S
        IF ERRORLEVEL 1 GOTO :errore
    )
)
SET BP_PERIODO=


echo.
echo  ============================================================
echo   Pipeline intersezioni completata.
echo   Risultati: data\processed\priorita_intersezioni.gpkg
echo   Diagnostica SPF: reports\diagnostica_spf_intersezioni.csv
echo   Per la dashboard: run_dashboard
echo  ============================================================
echo.
pause
exit /b 0

:errore
echo.
echo [ERRORE] Uno step ha restituito un errore. Pipeline interrotta.
pause
exit /b 1
