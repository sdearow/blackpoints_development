@echo off
REM Copia i dati non presenti nel repository (data\raw) dalla cartella del
REM progetto precedente a questa cartella. Mettere questo file nella cartella
REM del nuovo progetto (quella con run_pipeline_intersezioni.bat) e lanciarlo.
setlocal
cd /d "%~dp0"

set "VECCHIA=C:\Users\mcastiglione\Desktop\RSM\blackpoints_development"
if not exist "%VECCHIA%\data\raw" (
    echo Cartella del progetto precedente non trovata: %VECCHIA%
    set /p "VECCHIA=Incolla il percorso della cartella del progetto precedente: "
)
if not exist "%VECCHIA%\data\raw" (
    echo [ERRORE] Non trovo "%VECCHIA%\data\raw".
    pause
    exit /b 1
)

echo.
echo Copio i dati da "%VECCHIA%\data\raw" a "%CD%\data\raw"
echo (i file gia' presenti nella nuova cartella non vengono sovrascritti)
echo.
REM /E sottocartelle, /XC /XN /XO: non sovrascrive file esistenti
robocopy "%VECCHIA%\data\raw" "%CD%\data\raw" /E /XC /XN /XO /NFL /NDL /NJH /NJS /NP

echo.
echo Controllo dei file necessari:
set MANCA=0
if exist "data\raw\incidenti_rsm\*.csv" (echo   [OK] incidenti RSM) else (echo   [MANCA] data\raw\incidenti_rsm\*.csv & set MANCA=1)
if exist "data\raw\osm\rete_osm_Roma.geojson" (echo   [OK] rete OSM) else (echo   [MANCA] data\raw\osm\rete_osm_Roma.geojson & set MANCA=1)
if exist "data\raw\osm\indirizzi_roma.csv" (echo   [OK] indirizzi OSM) else (echo   [MANCA] data\raw\osm\indirizzi_roma.csv - usa il file che ti ha mandato Claude & set MANCA=1)
if exist "data\raw\fermate_tpl\ATAC_FEB25_STOP.shp" (echo   [OK] fermate ATAC) else (echo   [MANCA] data\raw\fermate_tpl\ATAC_FEB25_STOP.shp con .dbf .shx .prj & set MANCA=1)
if exist "data\raw\rete_tomtom.gpkg" (echo   [OK] rete TomTom) else (echo   [MANCA] data\raw\rete_tomtom.gpkg & set MANCA=1)
echo.
if "%MANCA%"=="1" (
    echo Mancano alcuni file: copiali a mano nelle cartelle indicate, poi lancia run_pipeline_intersezioni.
) else (
    echo Tutto pronto: ora lancia run_pipeline_intersezioni.
)
pause
