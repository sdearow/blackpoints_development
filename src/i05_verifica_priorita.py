"""Step i05 - Verifica della lista di priorita' delle intersezioni.

Per i primi ``intersezioni.n_verifica`` incroci per indice di priorita'
(ICP, step i03) produce ``reports/verifica_priorita_intersezioni.xlsx``:

- ``lista``: per ogni incrocio incidenti per anno, eccesso, andamento
  recente, controlli sulla localizzazione e interventi gia' realizzati, con
  un giudizio "ok" / "da controllare" e i motivi;
- ``coppie_vie``: per ogni incrocio le coppie via1/via2 dichiarate negli
  incidenti assegnati e il metodo di ricollocazione;
- ``interventi``: interventi del file ``intersezioni.interventi`` e
  incrocio a cui sono stati collegati;
- ``legenda``: significato delle colonne e dei controlli.

Andamento recente: tasso di incidenti 2023-oggi contro 2019-2022, diviso
per la variazione media della rete (il livello cresce per tutti dal 2023,
vedi i04). Rapporto > 1 = peggiora piu' della media. Il p-value viene da un
test binomiale condizionato sul totale del sito.

Controlli di localizzazione (gli incidenti sono assegnati per nome delle
vie, i02): un incrocio e' "da controllare" se
- gli incidenti con coordinate affidabili (2005-2013, da novembre 2025)
  sono in mediana lontani dall'incrocio;
- le due vie principali si incrociano anche altrove e molti incidenti sono
  stati assegnati solo per nome (rischio di accumulare incidenti di un
  altro incrocio delle stesse vie);
- molti incidenti sono assegnati per sola vicinanza delle vie;
- la coppia di vie principale copre meno di meta' degli incidenti.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo

log = logging.getLogger("i05_verifica_priorita")

SOLO_NOME = {"incrocio_nomi", "incrocio_nomi_scelto"}
SOLO_VICINANZA = {"vicinanza", "avvicinamento_vie"}
DIST_AFFIDABILI_MAX_M = 40.0
MIN_AFFIDABILI = 3
QUOTA_SOLO_NOME_MAX = 0.3
QUOTA_VICINANZA_MAX = 0.3
QUOTA_COPPIA_MIN = 0.5
RAGGIO_INTERVENTO_M = 60.0


def andamento(inc: pd.DataFrame, ids: pd.Series, taglio: pd.Timestamp,
              inizio: pd.Timestamp, fine: pd.Timestamp) -> pd.DataFrame:
    anni_a = (taglio - inizio).days / 365.25
    anni_b = ((fine - taglio).days + 1) / 365.25
    a = inc[inc["data"] < taglio].groupby("id_int").size().reindex(ids).fillna(0)
    b = inc[inc["data"] >= taglio].groupby("id_int").size().reindex(ids).fillna(0)
    livello = (b.sum() / anni_b) / (a.sum() / anni_a)
    out = pd.DataFrame({"incidenti_anno_2019_2022": a / anni_a,
                        "incidenti_anno_dal_2023": b / anni_b}, index=ids)
    out["andamento_vs_rete"] = (out["incidenti_anno_dal_2023"] / out["incidenti_anno_2019_2022"]
                                / livello).replace(np.inf, np.nan)
    p_b = anni_b * livello / (anni_a + anni_b * livello)
    out["andamento_p"] = [binomtest(int(y), int(x + y), p_b).pvalue if x + y > 0 else 1.0
                          for x, y in zip(a, b)]
    out["andamento"] = np.select(
        [(out["andamento_p"] < 0.05) & (out["andamento_vs_rete"] > 1),
         (out["andamento_p"] < 0.05) & (out["andamento_vs_rete"] < 1)],
        ["in peggioramento", "in miglioramento"], "stabile")
    return out, livello


def controlli_posizione(pr: gpd.GeoDataFrame, inc: pd.DataFrame,
                        tutte: gpd.GeoDataFrame, trend: pd.DataFrame,
                        nodi_sito: dict[int, set[int]]) -> pd.DataFrame:
    """``inc`` ha ``id_int`` = sito e ``xn``/``yn`` = nodo a cui l'incidente e'
    stato assegnato (per una piazza unita, uno dei suoi nodi)."""
    righe = []
    xy = dict(zip(pr["id_int"], zip(pr.geometry.x, pr.geometry.y)))
    chiavi_int = tutte.set_index("id_int")["chiavi"].str.split("|").apply(set)
    xy_nodi = dict(zip(tutte["id_int"], zip(tutte.geometry.x, tutte.geometry.y)))
    for idi, g in inc.groupby("id_int"):
        x0, y0 = xy[idi]
        n = len(g)
        propri = nodi_sito.get(idi, {idi})
        coppie = g.groupby(["va", "vb"]).size().sort_values(ascending=False)
        (va, vb), n_coppia = coppie.index[0], int(coppie.iloc[0])
        aff = g[g["coord_affidabili"].fillna(False).astype(bool)]
        # Distanza dal nodo del sito piu' vicino (un sito puo' avere piu' nodi).
        nx = np.array([xy_nodi[k][0] for k in propri if k in xy_nodi])
        ny = np.array([xy_nodi[k][1] for k in propri if k in xy_nodi])
        d_aff = (np.min(np.hypot(aff["x"].to_numpy()[:, None] - nx[None], aff["y"].to_numpy()[:, None] - ny[None]), axis=1)
                 if len(aff) and len(nx) else np.array([]))
        # Altri incroci (insieme completo) che contengono entrambe le vie.
        altri = [j for j, ks in chiavi_int.items() if j not in propri and va in ks and vb in ks]
        if altri:
            pts = tutte.set_index("id_int").loc[altri].geometry
            d_altri = float(np.min(np.hypot(pts.x - x0, pts.y - y0)))
        else:
            d_altri = np.nan
        righe.append({
            "id_int": idi,
            "coppia_principale": f"{g.loc[(g['va'] == va) & (g['vb'] == vb), 'via1'].mode().iloc[0]} / "
                                 f"{g.loc[(g['va'] == va) & (g['vb'] == vb), 'via2'].mode().iloc[0]}",
            "quota_coppia_principale": n_coppia / n,
            "n_coppie_vie": len(coppie),
            "quota_nucleo_stabile": (g["metodo"] == "nucleo_stabile").mean(),
            "quota_solo_nome": g["metodo"].isin(SOLO_NOME).mean(),
            "quota_vicinanza": g["metodo"].isin(SOLO_VICINANZA).mean(),
            "n_coord_affidabili": len(aff),
            "dist_mediana_affidabili_m": float(np.median(d_aff)) if len(aff) else np.nan,
            "altri_incroci_stesse_vie": len(altri),
            "dist_altro_incrocio_stesse_vie_m": d_altri,
        })
    c = pd.DataFrame(righe).set_index("id_int")
    c["andamento_salto"] = trend.reindex(c.index)["andamento_vs_rete"].fillna(0) > 3
    motivi = pd.Series("", index=c.index)

    def aggiungi(mask, testo):
        motivi.loc[mask] = motivi.loc[mask] + np.where(motivi.loc[mask] == "", "", "; ") + testo

    aggiungi((c["n_coord_affidabili"] >= MIN_AFFIDABILI)
             & (c["dist_mediana_affidabili_m"] > DIST_AFFIDABILI_MAX_M),
             "posizioni affidabili lontane dall'incrocio")
    aggiungi((c["altri_incroci_stesse_vie"] > 0) & (c["quota_solo_nome"] > QUOTA_SOLO_NOME_MAX),
             "le vie si incrociano anche altrove e molti incidenti sono assegnati solo per nome")
    aggiungi(c["quota_vicinanza"] > QUOTA_VICINANZA_MAX, "molti incidenti assegnati per vicinanza delle vie")
    # Nelle piazze molte coppie di vie sono normali: segnalate solo se la
    # posizione non e' confermata dal nucleo di posizioni affidabili.
    aggiungi((c["quota_coppia_principale"] < QUOTA_COPPIA_MIN) & (c["quota_nucleo_stabile"] < 0.5),
             "coppie di vie diverse senza conferma di posizione")
    aggiungi(c["andamento_salto"], "salto di incidenti dal 2023 (oltre 3 volte la media della rete): "
             "controllare se e' reale o un cambio di localizzazione")
    c = c.drop(columns="andamento_salto")
    c["motivi_controllo"] = motivi
    c["verifica"] = np.where(motivi == "", "ok", "da controllare")
    return c


def collega_interventi(path, tutte: gpd.GeoDataFrame, config: dict[str, Any],
                       conteggi: dict[int, int]) -> pd.DataFrame:
    from src.i01_intersezioni_osm import carica_osm
    from src.utils.incroci import IndiceIncroci

    cfg = config["intersezioni"]
    iv = pd.read_csv(path, sep=";", dtype=str).fillna("")
    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], config["crs"]["metrico"])
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)
    albero_xy = np.c_[tutte.geometry.x, tutte.geometry.y]
    chiavi = dict(zip(tutte["id_int"], tutte["chiavi"].astype(str).str.split("|").apply(set)))
    righe = []
    for r in iv.itertuples():
        vie = [v for v in (r.via_a, r.via_b, r.via_c) if v]
        out = {"id_intervento": r.id, "vie": " / ".join(vie), "data_fine_lavori": r.data_fine_lavori,
               "stato": r.stato, "municipio": r.municipio, "nota": r.nota}
        lat, lon = getattr(r, "lat", ""), getattr(r, "lon", "")
        if lat and lon:
            p = gpd.GeoSeries(gpd.points_from_xy([float(lon)], [float(lat)]), crs="EPSG:4326").to_crs(tutte.crs).iloc[0]
            d = np.hypot(albero_xy[:, 0] - p.x, albero_xy[:, 1] - p.y)
            j = int(np.argmin(d))
            if d[j] <= RAGGIO_INTERVENTO_M:
                out.update(id_int=int(tutte["id_int"].iloc[j]), esito=f"collegato da coordinate ({d[j]:.0f} m)")
            else:
                out.update(id_int=np.nan, esito=f"nessuna intersezione entro 60 m dalle coordinate ({d[j]:.0f} m)")
            righe.append(out)
            continue
        if len(vie) < 2:
            out.update(id_int=np.nan, esito="non e' un incrocio (indirizzo con civico)")
            righe.append(out)
            continue
        pts, livello = idx.incroci(vie[0], vie[1])
        if not pts and livello == "non_si_incrociano":
            # Vie vicine ma non collegate nella rete (piazzali, carreggiate
            # separate): punto di massimo avvicinamento, se entro 100 m.
            from shapely.ops import nearest_points
            g1 = idx._unione(idx.risolvi_nome(vie[0])[0])
            g2 = idx._unione(idx.risolvi_nome(vie[1])[0])
            if g1.distance(g2) <= 100:
                p1, p2 = nearest_points(g1, g2)
                pts, livello = [((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)], f"vie a {g1.distance(g2):.0f} m"
        if not pts:
            out.update(id_int=np.nan, esito=f"non collegato ({livello})")
            righe.append(out)
            continue
        # Candidati: intersezioni entro 60 m da ogni punto d'incrocio e quelle
        # che contengono entrambe le vie (vie che si incrociano piu' volte,
        # carreggiate separate). Con una terza via si tengono quelle che la
        # contengono; tra i rimasti si sceglie il nodo con piu' incidenti.
        c1, _ = idx.risolvi_nome(vie[0])
        c2, _ = idx.risolvi_nome(vie[1])
        cand = set()
        for p in pts:
            d = np.hypot(albero_xy[:, 0] - p[0], albero_xy[:, 1] - p[1])
            cand |= set(tutte["id_int"].to_numpy()[d <= RAGGIO_INTERVENTO_M].tolist())
        cand |= {i for i, ks in chiavi.items() if ks & c1 and ks & c2}
        if len(vie) > 2 and cand:
            c3, _ = idx.risolvi_nome(vie[2])
            con3 = {i for i in cand if chiavi[i] & c3}
            if con3:
                cand = con3
        if not cand:
            out.update(id_int=np.nan, esito="nessuna intersezione entro 60 m")
        else:
            scelto = max(cand, key=lambda i: conteggi.get(i, 0))
            nota = (f"; {len(cand)} incroci con queste vie: scelto quello con piu' incidenti"
                    if len(cand) > 1 else "")
            out.update(id_int=int(scelto), esito=f"collegato ({livello}){nota}")
        righe.append(out)
    return pd.DataFrame(righe)


LEGENDA = [
    ("rango_eccesso_EPDO", "posizione per eccesso EPDO tra i 500 siti con piu' incidenti (l'ICP vale 100 per circa 200 siti e non li ordina)"),
    ("rango_incidenti", "posizione per numero di incidenti osservati"),
    ("rango_pedoni_EPDO", "posizione per incidenti con pedoni pesati per gravita' (mortale 12, ferito 3, solo danni 1)"),
    ("rango_eccesso_EPDO_vulnerabile", "posizione per eccesso EPDO con i pedoni pesati 5 volte, tra i 500 siti con EPDO vulnerabile piu' alto"),
    ("EPDO_pedoni, EPDO_vulnerabile, excess_EPDO_vulnerabile", "EPDO dei soli incidenti con pedoni; EPDO con pedoni x5; eccesso EB per peso medio vulnerabile"),
    ("semaforo_da_incidenti, quota_sem_dichiarata, dist_semaforo_m", "semaforizzata per gli incidenti dichiarati a intersezione semaforizzata (>= 40%) con un semaforo del catasto entro 100 m ma oltre 30 m"),
    ("n_nodi, id_nodi", "nodi OSM del sito: piu' di uno per piazze e piazzali (stesso nome entro 150 m) e per incroci delle stesse due vie spezzati in piu' nodi (entro 100 m)"),
    ("n_incidenti, inc_<anno>", "incidenti all'intersezione assegnati, totale e per anno (2026 fino all'ultimo dato)"),
    ("E_i, EB_i, excess_i", "attesi dal modello, stima Empirical Bayes, eccesso (EB - E) sull'intero periodo"),
    ("peso_modello", "w = 1/(1 + alpha E): quota della stima EB che viene dal modello; il resto viene dagli incidenti osservati"),
    ("andamento_vs_rete", "tasso dal 2023 / tasso 2019-2022, diviso per la variazione media della rete; > 1 peggiora piu' della media"),
    ("andamento", "in peggioramento / in miglioramento se il test binomiale ha p < 0,05, altrimenti stabile"),
    ("quota_nucleo_stabile", "incidenti ricollocati con il nucleo di posizioni affidabili della coppia di vie (i02)"),
    ("quota_solo_nome", "incidenti ricollocati solo dall'incrocio dei nomi delle vie (senza conferma di posizione)"),
    ("n_coord_affidabili, dist_mediana_affidabili_m", "incidenti con coordinate affidabili assegnati qui e loro distanza mediana dall'incrocio"),
    ("altri_incroci_stesse_vie", "altre intersezioni della rete che contengono le stesse due vie principali"),
    ("verifica, motivi_controllo", "'da controllare' se almeno un controllo di localizzazione non e' superato"),
    ("intervento", "intervento gia' realizzato o in corso sull'incrocio (file interventi), con data di fine lavori"),
    ("google_maps", "link alla posizione dell'incrocio"),
]


# Classifiche: (nome, ordine, pool di candidati da cui si parte o None, filtro > 0).
# - eccesso_EPDO: tra i 500 siti con piu' incidenti, per eccesso EPDO;
# - incidenti: per numero di incidenti (a parita', EPDO osservato);
# - pedoni_EPDO: incidenti con pedoni pesati per gravita' (12/3/1);
# - eccesso_EPDO_vulnerabile: tra i 500 siti con EPDO vulnerabile piu' alto
#   (pedoni pesati ``vulnerabili.fattore_pedoni`` volte), per eccesso EPDO
#   vulnerabile.
CLASSIFICHE = [
    ("eccesso_EPDO", ["excess_EPDO_i", "n_incidenti"], ["n_incidenti", "EPDO_i"], None),
    ("incidenti", ["n_incidenti", "EPDO_i"], None, None),
    ("pedoni_EPDO", ["EPDO_pedoni", "n_pedoni", "EPDO_i"], None, "EPDO_pedoni"),
    ("eccesso_EPDO_vulnerabile", ["excess_EPDO_vulnerabile", "EPDO_vulnerabile"],
     ["EPDO_vulnerabile", "n_incidenti"], None),
]


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    n_top = int(cfg.get("n_verifica", 200))
    # Siti: piazze con piu' nodi unite (i03, layer "siti").
    inc_tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    periodo, inizio_p, fine_p = date_periodo(config, inc_tutti["data"].max())
    pr = gpd.read_file(con_periodo(RADICE_PROGETTO / cfg["paths"]["priorita"], periodo), layer="siti")
    tutte = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"])
    nodo_sito, nodi_sito = {}, {}
    for s, nodi in zip(pr["id_int"], pr["id_nodi"].astype(str)):
        ns = {int(n) for n in nodi.split("|")}
        nodi_sito[s] = ns
        for n in ns:
            nodo_sito[n] = s
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    inc = inc[(inc["esito"] == "assegnato") & inc["id_int"].isin(nodo_sito)
              & inc["data"].between(inizio_p, fine_p)].copy()
    xy_nodo = tutte.set_index("id_int").geometry
    inc["xn"] = inc["id_int"].map(xy_nodo.x)
    inc["yn"] = inc["id_int"].map(xy_nodo.y)
    inc["id_nodo"] = inc["id_int"]
    inc["id_int"] = inc["id_int"].map(nodo_sito)
    inizio, fine = inizio_p, fine_p
    # Andamento: dal 2023 contro prima; per periodi che iniziano dopo,
    # seconda meta' del periodo contro prima meta'.
    taglio = pd.Timestamp("2023-01-01")
    if inizio >= taglio - pd.DateOffset(years=1):
        taglio = (inizio + (fine - inizio) / 2).normalize()

    # Classifiche (siti, non nodi). L'ICP non serve a ordinare: e'
    # normalizzato al 99° percentile e vale 100 per circa 200 siti.
    n_cand = int(cfg.get("n_candidati", 500))
    pr = pr.reset_index(drop=True)
    for nome, ordine, pool, filtro in CLASSIFICHE:
        d = pr[pr[filtro] > 0] if filtro else pr
        if pool:
            d = d.sort_values(pool, ascending=False, kind="stable").head(n_cand)
        d = d.sort_values(ordine, ascending=False, kind="stable").head(n_cand)
        pr[f"rango_{nome}"] = pr["id_int"].map(dict(zip(d["id_int"], range(1, len(d) + 1))))
        log.info("Classifica %-26s %d siti", nome, len(d))
    pr["rango"] = pr["rango_eccesso_EPDO"]
    rcols = [f"rango_{c[0]}" for c in CLASSIFICHE]
    top = pr[pr[rcols].notna().any(axis=1)].copy()
    ids = top["id_int"]

    anni = inc[inc["id_int"].isin(ids)].pivot_table(index="id_int", columns="anno", values="id_incidente",
                                                     aggfunc="size", fill_value=0)
    anni.columns = [f"inc_{a}" for a in anni.columns]
    trend, livello = andamento(inc, pr["id_int"], taglio, inizio, fine)
    log.info("Variazione media della rete (tasso dal 2023 / 2019-2022): %.2f", livello)
    ctrl = controlli_posizione(top, inc[inc["id_int"].isin(ids)], tutte, trend, nodi_sito)

    iv_path = RADICE_PROGETTO / cfg.get("interventi", "data/raw/interventi_incroci.csv")
    if iv_path.exists():
        iv = collega_interventi(iv_path, tutte, config, inc.groupby("id_nodo").size().to_dict())
        iv["id_nodo"] = iv["id_int"]
        iv["id_int"] = iv["id_int"].map(nodo_sito)
        iv["in_lista"] = iv["id_int"].isin(ids)
        # Prima / dopo grezzo (senza correzione EB ne' andamento della rete).
        tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
        tutti = tutti[tutti["esito"] == "assegnato"]
        prima, dopo, anni_dopo = [], [], []
        for idi, d in zip(iv["id_int"], pd.to_datetime(iv["data_fine_lavori"], errors="coerce")):
            if pd.isna(idi) or pd.isna(d):
                prima.append(np.nan); dopo.append(np.nan); anni_dopo.append(np.nan)
                continue
            g = tutti.loc[tutti["id_int"].isin(nodi_sito.get(idi, {idi})), "data"]
            a_prima = max((d - inizio).days, 1) / 365.25
            a_dopo = max((fine - d).days, 0) / 365.25
            prima.append((g < d).sum() / a_prima)
            dopo.append((g >= d).sum() / a_dopo if a_dopo > 0 else np.nan)
            anni_dopo.append(a_dopo)
        iv["incidenti_anno_prima"] = prima
        iv["incidenti_anno_dopo"] = dopo
        iv["anni_dopo"] = anni_dopo
        iv = iv.merge(pr[["id_int", "rango", "toponimo", "n_incidenti"]], on="id_int", how="left")
        ivd = iv.dropna(subset=["id_int"])
        per_int = (ivd["stato"].fillna("").astype(str) + " " + ivd["data_fine_lavori"].fillna("").astype(str)) \
            .str.strip().groupby(ivd["id_int"]).agg("; ".join)
        log.info("Interventi: %d, collegati %d, nella lista %d", len(iv), int(iv["id_int"].notna().sum()),
                 int(iv["in_lista"].sum()))
    else:
        iv, per_int = pd.DataFrame(), pd.Series(dtype=object)

    geo = gpd.GeoSeries(top.geometry, crs=pr.crs).to_crs("EPSG:4326")
    out = top[rcols + ["id_int", "n_nodi", "id_nodi", "toponimo", "spf_categoria",
               "fascia_priorita", "n_incidenti", "n_mortali", "n_feriti", "n_pedoni", "n_pedoni_mortali",
               "n_pedoni_feriti", "EPDO_i", "EPDO_pedoni", "EPDO_vulnerabile", "E_i", "EB_i",
               "excess_i", "excess_EPDO_i", "excess_EPDO_vulnerabile", "ICP", "w_i", "semaforo_da_incidenti",
               "quota_sem_dichiarata", "dist_semaforo_m"]].rename(columns={"w_i": "peso_modello"})
    out = out.join(anni, on="id_int").join(trend, on="id_int").join(ctrl, on="id_int")
    out["intervento"] = out["id_int"].map(per_int).fillna("")
    # Controllo dell'assegnazione con le coordinate affidabili (step i06).
    ctrl_path = con_periodo(RADICE_PROGETTO / "reports" / "controllo_assegnazione.xlsx", periodo)
    if ctrl_path.exists():
        c6 = pd.read_excel(ctrl_path, sheet_name="siti").set_index("id_sito")
        cols6 = ["affidabili_assegnati", "affidabili_coerenti", "quota_coerenti",
                 "affidabili_vicini_qui_ma_assegnati_altrove", "affidabili_vicini_qui_non_assegnati",
                 "rif_2005_2013_dist_mediana_m", "estensione_m", "anomalie", "note_geometria"]
        out = out.join(c6[cols6].rename(columns={"anomalie": "anomalie_geometria_assegnazione"}), on="id_int")
        da_c = out["anomalie_geometria_assegnazione"].fillna("") != ""
        out.loc[da_c, "verifica"] = "da controllare"
    out["lat"] = geo.y.round(6).to_numpy()
    out["lon"] = geo.x.round(6).to_numpy()
    out["google_maps"] = [f"https://www.google.com/maps?q={a},{b}" for a, b in zip(out["lat"], out["lon"])]

    coppie = (inc[inc["id_int"].isin(ids)]
              .groupby(["id_int", "via1", "via2", "metodo"]).size().rename("incidenti").reset_index()
              .merge(top[["id_int", "rango", "toponimo"]], on="id_int")
              .sort_values(["rango", "incidenti"], ascending=[True, False], na_position="last"))

    rep = con_periodo(RADICE_PROGETTO / "reports" / "verifica_priorita_intersezioni.xlsx", periodo)
    with pd.ExcelWriter(rep) as xw:
        for nome, *_ in CLASSIFICHE:
            col = f"rango_{nome}"
            o = out[out[col].notna()].sort_values(col)
            o[[col] + [c for c in o.columns if c != col]].round(3).to_excel(xw, sheet_name=nome[:31], index=False)
        coppie.to_excel(xw, sheet_name="coppie_vie", index=False)
        if len(iv):
            iv.to_excel(xw, sheet_name="interventi", index=False)
        pd.DataFrame(LEGENDA, columns=["colonna", "significato"]).to_excel(xw, sheet_name="legenda", index=False)
    out["periodo"] = f"{periodo} ({inizio.date()} - {fine.date()})"
    out.to_parquet(con_periodo(RADICE_PROGETTO / "data" / "processed" / "classifiche_intersezioni.parquet",
                               periodo), index=False)
    log.info("Siti in almeno una classifica: %d", len(out))
    log.info("Siti verificati %d: %s | da controllare %d | andamento %s | con intervento %d",
             len(out), out["spf_categoria"].value_counts().to_dict(), int((out["verifica"] != "ok").sum()),
             out["andamento"].value_counts().to_dict(), int((out["intervento"] != "").sum()))
    log.info("Salvato %s", rep)


if __name__ == "__main__":
    main(carica_config())
