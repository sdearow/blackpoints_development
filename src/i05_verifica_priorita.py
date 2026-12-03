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
                        tutte: gpd.GeoDataFrame, trend: pd.DataFrame) -> pd.DataFrame:
    righe = []
    xy = dict(zip(pr["id_int"], zip(pr.geometry.x, pr.geometry.y)))
    chiavi_int = tutte.set_index("id_int")["chiavi"].str.split("|").apply(set)
    for idi, g in inc.groupby("id_int"):
        x0, y0 = xy[idi]
        n = len(g)
        coppie = g.groupby(["va", "vb"]).size().sort_values(ascending=False)
        (va, vb), n_coppia = coppie.index[0], int(coppie.iloc[0])
        aff = g[g["coord_affidabili"].fillna(False).astype(bool)]
        d_aff = np.hypot(aff["x"] - x0, aff["y"] - y0)
        # Altri incroci (insieme completo) che contengono entrambe le vie.
        altri = [j for j, ks in chiavi_int.items() if j != idi and va in ks and vb in ks]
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


def collega_interventi(path, tutte: gpd.GeoDataFrame, config: dict[str, Any]) -> pd.DataFrame:
    from src.i01_intersezioni_osm import carica_osm
    from src.utils.incroci import IndiceIncroci

    cfg = config["intersezioni"]
    iv = pd.read_csv(path, sep=";", dtype=str).fillna("")
    osm = carica_osm(RADICE_PROGETTO / cfg["rete_osm"], config["crs"]["metrico"])
    idx = IndiceIncroci(osm, col_nome="nome", tutti_i_vertici=True)
    albero_xy = np.c_[tutte.geometry.x, tutte.geometry.y]
    righe = []
    for r in iv.itertuples():
        vie = [v for v in (r.via_a, r.via_b, r.via_c) if v]
        out = {"id_intervento": r.id, "vie": " / ".join(vie), "data_fine_lavori": r.data_fine_lavori,
               "stato": r.stato, "municipio": r.municipio, "nota": r.nota}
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
        if len(pts) > 1 and len(vie) > 2:
            # Terza via: il punto piu' vicino a essa.
            c3, _ = idx.risolvi_nome(vie[2])
            if c3:
                g3 = idx._unione(c3)
                from shapely.geometry import Point
                pts = sorted(pts, key=lambda p: g3.distance(Point(p)))[:1]
        cand = []
        for p in pts:
            d = np.hypot(albero_xy[:, 0] - p[0], albero_xy[:, 1] - p[1])
            j = int(np.argmin(d))
            if d[j] <= RAGGIO_INTERVENTO_M:
                cand.append((d[j], int(tutte["id_int"].iloc[j])))
        if not cand:
            out.update(id_int=np.nan, esito="nessuna intersezione entro 60 m")
        elif len({c[1] for c in cand}) > 1:
            out.update(id_int=min(cand)[1],
                       esito=f"le vie si incrociano in {len(pts)} punti: scelto il primo, da controllare")
        else:
            out.update(id_int=cand[0][1], esito=f"collegato ({livello})")
        righe.append(out)
    return pd.DataFrame(righe)


LEGENDA = [
    ("rango_ICP", "posizione per indice di priorita' (i03)"),
    ("rango_eccesso_EPDO", "posizione per eccesso EPDO atteso"),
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


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    n_top = int(cfg.get("n_verifica", 200))
    pr = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["priorita"])
    tutte = gpd.read_file(RADICE_PROGETTO / cfg["paths"]["intersezioni_finali"])
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    inc = inc[(inc["esito"] == "assegnato") & inc["id_int"].isin(pr["id_int"])]
    inizio = pd.Timestamp(cfg["data_inizio"])
    fine = inc["data"].max()

    pr = pr.sort_values("ICP", ascending=False, kind="stable").reset_index(drop=True)
    pr["rango_ICP"] = np.arange(1, len(pr) + 1)
    pr["rango_eccesso_EPDO"] = pr["excess_EPDO_i"].rank(ascending=False, method="first").astype(int)
    top = pr.head(n_top).copy()
    ids = top["id_int"]

    anni = inc[inc["id_int"].isin(ids)].pivot_table(index="id_int", columns="anno", values="id_incidente",
                                                     aggfunc="size", fill_value=0)
    anni.columns = [f"inc_{a}" for a in anni.columns]
    trend, livello = andamento(inc, pr["id_int"], pd.Timestamp("2023-01-01"), inizio, fine)
    log.info("Variazione media della rete (tasso dal 2023 / 2019-2022): %.2f", livello)
    ctrl = controlli_posizione(top, inc[inc["id_int"].isin(ids)], tutte, trend)

    iv_path = RADICE_PROGETTO / cfg.get("interventi", "data/raw/interventi_incroci.csv")
    if iv_path.exists():
        iv = collega_interventi(iv_path, tutte, config)
        iv["in_lista"] = iv["id_int"].isin(ids)
        # Prima / dopo grezzo (senza correzione EB ne' andamento della rete).
        tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
        tutti = tutti[tutti["esito"] == "assegnato"]
        prima, dopo, anni_dopo = [], [], []
        for idi, d in zip(iv["id_int"], pd.to_datetime(iv["data_fine_lavori"], errors="coerce")):
            if pd.isna(idi) or pd.isna(d):
                prima.append(np.nan); dopo.append(np.nan); anni_dopo.append(np.nan)
                continue
            g = tutti.loc[tutti["id_int"] == idi, "data"]
            a_prima = max((d - inizio).days, 1) / 365.25
            a_dopo = max((fine - d).days, 0) / 365.25
            prima.append((g < d).sum() / a_prima)
            dopo.append((g >= d).sum() / a_dopo if a_dopo > 0 else np.nan)
            anni_dopo.append(a_dopo)
        iv["incidenti_anno_prima"] = prima
        iv["incidenti_anno_dopo"] = dopo
        iv["anni_dopo"] = anni_dopo
        iv = iv.merge(pr[["id_int", "rango_ICP", "toponimo", "n_incidenti"]], on="id_int", how="left")
        per_int = iv.dropna(subset=["id_int"]).groupby("id_int").apply(
            lambda g: "; ".join(f"{s} {d}".strip() for s, d in zip(g["stato"], g["data_fine_lavori"])))
        log.info("Interventi: %d, collegati %d, nella lista %d", len(iv), int(iv["id_int"].notna().sum()),
                 int(iv["in_lista"].sum()))
    else:
        iv, per_int = pd.DataFrame(), pd.Series(dtype=object)

    geo = gpd.GeoSeries(top.geometry, crs=pr.crs).to_crs("EPSG:4326")
    out = top[["rango_ICP", "rango_eccesso_EPDO", "id_int", "toponimo", "spf_categoria", "fascia_priorita",
               "n_incidenti", "n_mortali", "n_feriti", "n_pedoni", "E_i", "EB_i", "excess_i",
               "excess_EPDO_i", "ICP", "w_i"]].rename(columns={"w_i": "peso_modello"})
    out = out.join(anni, on="id_int").join(trend, on="id_int").join(ctrl, on="id_int")
    out["intervento"] = out["id_int"].map(per_int).fillna("")
    out["lat"] = geo.y.round(6).to_numpy()
    out["lon"] = geo.x.round(6).to_numpy()
    out["google_maps"] = [f"https://www.google.com/maps?q={a},{b}" for a, b in zip(out["lat"], out["lon"])]

    coppie = (inc[inc["id_int"].isin(ids)]
              .groupby(["id_int", "via1", "via2", "metodo"]).size().rename("incidenti").reset_index()
              .merge(top[["id_int", "rango_ICP", "toponimo"]], on="id_int")
              .sort_values(["rango_ICP", "incidenti"], ascending=[True, False]))

    rep = RADICE_PROGETTO / "reports" / "verifica_priorita_intersezioni.xlsx"
    with pd.ExcelWriter(rep) as xw:
        out.round(3).to_excel(xw, sheet_name="lista", index=False)
        coppie.to_excel(xw, sheet_name="coppie_vie", index=False)
        if len(iv):
            iv.to_excel(xw, sheet_name="interventi", index=False)
        pd.DataFrame(LEGENDA, columns=["colonna", "significato"]).to_excel(xw, sheet_name="legenda", index=False)
    log.info("Primi %d: %s | da controllare %d | andamento %s | con intervento %d",
             n_top, out["spf_categoria"].value_counts().to_dict(), int((out["verifica"] != "ok").sum()),
             out["andamento"].value_counts().to_dict(), int((out["intervento"] != "").sum()))
    log.info("Salvato %s", rep)


if __name__ == "__main__":
    main(carica_config())
