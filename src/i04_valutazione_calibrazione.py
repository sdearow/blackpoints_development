"""Step i04 - Valutazione della calibrazione delle SPF delle intersezioni.

Per ciascuna categoria SPF (i03) produce in ``reports/calibrazione_intersezioni/``:

- ``coefficienti.csv``: stime, errori standard, p-value, effetto (IRR);
- ``sintesi.csv``: indicatori di bonta' di adattamento per categoria;
- ``sottogruppi.csv``: rapporto osservati/attesi (O/E) per sottogruppo,
  con intervallo di confidenza al 95%;
- ``per_anno.csv``: O/E anno per anno (stabilita' nel tempo);
- grafici PNG per categoria: calibrazione per decili, CURE sul flusso e
  sul valore predetto, distribuzione dei conteggi osservata/attesa.

Test eseguiti:

1. distribuzione dei conteggi: frequenze di 0, 1, 2, ... incidenti
   osservate contro quelle attese dalla binomiale negativa;
2. calibrazione per decili del valore atteso E (O/E con IC 95%);
3. CURE (residui cumulati) su log flusso e su E: quota fuori dalle bande
   +-2 sigma e massimo scostamento in sigma;
4. sottogruppi (bracci, flusso imputato, classe della strada che
   incrocia, distanza dal centro): un O/E lontano da 1 indica un effetto
   non catturato dal modello;
5. stabilita' temporale: O/E per anno;
6. validazione incrociata a 5 gruppi: il modello stimato sull'80% dei
   siti predice il 20% escluso (O/E e log-verosimiglianza fuori campione);
7. validazione temporale: stima su 2019-2022, verifica sugli anni dopo,
   confrontando conteggio passato, sola SPF ed Empirical Bayes
   (``validazione_temporale.csv``);
8. autocorrelazione spaziale dei residui (I di Moran, 8 vicini): residui
   raggruppati nello spazio indicano fattori territoriali mancanti.
"""

from __future__ import annotations

import logging
import pickle
import warnings
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

from src.config import RADICE_PROGETTO, carica_config
from src.periodo import con_periodo, date_periodo  # noqa: E402

log = logging.getLogger("i04_valutazione_calibrazione")

from src.i03_spf_eb_intersezioni import CENTRO_ROMA  # noqa: E402  Piazza Venezia


def oe_con_ic(O: np.ndarray, E: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """O/E con IC 95% dalla varianza NB2 (E + alpha*E^2) dei siti."""
    O, E = np.asarray(O, float), np.asarray(E, float)
    tot_e = E.sum()
    if tot_e <= 0:
        return np.nan, np.nan, np.nan
    sd = np.sqrt(np.sum(E + alpha * E ** 2))
    oe = O.sum() / tot_e
    return oe, oe - 1.96 * sd / tot_e, oe + 1.96 * sd / tot_e


def cure(x: np.ndarray, r: np.ndarray):
    """Residui cumulati ordinati per x, bande +-2 sigma (Hauer & Bamfo)."""
    o = np.argsort(x, kind="stable")
    rr = r[o]
    c = np.cumsum(rr)
    s2 = np.cumsum(rr ** 2)
    sig = np.sqrt(np.clip(s2 * (1 - s2 / s2[-1]), 0, None))
    return x[o], c, sig


def frequenze_attese(E: np.ndarray, alpha: float, kmax: int = 10) -> np.ndarray:
    """Numero atteso di siti con 0..kmax-1 e >= kmax incidenti (NB2)."""
    n = 1.0 / alpha
    p = n / (n + E)
    probs = np.array([stats.nbinom.pmf(k, n, p).sum() for k in range(kmax)])
    return np.append(probs, len(E) - probs.sum())


def log_verosimiglianza_nb(O, E, alpha) -> np.ndarray:
    n = 1.0 / alpha
    return stats.nbinom.logpmf(O, n, n / (n + E))


def validazione_incrociata(d: pd.DataFrame, covariate: list[str], k: int = 5,
                           seed: int = 42) -> dict[str, float]:
    """Stima su k-1 gruppi di siti, predizione sul gruppo escluso."""
    rng = np.random.default_rng(seed)
    gruppo = rng.integers(0, k, len(d))
    E_cv = np.full(len(d), np.nan)
    alpha_cv = np.full(len(d), np.nan)
    y = d["n_incidenti"].to_numpy(float)
    X = sm.add_constant(d[covariate].to_numpy(float), has_constant="add")
    off = d["log_n_anni"].to_numpy(float)
    for g in range(k):
        tr, te = gruppo != g, gruppo == g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = np.append(sm.GLM(y[tr], X[tr], family=sm.families.Poisson(),
                                     offset=off[tr]).fit().params, 0.5)
            m = sm.NegativeBinomialP(y[tr], X[tr], p=2, offset=off[tr]).fit(
                start_params=start, disp=0, maxiter=500)
        E_cv[te] = m.predict(X[te], offset=off[te])
        alpha_cv[te] = max(float(m.params[-1]), 1e-6)
    a = float(np.nanmedian(alpha_cv))
    oe, lo, hi = oe_con_ic(y, E_cv, a)
    ll_cv = np.mean([log_verosimiglianza_nb(o, e, al) for o, e, al in zip(y, E_cv, alpha_cv)])
    ll_in = np.mean(log_verosimiglianza_nb(y, d["E_i"].to_numpy(float), d["k_spf"].iloc[0]))
    dec = pd.qcut(E_cv, 10, labels=False, duplicates="drop")
    oe_dec = pd.Series(y).groupby(dec).sum() / pd.Series(E_cv).groupby(dec).sum()
    return {"OE_fuori_campione": oe, "OE_fc_ic_basso": lo, "OE_fc_ic_alto": hi,
            "logvero_media_fuori_campione": ll_cv, "logvero_media_nel_campione": ll_in,
            "OE_decili_fuori_campione_min": float(oe_dec.min()),
            "OE_decili_fuori_campione_max": float(oe_dec.max())}


def moran_residui(d: gpd.GeoDataFrame, residui: np.ndarray) -> tuple[float, float]:
    from esda.moran import Moran
    from libpysal.weights import KNN

    w = KNN.from_dataframe(d, k=8)
    w.transform = "r"
    mi = Moran(residui, w, permutations=999)
    return float(mi.I), float(mi.p_sim)


def validazione_temporale(pr: pd.DataFrame, inc: pd.DataFrame, covariate: dict[str, list[str]],
                          taglio: pd.Timestamp) -> pd.DataFrame:
    """Modello stimato prima di ``taglio``, verificato sugli anni successivi.

    Confronta tre previsioni degli incidenti per sito nel periodo B: il
    conteggio del periodo A (metodo tradizionale), la sola SPF e l'Empirical
    Bayes. Ogni previsione e' riscalata al totale osservato in B, cosi' si
    valuta come distribuisce gli incidenti tra i siti, non il livello."""
    from scipy.stats import spearmanr

    a0, b1 = inc["data"].min(), inc["data"].max()
    anni_a = (taglio - a0).days / 365.25
    ca = inc[inc["data"] < taglio].groupby("id_int").size()
    cb = inc[inc["data"] >= taglio].groupby("id_int").size()
    d = pr.copy()
    d["O_A"] = d["id_int"].map(ca).fillna(0)
    d["O_B"] = d["id_int"].map(cb).fillna(0)
    d["E_A"] = np.nan
    d["EB_A"] = np.nan
    for cat, g in d.groupby("spf_categoria"):
        y = g["O_A"].to_numpy(float)
        X = sm.add_constant(g[covariate[cat]].to_numpy(float), has_constant="add")
        off = np.full(len(g), np.log(anni_a))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = np.append(sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().params, 0.5)
            m = sm.NegativeBinomialP(y, X, p=2, offset=off).fit(start_params=start, disp=0, maxiter=500)
        E = m.predict(X, offset=off)
        w = 1 / (1 + max(float(m.params[-1]), 1e-6) * E)
        d.loc[g.index, "E_A"] = E
        d.loc[g.index, "EB_A"] = w * E + (1 - w) * y
    tot_b = d["O_B"].sum()
    righe = []
    for nome, v in [("conteggio periodo A", d["O_A"]), ("solo SPF", d["E_A"]),
                    ("Empirical Bayes", d["EB_A"])]:
        err = v / v.sum() * tot_b - d["O_B"]
        r = {"previsione": nome, "periodo_A": f"{a0.date()} - {(taglio - pd.Timedelta(days=1)).date()}",
             "periodo_B": f"{taglio.date()} - {b1.date()}",
             "spearman_rho": spearmanr(v, d["O_B"]).correlation,
             "errore_medio_assoluto": err.abs().mean(), "rmse": np.sqrt((err ** 2).mean())}
        for q in (0.01, 0.05):
            n = int(len(d) * q)
            top_p = set(v.sort_values(ascending=False, kind="stable").head(n).index)
            top_v = set(d["O_B"].sort_values(ascending=False, kind="stable").head(n).index)
            r[f"top{int(q * 100)}pct_ritrovati"] = len(top_p & top_v) / n
            r[f"top{int(q * 100)}pct_quota_incidenti_B"] = d.loc[list(top_p), "O_B"].sum() / tot_b
        righe.append(r)
    return pd.DataFrame(righe)


def grafici(cat: str, d: pd.DataFrame, a: float, cartella) -> None:
    O = d["n_incidenti"].to_numpy(float)
    E = d["E_i"].to_numpy(float)
    r = O - E
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))

    dec = pd.qcut(d["E_i"], 10, labels=False, duplicates="drop")
    righe = [(g["E_i"].mean(), g["n_incidenti"].mean(), *oe_con_ic(g["n_incidenti"], g["E_i"], a)[1:])
             for _, g in d.groupby(dec)]
    em, om, lo, hi = map(np.array, zip(*righe))
    lim = max(em.max(), om.max()) * 1.1
    ax[0].plot([0, lim], [0, lim], "--", color="grey", lw=1)
    ax[0].errorbar(em, om, yerr=[om - lo * em, hi * em - om], fmt="o", color="#1f77b4", capsize=3)
    ax[0].set(title="Calibrazione per decili di E", xlabel="E medio (atteso)",
              ylabel="O medio (osservato)")

    for k, (col, tit) in enumerate([("log_flusso", "CURE su log flusso entrante"),
                                     ("E_i", "CURE sul valore predetto E")], start=1):
        xs, c, sig = cure(d[col].to_numpy(float), r)
        ax[k].plot(xs, c, color="#1f77b4", lw=1.2, label="residui cumulati")
        ax[k].plot(xs, 2 * sig, "--", color="#d62728", lw=1, label="+-2 sigma")
        ax[k].plot(xs, -2 * sig, "--", color="#d62728", lw=1)
        ax[k].axhline(0, color="grey", lw=0.8)
        ax[k].set(title=tit, xlabel=col, ylabel="residuo cumulato")
        ax[k].legend(fontsize=8)

    oss = np.bincount(np.minimum(O.astype(int), 10), minlength=11)
    att = frequenze_attese(E, a)
    xs = np.arange(11)
    ax[3].bar(xs - 0.2, oss, width=0.4, label="osservati", color="#1f77b4")
    ax[3].bar(xs + 0.2, att, width=0.4, label="attesi (NB)", color="#ff7f0e")
    ax[3].set_xticks(xs, [str(i) for i in range(10)] + ["10+"])
    ax[3].set_yscale("log")
    ax[3].set(title="Siti per numero di incidenti", xlabel="incidenti per sito",
              ylabel="numero di siti (scala log)")
    ax[3].legend(fontsize=8)
    fig.suptitle(f"SPF intersezioni - {cat} (n = {len(d)}, alpha = {a:.2f})", fontsize=13)
    fig.tight_layout()
    fig.savefig(cartella / f"calibrazione_{cat}.png", dpi=110)
    plt.close(fig)


def main(config: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config["intersezioni"]
    inc_tutti = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    periodo, inizio_p, fine_p = date_periodo(config, inc_tutti["data"].max())
    cartella = con_periodo(RADICE_PROGETTO / "reports" / "calibrazione_intersezioni", periodo)
    cartella.mkdir(parents=True, exist_ok=True)

    pr = gpd.read_file(con_periodo(RADICE_PROGETTO / cfg["paths"]["priorita"], periodo), layer="intersezioni")
    modelli = pickle.load(open(con_periodo(RADICE_PROGETTO / cfg["paths"]["spf"], periodo), "rb"))
    inc = pd.read_parquet(RADICE_PROGETTO / cfg["paths"]["assegnati"])
    inc = inc[inc["esito"] == "assegnato"]

    centro = gpd.GeoSeries(gpd.points_from_xy([CENTRO_ROMA[0]], [CENTRO_ROMA[1]]),
                           crs="EPSG:4326").to_crs(pr.crs).iloc[0]
    pr["dist_centro_km"] = pr.geometry.distance(centro) / 1000
    pr["zona"] = pd.cut(pr["dist_centro_km"], [0, 3, 7, 12, 100],
                        labels=["< 3 km", "3-7 km", "7-12 km", "> 12 km"])
    pr["classe_bracci"] = np.where(pr["n_bracci"] >= 5, "5+",
                                   np.where(pr["n_bracci"] == 4, "4", "<=3"))

    coef_righe, sintesi, sotto, anni = [], [], [], []
    inc = inc[inc["data"].between(inizio_p, fine_p)]
    fine, inizio = fine_p, inizio_p
    for cat, d in pr.groupby("spf_categoria"):
        m = modelli[cat]
        a = float(m["alpha"])
        res = m["modello"]
        nomi = ["const"] + list(m["nomi_covariate"]) + ["alpha"]
        for nome, b, se, p in zip(nomi, res.params, res.bse, res.pvalues):
            coef_righe.append({"categoria": cat, "variabile": nome, "stima": b, "errore_std": se,
                               "p_value": p, "effetto_IRR": np.exp(b) if nome != "alpha" else np.nan})

        O = d["n_incidenti"].to_numpy(float)
        E = d["E_i"].to_numpy(float)
        r = O - E
        pearson = r / np.sqrt(E + a * E ** 2)
        oss = np.bincount(np.minimum(O.astype(int), 10), minlength=11)
        att = frequenze_attese(E, a)
        chi2 = float(np.sum((oss - att) ** 2 / att))
        llf_null = sm.NegativeBinomialP(O, np.ones((len(O), 1)), p=2,
                                        offset=d["log_n_anni"].to_numpy(float)).fit(disp=0).llf
        cure_f = cure(d["log_flusso"].to_numpy(float), r)
        cure_e = cure(E, r)
        dec = pd.qcut(d["E_i"], 10, labels=False, duplicates="drop")
        oe_dec = d.groupby(dec).apply(lambda g: g["n_incidenti"].sum() / g["E_i"].sum())
        dentro_ic = sum(lo <= 1 <= hi for lo, hi in
                        (oe_con_ic(g["n_incidenti"], g["E_i"], a)[1:] for _, g in d.groupby(dec)))
        I, p_moran = moran_residui(d, pearson)
        cv = validazione_incrociata(d, list(m["nomi_covariate"]))
        sintesi.append({
            "categoria": cat, "n_siti": len(d), "incidenti_O": int(O.sum()),
            "attesi_E": round(E.sum(), 1), "alpha": round(a, 3),
            "pseudo_R2_McFadden": round(1 - res.llf / llf_null, 3),
            "pearson_df": round(float(np.sum(pearson ** 2) / (len(d) - len(res.params))), 2),
            "siti_0_oss": int(oss[0]), "siti_0_att": round(att[0], 1),
            "chi2_distribuzione_conteggi": round(chi2, 1),
            "OE_decili_min": round(oe_dec.min(), 2), "OE_decili_max": round(oe_dec.max(), 2),
            "decili_con_1_nell_IC95": f"{dentro_ic}/{len(oe_dec)}",
            "CURE_flusso_fuori_bande": round(float(np.mean(np.abs(cure_f[1]) > 2 * cure_f[2])), 3),
            # Massimo scostamento in unita' della banda piu' larga (ai margini
            # la banda tende a zero e il rapporto punto per punto esplode).
            "CURE_flusso_max_sigma": round(float(np.max(np.abs(cure_f[1])) / cure_f[2].max()), 2),
            "CURE_E_fuori_bande": round(float(np.mean(np.abs(cure_e[1]) > 2 * cure_e[2])), 3),
            "moran_I_residui": round(I, 3), "moran_p": p_moran,
            **{k: round(v, 3) for k, v in cv.items()},
        })
        for var in ["classe_bracci", "flusso_imputato", "classe_min", "pgtu_max", "rotatoria",
                    "fermata_tpl", "zona", "origine"]:
            for val, g in d.groupby(var, observed=True):
                if len(g) < 20:
                    continue
                oe, lo, hi = oe_con_ic(g["n_incidenti"], g["E_i"], a)
                sotto.append({"categoria": cat, "sottogruppo": var, "valore": str(val),
                              "n_siti": len(g), "O": int(g["n_incidenti"].sum()),
                              "E": round(g["E_i"].sum(), 1), "O/E": round(oe, 3),
                              "IC95": f"{lo:.2f}-{hi:.2f}", "fuori_IC": not (lo <= 1 <= hi)})
        ids = set(d["id_int"])
        ci = inc[inc["id_int"].isin(ids)]
        giorni_tot = (fine - inizio).days + 1
        for anno, g in ci.groupby("anno"):
            g0 = max(pd.Timestamp(f"{anno}-01-01"), inizio)
            g1 = min(pd.Timestamp(f"{anno}-12-31"), fine)
            quota = ((g1 - g0).days + 1) / giorni_tot
            anni.append({"categoria": cat, "anno": int(anno), "O": len(g),
                         "E": round(E.sum() * quota, 1), "O/E": round(len(g) / (E.sum() * quota), 3)})
        grafici(cat, d, a, cartella)
        log.info("%s: Pearson/df %.2f | O/E decili %.2f-%.2f (%s con 1 nell'IC) | CURE flusso fuori %.0f%% "
                 "| CV O/E %.3f | Moran I %.3f (p %.3f)", cat, sintesi[-1]["pearson_df"],
                 oe_dec.min(), oe_dec.max(), sintesi[-1]["decili_con_1_nell_IC95"],
                 100 * sintesi[-1]["CURE_flusso_fuori_bande"], cv["OE_fuori_campione"], I, p_moran)

    cov = {c: list(m["nomi_covariate"]) for c, m in modelli.items()}
    # Validazione temporale: stima fino al 2022, verifica dopo; per un periodo
    # piu' corto, stima sulla prima meta' e verifica sulla seconda.
    taglio = pd.Timestamp("2023-01-01")
    if inizio >= taglio - pd.DateOffset(years=2):
        taglio = (inizio + (fine - inizio) / 2).normalize()
    vt = validazione_temporale(pr, inc, cov, taglio)
    vt.to_csv(cartella / "validazione_temporale.csv", index=False)
    log.info("Validazione temporale (taglio %s):\n%s", taglio.date(),
             vt.round(3).to_string(index=False))

    pd.DataFrame(coef_righe).to_csv(cartella / "coefficienti.csv", index=False)
    pd.DataFrame(sintesi).to_csv(cartella / "sintesi.csv", index=False)
    pd.DataFrame(sotto).to_csv(cartella / "sottogruppi.csv", index=False)
    pd.DataFrame(anni).to_csv(cartella / "per_anno.csv", index=False)
    log.info("Report in %s", cartella)


if __name__ == "__main__":
    main(carica_config())
