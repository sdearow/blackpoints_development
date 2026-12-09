"""Callback Dash per interattivita' — Black Point Roma."""

from __future__ import annotations

import logging
import traceback
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, html, dash_table
from dash.exceptions import PreventUpdate

try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None

from dashboard.layouts import COLORI_FASCE, ORDINE_FASCE

log = logging.getLogger("dashboard.callbacks")

_SFONDO = "#ffffff"
_TESTO = "#1f2937"
_GRIGLIA = "#e5e7eb"

_LAYOUT_BASE = dict(
    paper_bgcolor=_SFONDO,
    plot_bgcolor=_SFONDO,
    font_color=_TESTO,
    margin=dict(l=40, r=20, t=20, b=40),
)

_ScatterMap = getattr(go, "Scattermap", None) or getattr(go, "Scattermapbox", None)
_MAP_KEY = "map" if hasattr(go, "Scattermap") else "mapbox"

# Sequential YlOrRd 8-class for excess EPDO gradient (low → high).
_SCALA_EPDO = [
    "#ffffb2", "#fed976", "#feb24c", "#fd8d3c",
    "#fc4e2a", "#e31a1c", "#bd0026", "#800026",
]


def _figura_vuota(messaggio: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        **_LAYOUT_BASE,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[dict(text=messaggio, showarrow=False,
                          font=dict(color="#6b7280", size=13))],
    )
    return fig


def _msg_placeholder(testo: str) -> Any:
    return html.P(testo, style={"color": "#6b7280", "fontStyle": "italic",
                                "fontSize": "14px"})


def _icp_da_pesi(d: pd.DataFrame, pesi: dict) -> pd.Series:
    """Calcola la serie ICP da pesi (non normalizzati) e componenti A..D."""
    tot = sum(pesi.values()) or 1
    wA, wB, wC, wD = (pesi["A"] / tot, pesi["B"] / tot,
                      pesi["C"] / tot, pesi["D"] / tot)
    return (wA * d["A_norm"].fillna(0) + wB * d["B_norm"].fillna(0)
            + wC * d["C_norm"].fillna(0) + wD * d["D_norm"].fillna(0))


def _ricalcola_icp_fasce(df: pd.DataFrame, pesi: dict) -> pd.DataFrame:
    """Ricalcola ICP e fasce con pesi custom, restituendo una copia.

    Fasce (stessa regola della pipeline i03): monitoraggio se il sito non ha
    eccesso EPDO positivo; gli altri divisi in quartili di ICP, per tipo di
    sito. I percentili fissi sull'intera distribuzione lasciavano vuote
    alcune fasce a causa dei molti siti con ICP identico.
    """
    out = df.copy()
    out["ICP"] = _icp_da_pesi(df, pesi)
    out["fascia_priorita"] = "monitoraggio"
    pos = out["excess_EPDO_i"].fillna(0) > 0
    for _, g in out[pos].groupby("tipo_sito"):
        if len(g) >= 4:
            rango = g["ICP"].rank(method="first") + g["excess_EPDO_i"].rank(method="first") / 1e6
            out.loc[g.index, "fascia_priorita"] = pd.qcut(
                rango, 4, labels=["bassa", "media", "alta", "altissima"]).astype(str)
    return out


def _primi(d: pd.DataFrame, col: str, n: int) -> pd.DataFrame:
    """Primi ``n`` siti per ``col``; a parita' (ICP saturato a 100 oltre il
    99-esimo percentile) decide l'eccesso EPDO."""
    chiavi = [col] + (["excess_EPDO_i"] if col != "excess_EPDO_i"
                      and "excess_EPDO_i" in d.columns else [])
    return d.sort_values(chiavi, ascending=False).head(n)


# Pesi di default: l'ICP coincide con la componente A (Eccesso EB-EPDO).
_PESI_DEFAULT = {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}


def _tabella_ranking(d: pd.DataFrame, icp: pd.Series, n: int = 25) -> Any:
    """Costruisce una DataTable col ranking top-N per ICP dato."""
    dd = d.copy()
    dd["ICP"] = icp.loc[dd.index].values
    dd = _primi(dd, "ICP", n)
    dd.insert(0, "Pos.", range(1, len(dd) + 1))
    rinomina = {
        "Pos.": "Pos.",
        "toponimo": "Sito",
        "ICP": "ICP",
        "n_incidenti": "Inc.",
        "excess_EPDO_i": "Ecc. EPDO",
    }
    cols = [c for c in ["Pos.", "toponimo", "ICP", "n_incidenti",
                        "excess_EPDO_i"] if c in dd.columns]
    dd = dd[cols].round(2)
    if dd.empty:
        return _msg_placeholder("Nessun sito per i filtri selezionati.")
    return dash_table.DataTable(
        data=dd.to_dict("records"),
        columns=[{"name": rinomina.get(c, c), "id": c} for c in cols],
        page_size=15,
        sort_action="native",
        style_header={"backgroundColor": "#e5e7eb", "color": _TESTO,
                      "fontWeight": "600", "fontSize": "11px", "border": "none"},
        style_cell={"backgroundColor": _SFONDO, "color": _TESTO,
                    "fontSize": "11px", "border": f"1px solid {_GRIGLIA}",
                    "padding": "4px 8px", "maxWidth": "220px",
                    "overflow": "hidden", "textOverflow": "ellipsis"},
    )


def registra_callbacks(
    app: Any, df: pd.DataFrame,
    equita: dict | None = None,
    scenari: dict | None = None,
    valutazioni: pd.DataFrame | None = None,
    classifiche: dict[str, pd.DataFrame] | None = None,
) -> None:
    from dashboard.layouts import (tab_mappa, tab_spf, tab_eb, tab_classifiche,
                                   tab_sensitivita, tab_decisionale,
                                   tab_equita, tab_scenari,
                                   tab_valutazione)

    # ==================================================================
    # Callback 1: switch tab
    # ==================================================================
    @app.callback(
        Output("contenuto-tab", "children"),
        Input("tabs-principale", "value"),
    )
    def cambia_tab(valore: str) -> Any:
        if valore == "classifiche":
            if classifiche is None:
                return _msg_placeholder(
                    "Classifiche non trovate: eseguire prima i05_verifica_priorita "
                    "(run_pipeline_intersezioni).")
            return tab_classifiche()
        if valore == "mappa":
            return tab_mappa()
        if valore == "spf":
            return tab_spf()
        if valore == "eb":
            return tab_eb()
        if valore == "sensitivita":
            return tab_sensitivita()
        if valore == "equita":
            if equita is None:
                return _msg_placeholder(
                    "Dati equita' non trovati: eseguire prima la pipeline "
                    "(s0c censimento, s0d interventi, s08 equita)."
                )
            return tab_equita()
        if valore == "scenari":
            if scenari is None:
                return _msg_placeholder(
                    "Scenari non trovati: eseguire prima s09_ottimizzazione."
                )
            return tab_scenari()
        if valore == "valutazione":
            if valutazioni is None:
                return _msg_placeholder(
                    "Valutazioni non trovate: eseguire prima s10_valutazione."
                )
            return tab_valutazione()
        return tab_decisionale()

    if classifiche is not None:
        _registra_callbacks_classifiche(app, classifiche)
    if equita is not None:
        _registra_callbacks_equita(app, equita)
    if scenari is not None:
        _registra_callbacks_scenari(app, scenari)
    if valutazioni is not None:
        _registra_callbacks_valutazione(app, valutazioni)

    # ==================================================================
    # Callback 1b: aggiorna store pesi dagli slider
    # ==================================================================
    @app.callback(
        Output("pesi-correnti", "data"),
        Input("peso-A", "value"),
        Input("peso-B", "value"),
        Input("peso-C", "value"),
        Input("peso-D", "value"),
    )
    def aggiorna_pesi(pA, pB, pC, pD):
        return {"A": pA or 0, "B": pB or 0, "C": pC or 0, "D": pD or 0}

    # ==================================================================
    # Callback 2: mappa principale
    # ==================================================================
    @app.callback(
        Output("mappa-principale", "figure"),
        Input("filtro-tipo", "value"),
        Input("filtro-fascia", "value"),
        Input("slider-top-n", "value"),
        Input("pesi-correnti", "data"),
        Input("filtro-intersezioni", "value"),
        Input("filtro-metrica", "value"),
        Input("filtro-hin", "value"),
    )
    def aggiorna_mappa(tipi, fasce, top_n, pesi, filtro_int, metrica, filtro_hin):
        try:
            df_w = _ricalcola_icp_fasce(df, pesi) if pesi else df

            mask = df_w["tipo_sito"].isin(tipi or []) & df_w["fascia_priorita"].isin(fasce or [])

            if filtro_int and filtro_int != "tutte" and "intersezione" in (tipi or []):
                is_sem = filtro_int == "semaforizzata"
                mask = mask & (
                    (df_w["tipo_sito"] != "intersezione")
                    | (df_w["is_semaforizzata"].fillna(False) == is_sem)
                )

            # Il flag HIN esiste solo sui segmenti: il filtro li restringe
            # alla High Injury Network e lascia intatte le intersezioni.
            if filtro_hin == "hin" and "is_hin" in df_w.columns:
                mask = mask & (
                    (df_w["tipo_sito"] != "segmento")
                    | (df_w["is_hin"].fillna(False).astype(bool))
                )

            metrica_col = metrica if metrica in df_w.columns else "ICP"
            sub = _primi(df_w.loc[mask], metrica_col, top_n)

            fig = go.Figure()

            # --- Color binning by excess_EPDO_i ---
            epdo_col = "excess_EPDO_i"
            if epdo_col not in sub.columns or sub[epdo_col].isna().all():
                epdo_col = "ICP"
            epdo_vals = sub[epdo_col].fillna(0)

            n_palette = len(_SCALA_EPDO)
            if len(epdo_vals) < 2 or epdo_vals.nunique() < 2:
                sub = sub.copy()
                sub["_cbin"] = 0
                bin_edges = [epdo_vals.min(), epdo_vals.max()]
                n_bins_actual = 1
            else:
                sub = sub.copy()
                try:
                    sub["_cbin"], bin_edges = pd.qcut(
                        epdo_vals, q=n_palette, retbins=True,
                        labels=False, duplicates="drop")
                    sub["_cbin"] = sub["_cbin"].fillna(0).astype(int)
                    n_bins_actual = int(sub["_cbin"].max()) + 1
                except (ValueError, TypeError):
                    sub["_cbin"] = 0
                    bin_edges = [epdo_vals.min(), epdo_vals.max()]
                    n_bins_actual = 1

            # Map bin index → color (spread across palette evenly)
            if n_bins_actual >= n_palette:
                bin_colors = _SCALA_EPDO[:n_bins_actual]
            elif n_bins_actual == 1:
                bin_colors = [_SCALA_EPDO[n_palette // 2]]
            else:
                step = (n_palette - 1) / max(n_bins_actual - 1, 1)
                bin_colors = [_SCALA_EPDO[int(round(i * step))]
                              for i in range(n_bins_actual)]

            bin_labels = []
            for i in range(n_bins_actual):
                lo = bin_edges[i] if i < len(bin_edges) else bin_edges[-1]
                hi = (bin_edges[i + 1] if i + 1 < len(bin_edges)
                      else bin_edges[-1])
                bin_labels.append(f"{lo:.0f}–{hi:.0f}")

            bins_shown = set()

            # --- Segments as lines ---
            seg = (sub[sub["tipo_sito"] == "segmento"]
                   if "segmento" in (tipi or []) else sub.iloc[:0])
            has_coords = ("geom_coords" in seg.columns) if not seg.empty else False

            if not seg.empty and has_coords:
                for bi in range(n_bins_actual):
                    seg_b = seg[seg["_cbin"] == bi]
                    if seg_b.empty:
                        continue
                    lats, lons = [], []
                    for coords in seg_b["geom_coords"]:
                        if not isinstance(coords, list) or not coords:
                            continue
                        for c in coords:
                            lons.append(c[0])
                            lats.append(c[1])
                        lons.append(None)
                        lats.append(None)

                    if lats:
                        bins_shown.add(bi)
                        fig.add_trace(_ScatterMap(
                            lat=lats, lon=lons,
                            mode="lines",
                            line=dict(color=bin_colors[bi], width=3),
                            name=f"Ecc. EPDO {bin_labels[bi]}",
                            legendgroup=f"ebin_{bi}",
                            hoverinfo="skip",
                        ))

                hover_seg = [
                    f"<b>{t}</b><br>Ecc. EPDO: {epdo:.1f}"
                    f"<br>Inc: {int(n)} | ICP: {icp:.1f}"
                    for t, epdo, n, icp in zip(
                        seg["toponimo"],
                        seg[epdo_col],
                        seg.get("n_incidenti", pd.Series(0, index=seg.index)),
                        seg["ICP"])
                ]
                fig.add_trace(_ScatterMap(
                    lat=seg["lat"].values, lon=seg["lon"].values,
                    mode="markers",
                    marker=dict(size=3, opacity=0.01,
                                color=[bin_colors[int(b)]
                                       for b in seg["_cbin"]]),
                    text=hover_seg, hoverinfo="text",
                    showlegend=False,
                    customdata=seg.index.tolist(),
                    name="",
                ))
            elif not seg.empty:
                for bi in range(n_bins_actual):
                    seg_b = seg[seg["_cbin"] == bi]
                    if seg_b.empty:
                        continue
                    bins_shown.add(bi)
                    hover = [
                        f"<b>{t}</b><br>Ecc. EPDO: {epdo:.1f}"
                        f"<br>Inc: {int(n)}"
                        for t, epdo, n in zip(
                            seg_b["toponimo"], seg_b[epdo_col],
                            seg_b.get("n_incidenti",
                                      pd.Series(0, index=seg_b.index)))
                    ]
                    fig.add_trace(_ScatterMap(
                        lat=seg_b["lat"].values, lon=seg_b["lon"].values,
                        mode="markers",
                        marker=dict(size=7, opacity=0.85,
                                    color=bin_colors[bi]),
                        text=hover, hoverinfo="text",
                        name=f"Ecc. EPDO {bin_labels[bi]}",
                        legendgroup=f"ebin_{bi}",
                        customdata=seg_b.index.tolist(),
                    ))

            # --- Intersections as points ---
            inter = (sub[sub["tipo_sito"] == "intersezione"]
                     if "intersezione" in (tipi or []) else sub.iloc[:0])
            if not inter.empty:
                topo_int = inter["toponimo"].where(
                    inter["toponimo"].astype(str).str.strip() != "",
                    other=inter.get(
                        "id_nodo", pd.Series("", index=inter.index)
                    ).apply(lambda x: f"Int. #{int(x)}"
                            if pd.notna(x) else "Intersezione"))
                for bi in range(n_bins_actual):
                    int_b = inter[inter["_cbin"] == bi]
                    if int_b.empty:
                        continue
                    show_leg = bi not in bins_shown
                    bins_shown.add(bi)
                    hover = [
                        f"<b>{t}</b><br>Ecc. EPDO: {epdo:.1f}"
                        f"<br>Inc: {int(n)} | ICP: {icp:.1f}"
                        for t, epdo, n, icp in zip(
                            topo_int.loc[int_b.index],
                            int_b[epdo_col],
                            int_b.get("n_incidenti",
                                      pd.Series(0, index=int_b.index)),
                            int_b["ICP"])
                    ]
                    fig.add_trace(_ScatterMap(
                        lat=int_b["lat"].values, lon=int_b["lon"].values,
                        mode="markers",
                        marker=dict(size=9, opacity=0.9,
                                    color=bin_colors[bi]),
                        text=hover, hoverinfo="text",
                        name=f"Ecc. EPDO {bin_labels[bi]}",
                        legendgroup=f"ebin_{bi}",
                        showlegend=show_leg,
                        customdata=int_b.index.tolist(),
                    ))

            layout_map = {
                _MAP_KEY: dict(
                    style="open-street-map",
                    center=dict(lat=41.9028, lon=12.4964),
                    zoom=11,
                ),
            }
            map_layout = {**_LAYOUT_BASE, **layout_map,
                          "margin": dict(l=0, r=0, t=0, b=0)}
            fig.update_layout(
                **map_layout,
                legend=dict(bgcolor="#ffffff", font=dict(color=_TESTO, size=10),
                            x=0.01, y=0.99, xanchor="left", yanchor="top"),
                showlegend=True, uirevision="mappa",
            )
            return fig
        except Exception:
            log.error("Errore in aggiorna_mappa:\n%s", traceback.format_exc())
            return _figura_vuota("Errore nel rendering della mappa")

    # ==================================================================
    # Callback 3: sito selezionato
    # ==================================================================
    @app.callback(
        Output("sito-selezionato", "data"),
        Input("mappa-principale", "clickData"),
    )
    def aggiorna_sito_sel(click_data):
        if not click_data:
            raise PreventUpdate
        pt = click_data["points"][0]
        idx = pt.get("customdata")
        if idx is None:
            idx = pt.get("pointIndex")
        if idx is None:
            raise PreventUpdate
        if isinstance(idx, list):
            idx = idx[0]
        try:
            return df.loc[idx].to_dict()
        except KeyError:
            raise PreventUpdate

    # ==================================================================
    # Callback 4: dettaglio sito
    # ==================================================================
    @app.callback(
        Output("dettaglio-header", "children"),
        Output("radar-componenti", "figure"),
        Output("bar-gravita", "figure"),
        Input("sito-selezionato", "data"),
    )
    def aggiorna_dettaglio(sito):
        if not sito:
            v = _figura_vuota("Nessun sito selezionato")
            return [_msg_placeholder("Seleziona un sito sulla mappa.")], v, v

        try:
            fascia = sito.get("fascia_priorita", "")
            colore = COLORI_FASCE.get(fascia, _TESTO)
            nome_raw = sito.get("toponimo", "")
            nome = nome_raw if isinstance(nome_raw, str) and nome_raw.strip() else (
                f"Intersezione #{sito.get('id_nodo', '')}" if sito.get("tipo_sito") == "intersezione"
                else str(sito.get("id_segmento", "Sito")))

            icp = sito.get("ICP", 0)
            tipo = sito.get("tipo_sito", "")

            header = [
                html.Div([
                    html.Span(fascia.upper(),
                              style={"backgroundColor": colore, "color": "#ffffff",
                                     "borderRadius": "4px", "padding": "2px 8px",
                                     "fontSize": "11px", "fontWeight": "700"}),
                    html.Span(f"  ICP: {icp:.1f}",
                              style={"color": _TESTO, "fontSize": "13px",
                                     "marginLeft": "8px"}),
                ], style={"marginBottom": "8px"}),
                html.P(nome, style={"color": _TESTO, "fontWeight": "600",
                                    "fontSize": "14px", "margin": "0"}),
                html.P(f"{tipo.capitalize()} | Inc: {int(sito.get('n_incidenti',0))} | "
                       f"Costo: {sito.get('costo_sociale_eccesso_eur',0):,.0f} EUR",
                       style={"color": "#6b7280", "fontSize": "12px",
                              "margin": "4px 0 0 0"}),
            ]

            vals = [sito.get("A_norm", 0), sito.get("B_norm", 0),
                    sito.get("C_norm", 0), sito.get("D_norm", 0)]
            labs = ["Eccesso EB", "Severita'", "Vulnerabilita'", "Disp. vel."]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=labs + [labs[0]], fill="toself",
                fillcolor="rgba(231,76,60,0.25)",
                line=dict(color="#e74c3c", width=2), name="Sito"))
            fig_r.add_trace(go.Scatterpolar(
                r=[50]*5, theta=labs + [labs[0]],
                line=dict(color="#6b7280", width=1, dash="dot"), name="Media"))
            fig_r.update_layout(
                **{**_LAYOUT_BASE, "margin": dict(l=30, r=30, t=20, b=20)},
                polar=dict(bgcolor=_SFONDO,
                           radialaxis=dict(range=[0, 100], gridcolor=_GRIGLIA,
                                           tickfont=dict(size=9, color="#6b7280")),
                           angularaxis=dict(gridcolor=_GRIGLIA,
                                            tickfont=dict(size=10, color=_TESTO))),
                showlegend=True,
                legend=dict(font=dict(size=9, color=_TESTO), bgcolor=_SFONDO),
            )

            grav = {"Mortali": int(sito.get("n_mortali", 0)),
                    "Feriti": int(sito.get("n_feriti", 0)),
                    "Solo danni": int(sito.get("n_solo_danni", 0))}
            fig_b = go.Figure(go.Bar(
                x=list(grav.values()), y=list(grav.keys()), orientation="h",
                marker_color=["#8b0000", "#e67e22", "#f1c40f"]))
            fig_b.update_layout(**{**_LAYOUT_BASE, "margin": dict(l=80, r=20, t=10, b=30)},
                                xaxis=dict(gridcolor=_GRIGLIA, tickfont=dict(size=10)),
                                yaxis=dict(tickfont=dict(size=10)))
            return header, fig_r, fig_b
        except Exception:
            log.error("Errore in aggiorna_dettaglio:\n%s", traceback.format_exc())
            v = _figura_vuota("Errore")
            return [_msg_placeholder("Errore nel dettaglio.")], v, v

    # ==================================================================
    # Callback 5: Tab SPF — dropdown categorie
    # ==================================================================
    @app.callback(
        Output("spf-categoria", "options"),
        Input("spf-tipo-sito", "value"),
    )
    def aggiorna_categorie_spf(tipo):
        sub = df[df["tipo_sito"] == tipo]
        col = "spf_categoria" if "spf_categoria" in sub.columns else "categoria_spf"
        cats = sorted(sub[col].dropna().unique())
        return [{"label": c, "value": c} for c in cats]

    # ==================================================================
    # Callback 6: Tab SPF — grafici
    # ==================================================================
    @app.callback(
        Output("spf-scatter-oe", "figure"),
        Output("spf-residui", "figure"),
        Output("spf-hist-incidenti", "figure"),
        Output("spf-riepilogo-modelli", "children"),
        Input("spf-tipo-sito", "value"),
        Input("spf-categoria", "value"),
    )
    def aggiorna_spf(tipo, categorie):
        try:
            sub = df[df["tipo_sito"] == tipo].copy()
            col_cat = "spf_categoria" if "spf_categoria" in sub.columns else "categoria_spf"
            if categorie:
                sub = sub[sub[col_cat].isin(categorie)]
            sub = sub[sub["E_i"].notna() & (sub["E_i"] > 0)].copy()

            if sub.empty:
                v = _figura_vuota("Nessun dato")
                return v, v, v, _msg_placeholder("Nessun dato.")

            n_bins = min(20, max(5, len(sub) // 200))
            sub["E_bin"] = pd.qcut(sub["E_i"], q=n_bins, duplicates="drop")
            binned = sub.groupby("E_bin", observed=True).agg(
                E_media=("E_i", "mean"), O_media=("n_incidenti", "mean"),
                n_siti=("n_incidenti", "count")).reset_index()

            fig_oe = go.Figure()
            e_max = max(binned["E_media"].max(), binned["O_media"].max()) * 1.1
            fig_oe.add_trace(go.Scatter(
                x=[0, e_max], y=[0, e_max], mode="lines",
                line=dict(color="#6b7280", dash="dash", width=1), name="Bisettrice"))

            cats_uniche = sorted(sub[col_cat].unique())
            colori_cat = ["#8c1c2c", "#8c1c2c", "#2e7d32", "#c2410c",
                          "#6b21a8", "#0f766e", "#b7791f"]
            for i, cat in enumerate(cats_uniche):
                sc = sub[sub[col_cat] == cat]
                b = sc.groupby("E_bin", observed=True).agg(
                    E_media=("E_i", "mean"), O_media=("n_incidenti", "mean"),
                    n=("n_incidenti", "count")).reset_index()
                sz = (b["n"] / b["n"].max() * 14 + 4).clip(upper=20)
                fig_oe.add_trace(go.Scatter(
                    x=b["E_media"], y=b["O_media"], mode="markers+lines",
                    marker=dict(size=sz, color=colori_cat[i % len(colori_cat)],
                                opacity=0.8),
                    line=dict(color=colori_cat[i % len(colori_cat)], width=1),
                    name=cat, text=[f"n={v}" for v in b["n"]],
                    hoverinfo="text+x+y"))

            fig_oe.update_layout(**_LAYOUT_BASE,
                                 xaxis=dict(title="E (predetto SPF)", gridcolor=_GRIGLIA),
                                 yaxis=dict(title="O (osservato medio)", gridcolor=_GRIGLIA))

            # Residui di Pearson
            k = sub["k_spf"].clip(lower=1e-9)
            var_nb = sub["E_i"] + sub["E_i"] ** 2 * k
            residui = (sub["n_incidenti"] - sub["E_i"]) / np.sqrt(var_nb.clip(lower=1e-9))
            residui = residui.replace([np.inf, -np.inf], np.nan).dropna().clip(-5, 5)

            fig_res = go.Figure()
            fig_res.add_trace(go.Histogram(x=residui, nbinsx=60,
                                           marker_color="#8c1c2c", opacity=0.7))
            fig_res.add_vline(x=0, line_dash="dash", line_color="#6b7280")
            fig_res.update_layout(**_LAYOUT_BASE,
                                  xaxis=dict(title="Residuo di Pearson", gridcolor=_GRIGLIA),
                                  yaxis=dict(title="Frequenza", gridcolor=_GRIGLIA))

            # Istogramma incidenti
            fig_hist = go.Figure()
            inc_clip = sub["n_incidenti"].clip(
                upper=sub["n_incidenti"].quantile(0.99))
            fig_hist.add_trace(go.Histogram(x=inc_clip, nbinsx=50,
                                            marker_color="#2e7d32", opacity=0.7))
            fig_hist.update_layout(
                **_LAYOUT_BASE,
                xaxis=dict(title="N. incidenti per sito", gridcolor=_GRIGLIA),
                yaxis=dict(title="Frequenza", gridcolor=_GRIGLIA, type="log"))

            # Riepilogo modelli
            righe_mod = []
            for cat in cats_uniche:
                sc = sub[sub[col_cat] == cat]
                righe_mod.append({
                    "Categoria": cat,
                    "N siti": len(sc),
                    "Inc. totali": int(sc["n_incidenti"].sum()),
                    "k": f"{sc['k_spf'].iloc[0]:.4f}" if len(sc) > 0 else "-",
                    "E medio": f"{sc['E_i'].mean():.2f}",
                    "O medio": f"{sc['n_incidenti'].mean():.2f}",
                })
            tab_mod = dash_table.DataTable(
                data=righe_mod,
                columns=[{"name": k, "id": k}
                         for k in righe_mod[0]] if righe_mod else [],
                style_header={"backgroundColor": "#e5e7eb", "color": _TESTO,
                              "fontWeight": "600", "fontSize": "11px",
                              "border": "none"},
                style_cell={"backgroundColor": _SFONDO, "color": _TESTO,
                            "fontSize": "11px",
                            "border": f"1px solid {_GRIGLIA}",
                            "padding": "4px 8px"},
            )
            return fig_oe, fig_res, fig_hist, tab_mod
        except Exception:
            log.error("Errore in aggiorna_spf:\n%s", traceback.format_exc())
            v = _figura_vuota("Errore nel calcolo")
            return v, v, v, _msg_placeholder("Errore.")

    # ==================================================================
    # Callback 7: Tab EB
    # ==================================================================
    @app.callback(
        Output("eb-hist-excess", "figure"),
        Output("eb-hist-epdo", "figure"),
        Output("eb-scatter-peso", "figure"),
        Output("eb-tabella-top", "data"),
        Output("eb-tabella-top", "columns"),
        Input("eb-tipo-sito", "value"),
    )
    def aggiorna_eb(tipo):
        try:
            sub = df[df["tipo_sito"] == tipo].copy()
            sub = sub[sub["excess_i"].notna()]
            if sub.empty:
                v = _figura_vuota("Nessun dato")
                return v, v, v, [], []

            ex_clip = sub["excess_i"].clip(
                lower=sub["excess_i"].quantile(0.01),
                upper=sub["excess_i"].quantile(0.99))
            fig_ex = go.Figure()
            fig_ex.add_trace(go.Histogram(x=ex_clip, nbinsx=80,
                                          marker_color="#8c1c2c", opacity=0.7))
            fig_ex.add_vline(x=0, line_dash="dash", line_color="#8c1c2c")
            fig_ex.update_layout(
                **_LAYOUT_BASE,
                xaxis=dict(title="excess_i (EB - E)", gridcolor=_GRIGLIA),
                yaxis=dict(title="Frequenza", gridcolor=_GRIGLIA))

            epdo_clip = sub["excess_EPDO_i"].clip(
                lower=sub["excess_EPDO_i"].quantile(0.01),
                upper=sub["excess_EPDO_i"].quantile(0.99))
            fig_epdo = go.Figure()
            fig_epdo.add_trace(go.Histogram(x=epdo_clip, nbinsx=80,
                                            marker_color="#8c1c2c", opacity=0.7))
            fig_epdo.add_vline(x=0, line_dash="dash", line_color="#8c1c2c")
            fig_epdo.update_layout(
                **_LAYOUT_BASE,
                xaxis=dict(title="excess EPDO", gridcolor=_GRIGLIA),
                yaxis=dict(title="Frequenza", gridcolor=_GRIGLIA))

            fig_w = go.Figure()
            samp = sub.sample(min(5000, len(sub)), random_state=42)
            fig_w.add_trace(go.Scatter(
                x=samp["n_incidenti"], y=samp["w_i"], mode="markers",
                marker=dict(size=3, color="#2e7d32", opacity=0.4),
                hoverinfo="x+y"))
            fig_w.update_layout(
                **_LAYOUT_BASE,
                xaxis=dict(title="N. incidenti osservati",
                           gridcolor=_GRIGLIA, type="log"),
                yaxis=dict(title="Peso EB (w_i)", gridcolor=_GRIGLIA,
                           range=[0, 1.05]))

            col_nome = "toponimo"
            cols_show = [col_nome, "n_incidenti", "E_i", "EB_i", "excess_i",
                         "excess_EPDO_i", "costo_sociale_eccesso_eur"]
            cols_show = [c for c in cols_show if c in sub.columns]
            top = sub.nlargest(30, "excess_EPDO_i")[cols_show].round(2)
            return (fig_ex, fig_epdo, fig_w,
                    top.to_dict("records"),
                    [{"name": c, "id": c} for c in cols_show])
        except Exception:
            log.error("Errore in aggiorna_eb:\n%s", traceback.format_exc())
            v = _figura_vuota("Errore")
            return v, v, v, [], []

    # ==================================================================
    # Callback 8a: Tab Sensitivita' — opzioni dropdown categoria segmenti
    # ==================================================================
    @app.callback(
        Output("sens-filtro-categoria", "options"),
        Input("tabs-principale", "value"),
    )
    def aggiorna_cat_sens(tab):
        col = "spf_categoria" if "spf_categoria" in df.columns else "categoria_spf"
        seg = df[df["tipo_sito"] == "segmento"]
        cats = sorted(seg[col].dropna().unique())
        return [{"label": c, "value": c} for c in cats]

    # ==================================================================
    # Callback 8b: Tab Sensitivita' — ranking default vs pesi custom
    # ==================================================================
    @app.callback(
        Output("pesi-normalizzati", "children"),
        Output("sens-rho-seg", "children"),
        Output("sens-rho-int", "children"),
        Output("sens-rank-seg-default", "children"),
        Output("sens-rank-int-default", "children"),
        Output("sens-rank-seg-nuovo", "children"),
        Output("sens-rank-int-nuovo", "children"),
        Input("peso-A", "value"),
        Input("peso-B", "value"),
        Input("peso-C", "value"),
        Input("peso-D", "value"),
        Input("sens-filtro-categoria", "value"),
        Input("sens-filtro-int", "value"),
    )
    def aggiorna_sensitivita(pA, pB, pC, pD, categorie, tipo_int):
        try:
            pesi = {"A": pA or 0, "B": pB or 0, "C": pC or 0, "D": pD or 0}
            tot = sum(pesi.values()) or 1
            wA, wB, wC, wD = (pesi["A"] / tot, pesi["B"] / tot,
                              pesi["C"] / tot, pesi["D"] / tot)
            pesi_txt = (f"Normalizzati: A={wA:.2f}  B={wB:.2f}  "
                        f"C={wC:.2f}  D={wD:.2f}")

            col_cat = ("spf_categoria" if "spf_categoria" in df.columns
                       else "categoria_spf")

            # Sottoinsiemi filtrati.
            seg = df[df["tipo_sito"] == "segmento"].copy()
            if categorie:
                seg = seg[seg[col_cat].isin(categorie)]

            inter = df[df["tipo_sito"] == "intersezione"].copy()
            if tipo_int and tipo_int != "tutte" and "is_semaforizzata" in inter.columns:
                vuoi_sem = tipo_int == "semaforizzata"
                inter = inter[inter["is_semaforizzata"].fillna(False) == vuoi_sem]

            # ICP default (solo Eccesso EPDO) e personalizzato.
            icp_seg_def = _icp_da_pesi(seg, _PESI_DEFAULT)
            icp_int_def = _icp_da_pesi(inter, _PESI_DEFAULT)
            icp_seg_new = _icp_da_pesi(seg, pesi)
            icp_int_new = _icp_da_pesi(inter, pesi)

            # Spearman rho fra ranking default e personalizzato (per tipo).
            def _rho(icp_def: pd.Series, icp_new: pd.Series) -> float:
                if sp_stats is None or len(icp_def) < 11:
                    return float("nan")
                r_def = icp_def.rank(ascending=False, method="min")
                r_new = icp_new.rank(ascending=False, method="min")
                ok = r_def.notna() & r_new.notna()
                if ok.sum() < 11:
                    return float("nan")
                rho, _ = sp_stats.spearmanr(r_def[ok], r_new[ok])
                return rho

            def _rho_span(label: str, rho: float) -> Any:
                if not np.isfinite(rho):
                    return html.Span(f"{label}: N/D",
                                     style={"color": "#6b7280"})
                colore = ("#2e7d32" if rho > 0.95
                          else "#b7791f" if rho > 0.85 else "#8c1c2c")
                return html.Span(f"{label}: {rho:.3f}",
                                 style={"color": colore})

            rho_seg = _rho(icp_seg_def, icp_seg_new)
            rho_int = _rho(icp_int_def, icp_int_new)

            return (
                pesi_txt,
                _rho_span("Segmenti", rho_seg),
                _rho_span("Intersezioni", rho_int),
                _tabella_ranking(seg, icp_seg_def),
                _tabella_ranking(inter, icp_int_def),
                _tabella_ranking(seg, icp_seg_new),
                _tabella_ranking(inter, icp_int_new),
            )
        except Exception:
            log.error("Errore in aggiorna_sensitivita:\n%s",
                      traceback.format_exc())
            err = _msg_placeholder("Errore")
            return ("Errore", "", "", err, err, err, err)

    # ==================================================================
    # Callback 9: Tab Decisionale — dropdown categorie
    # ==================================================================
    @app.callback(
        Output("dec-filtro-categoria", "options"),
        Input("tabs-principale", "value"),
    )
    def aggiorna_cat_dec(tab):
        col = "spf_categoria" if "spf_categoria" in df.columns else "categoria_spf"
        cats = sorted(df[col].dropna().unique())
        return [{"label": c, "value": c} for c in cats]

    # ==================================================================
    # Callback 10: Tab Decisionale — grafici e tabella
    # ==================================================================
    @app.callback(
        Output("scatter-matrice", "figure"),
        Output("bar-fasce", "figure"),
        Output("tabella-top", "data"),
        Output("tabella-top", "columns"),
        Input("tabs-principale", "value"),
        Input("dec-filtro-categoria", "value"),
        Input("pesi-correnti", "data"),
    )
    def aggiorna_decisionale(tab, categorie, pesi):
        if tab != "decisionale":
            raise PreventUpdate

        try:
            df_w = _ricalcola_icp_fasce(df, pesi) if pesi else df
            col_cat = ("spf_categoria" if "spf_categoria" in df_w.columns
                       else "categoria_spf")
            sub = df_w.copy()
            if categorie:
                sub = sub[sub[col_cat].isin(categorie)]

            fig_sc = go.Figure()
            for fascia in ORDINE_FASCE:
                pf = sub[sub["fascia_priorita"] == fascia]
                if pf.empty:
                    continue
                samp = pf.sample(min(2000, len(pf)), random_state=42)
                fig_sc.add_trace(go.Scatter(
                    x=samp["excess_EPDO_i"].clip(lower=-50),
                    y=samp["B_norm"], mode="markers",
                    marker=dict(size=4, color=COLORI_FASCE[fascia], opacity=0.6),
                    name=fascia.capitalize(),
                    text=[f"ICP: {v:.1f}" for v in samp["ICP"]],
                    hoverinfo="text"))
            fig_sc.update_layout(
                **_LAYOUT_BASE,
                xaxis=dict(title="Eccesso EPDO", gridcolor=_GRIGLIA,
                           zeroline=True, zerolinecolor="#6b7280"),
                yaxis=dict(title="Severita' (norm.)", gridcolor=_GRIGLIA,
                           zeroline=True, zerolinecolor="#6b7280"),
                legend=dict(bgcolor=_SFONDO,
                            font=dict(size=10, color=_TESTO)))

            cs = (sub[sub["tipo_sito"] == "segmento"]["fascia_priorita"]
                  .value_counts().reindex(ORDINE_FASCE, fill_value=0))
            ci = (sub[sub["tipo_sito"] == "intersezione"]["fascia_priorita"]
                  .value_counts().reindex(ORDINE_FASCE, fill_value=0))
            barre = []
            if cs.sum() > 0:
                barre.append(go.Bar(name="Segmenti", x=ORDINE_FASCE, y=cs.values,
                                    marker_color=[COLORI_FASCE[f] for f in ORDINE_FASCE],
                                    opacity=0.85))
            if ci.sum() > 0:
                barre.append(go.Bar(name="Intersezioni", x=ORDINE_FASCE, y=ci.values,
                                    marker_color=[COLORI_FASCE[f] for f in ORDINE_FASCE],
                                    opacity=0.5 if cs.sum() > 0 else 0.85))
            fig_bar = go.Figure(barre)
            fig_bar.update_layout(
                **_LAYOUT_BASE, barmode="group",
                xaxis=dict(tickfont=dict(size=10)),
                yaxis=dict(gridcolor=_GRIGLIA, tickfont=dict(size=10)),
                legend=dict(bgcolor=_SFONDO,
                            font=dict(size=10, color=_TESTO)))

            cols_tab = ["rank", "tipo_sito", "toponimo", "fascia_priorita",
                        "ICP", "A_norm", "B_norm",
                        "C_norm", "D_norm", "n_incidenti", "excess_EPDO_i",
                        "costo_sociale_eccesso_eur"]
            top_combined = _primi(sub, "ICP", 50).copy()
            top_combined.insert(0, "rank", range(1, len(top_combined) + 1))
            cols_tab = [c for c in cols_tab if c in top_combined.columns]
            top_combined = top_combined[cols_tab].round(2)
            return (fig_sc, fig_bar,
                    top_combined.to_dict("records"),
                    [{"name": c, "id": c} for c in cols_tab])
        except Exception:
            log.error("Errore in aggiorna_decisionale:\n%s",
                      traceback.format_exc())
            v = _figura_vuota("Errore")
            return v, v, [], []


# =====================================================================
# Tab Equita' (Modulo B del PSS)
# =====================================================================


def _registra_callbacks_equita(app: Any, equita: dict) -> None:
    """Callback della tab Equita'. I dati pesanti (geojson semplificato,
    DataFrame delle sezioni abitate, indici pre-calcolati) arrivano da
    app._carica_equita; qui si fanno solo filtri e statistiche leggere
    (Gini/CI: O(n log n) su ~15k sezioni)."""
    from dashboard.layouts import COLORI_BIVARIATA, STILE_TITOLO_CARD
    from dash import html

    from src.utils.equity_utils import concentration_index, curva_lorenz, gini

    dfe: pd.DataFrame = equita["df"]
    geojson = equita["geojson"]
    indici = equita.get("indici", {})

    col_dot = sorted(c for c in dfe.columns if c.startswith("dot_"))
    _ChoroplethMap = (getattr(go, "Choroplethmap", None)
                      or getattr(go, "Choroplethmapbox", None))

    def _etichetta_tipo(col: str) -> str:
        return ("Tutti i tipi" if col == "dot_totale"
                else col.removeprefix("dot_").replace("_", " ").capitalize())

    def _colorscale_discreta(colori: list[str]) -> list[list]:
        k = len(colori)
        scala = []
        for i, c in enumerate(colori):
            scala.append([i / k, c])
            scala.append([(i + 1) / k, c])
        return scala

    @app.callback(
        Output("equita-tipo", "options"),
        Input("tabs-principale", "value"),
    )
    def popola_tipi(tab):
        return [{"label": _etichetta_tipo(c), "value": c} for c in col_dot]

    @app.callback(
        Output("equita-mappa", "figure"),
        Input("equita-vista", "value"),
        Input("equita-tipo", "value"),
    )
    def aggiorna_mappa_equita(vista, col_tipo):
        col_tipo = col_tipo if col_tipo in dfe.columns else "dot_totale"
        d = dfe
        custom = np.stack(
            [d["bisogno"].round(1), d["vulnerabilita"].round(1),
             d[col_tipo], d["pop_totale"].astype(int)], axis=-1,
        )
        hover = ("bisogno: %{customdata[0]}<br>"
                 "vulnerabilita': %{customdata[1]}<br>"
                 "dotazione: %{customdata[2]}<br>"
                 "popolazione: %{customdata[3]}<extra></extra>")
        kwargs: dict = {}

        if vista == "bivariata":
            classi = sorted(COLORI_BIVARIATA)
            codice = d["classe_bivariata"].map({c: i for i, c in enumerate(classi)})
            kwargs = dict(
                z=codice, zmin=0, zmax=len(classi),
                colorscale=_colorscale_discreta([COLORI_BIVARIATA[c] for c in classi]),
                showscale=False,
            )
        elif vista == "priority":
            kwargs = dict(
                z=d["equity_priority"].astype(int), zmin=0, zmax=2,
                colorscale=_colorscale_discreta(["#e5e7eb", "#8c1c2c"]),
                showscale=False,
            )
        elif vista == "lisa":
            cat = ["ns", "LL", "LH", "HH", "HL"]
            colori = ["#e5e7eb", "#8c1c2c", "#0f766e", "#2e7d32", "#8c1c2c"]
            codice = d["lisa_sig"].map({c: i for i, c in enumerate(cat)}).fillna(0)
            kwargs = dict(
                z=codice, zmin=0, zmax=len(cat),
                colorscale=_colorscale_discreta(colori), showscale=False,
            )
        else:
            col = {"bisogno": "bisogno", "vulnerabilita": "vulnerabilita",
                   "dotazione": col_tipo}[vista]
            z = d[col].astype(float)
            kwargs = dict(
                z=z, zmin=0, zmax=float(np.nanpercentile(z, 99)) or 1.0,
                colorscale="Viridis",
                colorbar=dict(title=dict(text=vista, font=dict(color="#1f2937")),
                              tickfont=dict(color="#1f2937")),
            )

        fig = go.Figure(_ChoroplethMap(
            geojson=geojson,
            locations=d["SEZ21_ID"],
            marker_line_width=0,
            marker_opacity=0.82,
            customdata=custom,
            hovertemplate=hover,
            **kwargs,
        ))
        fig.update_layout(
            **{_MAP_KEY: dict(style="carto-positron",
                              center=dict(lat=41.9, lon=12.5), zoom=9.7)},
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#f3f4f6",
            uirevision="equita",
        )
        return fig

    @app.callback(
        Output("equita-indici", "children"),
        Output("equita-lorenz", "figure"),
        Input("equita-tipo", "value"),
    )
    def aggiorna_indici(col_tipo):
        col_tipo = col_tipo if col_tipo in dfe.columns else "dot_totale"
        pop = dfe["pop_totale"].to_numpy(dtype=float)
        dot = dfe[col_tipo].to_numpy(dtype=float)
        bis = dfe["bisogno"].to_numpy(dtype=float)

        g = gini(dot, pop)
        ci = concentration_index(dot, bis, pop)
        n_prio = int(dfe["equity_priority"].sum())
        pop_prio = int(dfe.loc[dfe["equity_priority"], "pop_totale"].sum())

        stile_val = {"color": "#1f2937", "fontSize": "22px", "fontWeight": "700"}
        stile_lab = {"color": "#6b7280", "fontSize": "11px"}
        colore_ci = "#8c1c2c" if ci < 0 else "#2e7d32"
        pannello = [
            html.P("Indici sugli elementi filtrati", style=STILE_TITOLO_CARD),
            html.Div([
                html.Div(f"{ci:+.3f}", style={**stile_val, "color": colore_ci}),
                html.Div("concentration index "
                         + ("(pro-avvantaggiati)" if ci < 0 else "(pro-bisogno)"),
                         style=stile_lab),
            ], style={"marginBottom": "10px"}),
            html.Div([
                html.Div(f"{g:.3f}", style=stile_val),
                html.Div("Gini dotazione pro-capite", style=stile_lab),
            ], style={"marginBottom": "10px"}),
            html.Div([
                html.Div(f"{n_prio:,}".replace(",", "."), style=stile_val),
                html.Div("equity priority zones", style=stile_lab),
            ], style={"marginBottom": "10px"}),
            html.Div([
                html.Div(f"{pop_prio:,}".replace(",", "."), style=stile_val),
                html.Div("residenti nelle zone prioritarie", style=stile_lab),
            ]),
        ]

        curva = curva_lorenz(dot, pop)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(color="#d1d5db", dash="dash"),
                                 name="equidistribuzione", hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=curva["frac_pop"], y=curva["frac_dotazione"],
            mode="lines", line=dict(color="#8c1c2c", width=2),
            fill="tonexty", fillcolor="rgba(137,180,250,0.15)",
            name="Lorenz",
            hovertemplate="pop: %{x:.0%}<br>dotazione: %{y:.0%}<extra></extra>",
        ))
        fig.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font=dict(color="#1f2937", size=11),
            margin=dict(l=40, r=10, t=10, b=30),
            showlegend=False,
            xaxis=dict(title="quota popolazione", gridcolor="#e5e7eb",
                       tickformat=".0%"),
            yaxis=dict(title="quota dotazione", gridcolor="#e5e7eb",
                       tickformat=".0%"),
        )
        return pannello, fig

    @app.callback(
        Output("equita-sensibilita", "children"),
        Input("tabs-principale", "value"),
    )
    def tabella_sensibilita(tab):
        sens = indici.get("sensibilita", {})
        if not sens:
            return html.P("Nessuna analisi di sensibilita' disponibile.",
                          style={"color": "#6b7280", "fontSize": "12px"})
        righe = [html.Tr([
            html.Th("schema pesi", style={"textAlign": "left", "color": "#6b7280",
                                          "fontSize": "11px"}),
            html.Th("CI", style={"textAlign": "right", "color": "#6b7280",
                                 "fontSize": "11px"}),
        ])]
        ci_princ = (indici.get("indici", {}).get("dot_totale", {})
                    .get("concentration_index"))
        if ci_princ is not None:
            sens = {"principale": {"concentration_index_dot_totale": ci_princ},
                    **sens}
        for nome, v in sens.items():
            ci = v.get("concentration_index_dot_totale")
            righe.append(html.Tr([
                html.Td(nome, style={"color": "#1f2937", "fontSize": "12px"}),
                html.Td(f"{ci:+.3f}",
                        style={"textAlign": "right", "fontSize": "12px",
                               "color": "#8c1c2c" if ci < 0 else "#2e7d32"}),
            ]))
        return html.Table(righe, style={"width": "100%"})


# =====================================================================
# Tab Scenari / Ottimizzazione (Modulo C del PSS)
# =====================================================================


def _registra_callbacks_scenari(app: Any, scenari: dict) -> None:
    """Callback della tab Scenari. Nessuna ottimizzazione nei callback:
    lo slider seleziona uno degli scenari pre-calcolati da s09."""
    from dash import html

    scelte: pd.DataFrame = scenari["scelte"]
    indici = scenari["indici"]
    frontiera = pd.DataFrame(indici.get("frontiera", []))
    pesi_disponibili = sorted(scelte["peso_equita"].unique())

    def _scenario_vicino(w: float) -> float:
        return min(pesi_disponibili, key=lambda p: abs(p - float(w or 0)))

    @app.callback(
        Output("scenari-mappa", "figure"),
        Output("scenari-riepilogo", "children"),
        Output("scenari-pareto", "figure"),
        Output("scenari-tabella", "children"),
        Input("scenari-peso", "value"),
    )
    def aggiorna_scenario(w):
        w_sel = _scenario_vicino(w)
        sel = scelte[scelte["peso_equita"] == w_sel].sort_values("ordine")
        punto = frontiera[frontiera["peso_equita"] == w_sel].iloc[0]

        # --- Mappa: siti proposti ------------------------------------
        colori_tipo = {"segmento": "#8c1c2c", "intersezione": "#c2410c"}
        fig = go.Figure()
        for tipo, d in sel.groupby("tipo_sito"):
            fig.add_trace(_ScatterMap(
                lat=d["lat"], lon=d["lon"],
                mode="markers+text",
                marker=dict(size=16, color=colori_tipo.get(tipo, "#8c1c2c")),
                text=d["ordine"].astype(str),
                textfont=dict(size=9, color="#ffffff"),
                name=tipo,
                customdata=np.stack(
                    [d["toponimo"].fillna(""), d["excess_EPDO_i"].round(1)],
                    axis=-1),
                hovertemplate=("<b>#%{text}</b> %{customdata[0]}<br>"
                               "eccesso EPDO: %{customdata[1]}"
                               "<extra></extra>"),
            ))
        fig.update_layout(
            **{_MAP_KEY: dict(style="carto-positron",
                              center=dict(lat=41.9, lon=12.5), zoom=10)},
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#f3f4f6",
            legend=dict(font=dict(color=_TESTO), bgcolor="#ffffff",
                        x=0.01, y=0.99),
            uirevision="scenari",
        )

        # --- Riepilogo -------------------------------------------------
        stile_val = {"color": "#1f2937", "fontSize": "20px", "fontWeight": "700"}
        stile_lab = {"color": "#6b7280", "fontSize": "11px"}
        riepilogo = [
            html.P(f"Scenario w = {w_sel:g}", style=STILE_TITOLO_CARD_LOCAL),
            html.Div([
                html.Div(f"{punto['pct_rischio_coperto']:.1f}%", style=stile_val),
                html.Div("rischio (excess EPDO) coperto", style=stile_lab),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Div(f"{punto['pct_vulnerabilita_coperta']:.1f}%", style=stile_val),
                html.Div("vulnerabilita' sociale coperta", style=stile_lab),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Div(f"{int(punto['pop_coperta']):,}".replace(",", "."),
                         style=stile_val),
                html.Div("residenti entro il raggio", style=stile_lab),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Div(f"{int(punto['n_scelti'])} / budget {indici.get('budget')}",
                         style=stile_val),
                html.Div(f"interventi (raggio {indici.get('raggio_copertura_m'):g} m, "
                         f"metodo {punto['metodo']})", style=stile_lab),
            ]),
        ]

        # --- Frontiera di Pareto ---------------------------------------
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(
            x=frontiera["pct_rischio_coperto"],
            y=frontiera["pct_vulnerabilita_coperta"],
            mode="lines+markers",
            line=dict(color="#8c1c2c"),
            marker=dict(size=7, color="#8c1c2c"),
            customdata=frontiera["peso_equita"],
            hovertemplate=("w=%{customdata}<br>rischio %{x:.1f}%<br>"
                           "vulnerabilita' %{y:.1f}%<extra></extra>"),
        ))
        fig_p.add_trace(go.Scatter(
            x=[punto["pct_rischio_coperto"]],
            y=[punto["pct_vulnerabilita_coperta"]],
            mode="markers",
            marker=dict(size=14, color="#8c1c2c",
                        line=dict(width=2, color="#1f2937")),
            hoverinfo="skip",
        ))
        fig_p.update_layout(
            paper_bgcolor=_SFONDO, plot_bgcolor=_SFONDO,
            font=dict(color=_TESTO, size=11),
            margin=dict(l=45, r=10, t=10, b=35),
            showlegend=False,
            xaxis=dict(title="% rischio coperto", gridcolor=_GRIGLIA),
            yaxis=dict(title="% vulnerabilita' coperta", gridcolor=_GRIGLIA),
        )

        # --- Tabella siti ----------------------------------------------
        dd = sel[["ordine", "tipo_sito", "toponimo", "excess_EPDO_i"]].copy()
        dd.columns = ["#", "Tipo", "Sito", "Ecc. EPDO"]
        dd["Ecc. EPDO"] = dd["Ecc. EPDO"].round(1)
        tabella = dash_table.DataTable(
            data=dd.to_dict("records"),
            columns=[{"name": c, "id": c} for c in dd.columns],
            page_size=10,
            style_header={"backgroundColor": "#e5e7eb", "color": _TESTO,
                          "fontWeight": "600", "fontSize": "11px",
                          "border": "none"},
            style_cell={"backgroundColor": _SFONDO, "color": _TESTO,
                        "fontSize": "11px", "border": f"1px solid {_GRIGLIA}",
                        "padding": "4px 8px", "maxWidth": "180px",
                        "overflow": "hidden", "textOverflow": "ellipsis"},
        )
        return fig, riepilogo, fig_p, tabella


STILE_TITOLO_CARD_LOCAL = {
    "color": "#1f2937", "fontSize": "13px", "fontWeight": "600",
    "textTransform": "uppercase", "letterSpacing": "0.05em",
    "marginBottom": "10px",
}


# =====================================================================
# Tab Valutazione before-after (Modulo D del PSS)
# =====================================================================

_COLORI_STATO_VAL = {
    "riduzione": "#2e7d32",       # theta < 1: l'intervento funziona
    "aumento": "#8c1c2c",         # theta >= 1
    "in_attesa": "#b7791f",       # non valutabile: dati/date insufficienti
    "nessun_sito": "#9ca3af",     # fuori rete analizzata
}


def _registra_callbacks_valutazione(app: Any, val: pd.DataFrame) -> None:
    """Callback della tab Valutazione. Tutto pre-calcolato da s10:
    qui solo filtri e rendering. Con le date segnaposto gli interventi
    sono 'in attesa'; si accendono da soli con le date reali."""
    from dash import html

    val = val.copy()

    def _stato(r) -> str:
        if r["valutabile"]:
            return "riduzione" if r["theta"] < 1.0 else "aumento"
        if r["motivo"] == "nessun_sito_trattato":
            return "nessun_sito"
        return "in_attesa"

    val["stato"] = val.apply(_stato, axis=1)
    tipi = sorted(val["tipo"].unique())

    @app.callback(
        Output("valutazione-tipo", "options"),
        Input("tabs-principale", "value"),
    )
    def popola_tipi_val(tab):
        return ([{"label": "Tutti i tipi", "value": "tutti"}]
                + [{"label": t.replace("_", " ").capitalize(), "value": t}
                   for t in tipi])

    @app.callback(
        Output("valutazione-mappa", "figure"),
        Output("valutazione-riepilogo", "children"),
        Output("valutazione-forest", "figure"),
        Output("valutazione-tabella", "children"),
        Input("valutazione-tipo", "value"),
    )
    def aggiorna_valutazione(tipo):
        d = val if (not tipo or tipo == "tutti") else val[val["tipo"] == tipo]
        d = d.dropna(subset=["lon", "lat"])

        # --- Mappa ------------------------------------------------------
        etichette = {
            "riduzione": "riduzione (theta<1)",
            "aumento": "aumento (theta>=1)",
            "in_attesa": "in attesa di dati/date",
            "nessun_sito": "fuori rete analizzata",
        }
        fig = go.Figure()
        for stato in ("nessun_sito", "in_attesa", "aumento", "riduzione"):
            s = d[d["stato"] == stato]
            if s.empty:
                continue
            theta_txt = s["theta"].map(
                lambda t: f"{t:.2f}" if pd.notna(t) else "-")
            fig.add_trace(_ScatterMap(
                lat=s["lat"], lon=s["lon"],
                mode="markers",
                marker=dict(size=9 if stato in ("riduzione", "aumento") else 6,
                            color=_COLORI_STATO_VAL[stato]),
                name=etichette[stato],
                customdata=np.stack(
                    [s["nome"].fillna(s["id_intervento"]), s["tipo"],
                     theta_txt, s["motivo"].fillna("valutato")], axis=-1),
                hovertemplate=("<b>%{customdata[0]}</b><br>"
                               "%{customdata[1]}<br>"
                               "theta: %{customdata[2]}<br>"
                               "stato: %{customdata[3]}<extra></extra>"),
            ))
        fig.update_layout(
            **{_MAP_KEY: dict(style="carto-positron",
                              center=dict(lat=41.9, lon=12.5), zoom=9.7)},
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#f3f4f6",
            legend=dict(font=dict(color=_TESTO), bgcolor="#ffffff",
                        x=0.01, y=0.99),
            uirevision="valutazione",
        )

        # --- Riepilogo ----------------------------------------------------
        stile_val = {"color": "#1f2937", "fontSize": "20px", "fontWeight": "700"}
        stile_lab = {"color": "#6b7280", "fontSize": "11px"}
        n_val = int(d["valutabile"].sum())
        n_attesa = int((d["stato"] == "in_attesa").sum())
        riepilogo = [
            html.P("Stato valutazioni", style=STILE_TITOLO_CARD_LOCAL),
            html.Div([
                html.Div(str(n_val), style={**stile_val, "color": "#2e7d32"}),
                html.Div("interventi valutati", style=stile_lab),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Div(str(n_attesa), style={**stile_val, "color": "#b7791f"}),
                html.Div("in attesa di dati/date reali", style=stile_lab),
            ], style={"marginBottom": "8px"}),
        ]
        if n_val:
            theta_med = float(d.loc[d["valutabile"], "theta"].median())
            riepilogo.append(html.Div([
                html.Div(f"{theta_med:.2f}", style=stile_val),
                html.Div("theta mediano (1 = nessun effetto)", style=stile_lab),
            ]))

        # --- Forest plot ---------------------------------------------------
        v = d[d["valutabile"]].sort_values("theta").head(30)
        if v.empty:
            fig_f = _figura_vuota(
                "Nessun intervento ancora valutabile:\nservono le date reali "
                "di attivazione e almeno 12 mesi di dati nel 'dopo'."
            )
        else:
            nomi = v["nome"].fillna(v["id_intervento"]).str.slice(0, 28)
            fig_f = go.Figure()
            fig_f.add_vline(x=1.0, line=dict(color="#6b7280", dash="dash"))
            fig_f.add_trace(go.Scatter(
                x=v["theta"], y=nomi,
                error_x=dict(
                    type="data", symmetric=False,
                    array=(v["ic_high"] - v["theta"]),
                    arrayminus=(v["theta"] - v["ic_low"]),
                    color="#6b7280",
                ),
                mode="markers",
                marker=dict(size=8, color=np.where(v["theta"] < 1,
                                                   "#2e7d32", "#8c1c2c")),
                hovertemplate=("theta=%{x:.2f}<extra></extra>"),
            ))
            fig_f.update_layout(
                paper_bgcolor=_SFONDO, plot_bgcolor=_SFONDO,
                font=dict(color=_TESTO, size=10),
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis=dict(title="theta (CMF)", gridcolor=_GRIGLIA),
                yaxis=dict(gridcolor=_GRIGLIA, automargin=True),
                showlegend=False,
            )

        # --- Tabella --------------------------------------------------------
        cols_show = ["id_intervento", "tipo", "fase", "stato", "n_siti",
                     "O_pre", "O_post", "theta"]
        dd = d[cols_show].copy()
        dd["theta"] = dd["theta"].round(2)
        # Prima i valutati (theta presente), poi gli altri.
        dd = dd.sort_values("theta", na_position="last")
        tabella = dash_table.DataTable(
            data=dd.head(200).to_dict("records"),
            columns=[{"name": c, "id": c} for c in cols_show],
            page_size=12,
            sort_action="native",
            style_header={"backgroundColor": "#e5e7eb", "color": _TESTO,
                          "fontWeight": "600", "fontSize": "11px",
                          "border": "none"},
            style_cell={"backgroundColor": _SFONDO, "color": _TESTO,
                        "fontSize": "11px", "border": f"1px solid {_GRIGLIA}",
                        "padding": "4px 8px", "maxWidth": "160px",
                        "overflow": "hidden", "textOverflow": "ellipsis"},
        )
        return fig, riepilogo, fig_f, tabella


# ---------------------------------------------------------------------------
# Tab Classifiche: liste top X dei black spot
# ---------------------------------------------------------------------------

# classifica -> (colonna del rango, metrica principale, etichetta metrica)
_CLASSIFICHE = {
    "eccesso_EPDO": ("rango_eccesso_EPDO", "excess_EPDO_i", "Eccesso EPDO"),
    "incidenti": ("rango_incidenti", "n_incidenti", "Incidenti"),
    "pedoni_EPDO": ("rango_pedoni_EPDO", "EPDO_pedoni", "EPDO pedoni"),
    "eccesso_EPDO_vulnerabile": ("rango_eccesso_EPDO_vulnerabile", "excess_EPDO_vulnerabile",
                                 "Eccesso EPDO vulnerabile"),
}
_CAT_NOMI = {"semaforizzata": "Semaforizzato", "non_sem_principale": "Non sem., principale",
             "non_sem_locale": "Non sem., locale"}


def _lista_classifica(cls: pd.DataFrame, classifica: str, top: int, categorie: list) -> pd.DataFrame:
    col_rango = _CLASSIFICHE.get(classifica, _CLASSIFICHE["eccesso_EPDO"])[0]
    d = cls[cls[col_rango].le(int(top or 100))].sort_values(col_rango)
    if categorie is not None:
        d = d[d["spf_categoria"].isin(categorie)]
    return d


def _registra_callbacks_classifiche(app: Any, tutte: dict[str, pd.DataFrame]) -> None:
    segmenti = tutte.pop("__segmenti__", {}) or {}
    combinate = tutte.pop("__combinate__", {}) or {}

    def _comb(periodo):
        if not combinate:
            return None
        return combinate.get(periodo) if periodo in combinate else next(iter(combinate.values()))

    def _cls(periodo):
        return tutte.get(periodo) if periodo in tutte else next(iter(tutte.values()))

    def _seg(periodo):
        if not segmenti:
            return None
        return segmenti.get(periodo) if periodo in segmenti else next(iter(segmenti.values()))

    from dashboard.layouts import CLASSIFICHE_COMB_DASH, CLASSIFICHE_DASH, CLASSIFICHE_SEG_DASH

    @app.callback(
        Output("cls-classifica", "options"),
        Output("cls-classifica", "value"),
        Output("cls-categoria", "style"),
        Input("cls-tipo", "value"),
    )
    def opzioni_classifica(tipo):
        if tipo == "segmenti":
            return CLASSIFICHE_SEG_DASH, "eccesso_EPDO", {"display": "none"}
        if tipo == "combinate":
            return CLASSIFICHE_COMB_DASH, "eccesso_vulnerabile", {"display": "none"}
        return CLASSIFICHE_DASH, "eccesso_EPDO", {}

    @app.callback(
        Output("cls-mappa", "figure"),
        Output("cls-tabella", "children"),
        Output("cls-riepilogo", "children"),
        Input("cls-classifica", "value"),
        Input("cls-top", "value"),
        Input("cls-categoria", "value"),
        Input("cls-periodo", "value"),
        Input("cls-tipo", "value"),
    )
    def aggiorna_classifica(classifica, top, categorie, periodo, tipo):
        try:
            if tipo == "segmenti":
                return _vista_segmenti(_seg(periodo), classifica, top)
            if tipo == "combinate":
                return _vista_combinata(_comb(periodo), classifica, top)
            cls = _cls(periodo)
            col_rango, metrica, etichetta = _CLASSIFICHE.get(classifica, _CLASSIFICHE["eccesso_EPDO"])
            d = _lista_classifica(cls, classifica, top, categorie)
            if d.empty:
                return _figura_vuota("Nessun sito"), _msg_placeholder("Nessun sito."), ""
            v = d[metrica].astype(float)
            dimensione = 6 + 22 * np.sqrt(d["n_incidenti"].clip(lower=0) / max(cls["n_incidenti"].max(), 1))
            hover = [
                f"<b>{int(r[col_rango])}. {r['toponimo']}</b><br>{_CAT_NOMI.get(r['spf_categoria'], r['spf_categoria'])}"
                f"<br>Incidenti {int(r['n_incidenti'])} (pedoni {int(r['n_pedoni'])})"
                f"<br>EPDO {r['EPDO_i']:.0f} | EPDO pedoni {r['EPDO_pedoni']:.0f}"
                f"<br>Ecc. EPDO {r['excess_EPDO_i']:.1f} | Ecc. vulnerabile {r['excess_EPDO_vulnerabile']:.1f}"
                + (f"<br><span style='color:#8c1c2c'>Da controllare</span>" if r.get("verifica") == "da controllare" else "")
                for _, r in d.iterrows()]
            fig = go.Figure(_ScatterMap(
                lat=d["lat"], lon=d["lon"], mode="markers",
                marker=dict(size=dimensione, color=v, colorscale="YlOrRd", cmin=float(min(v.min(), 0)),
                            cmax=float(v.max()), opacity=0.9,
                            colorbar=dict(title=dict(text=etichetta, font=dict(color=_TESTO)),
                                          tickfont=dict(color=_TESTO))),
                text=hover, hoverinfo="text", customdata=d["id_int"]))
            fig.update_layout(**{**_LAYOUT_BASE, "margin": dict(l=0, r=0, t=0, b=0)},
                              **{_MAP_KEY: dict(style="carto-positron",
                                                center=dict(lat=float(d["lat"].mean()), lon=float(d["lon"].mean())),
                                                zoom=10)})
            tab = d.assign(categoria=d["spf_categoria"].map(_CAT_NOMI))
            colonne = [(col_rango, "Pos."), ("toponimo", "Sito"), ("categoria", "Categoria"),
                       ("n_incidenti", "Inc."), ("n_pedoni", "Pedoni"), ("EPDO_i", "EPDO"),
                       ("EPDO_pedoni", "EPDO ped."), ("excess_EPDO_i", "Ecc. EPDO"),
                       ("excess_EPDO_vulnerabile", "Ecc. vuln."), ("andamento", "Andamento dal 2023"),
                       ("verifica", "Verifica"), ("intervento", "Intervento")]
            colonne = [(c, n) for c, n in colonne if c in tab.columns]
            tab = tab[[c for c, _ in colonne]].round(1)
            tabella = dash_table.DataTable(
                data=tab.to_dict("records"),
                columns=[{"name": n, "id": c} for c, n in colonne],
                page_size=25, sort_action="native", filter_action="native",
                style_header={"backgroundColor": "#e5e7eb", "color": _TESTO, "fontWeight": "600",
                              "fontSize": "11px", "border": "none", "whiteSpace": "normal"},
                style_cell={"backgroundColor": _SFONDO, "color": _TESTO, "fontSize": "11px",
                            "border": f"1px solid {_GRIGLIA}", "padding": "4px 6px",
                            "whiteSpace": "normal", "height": "auto", "maxWidth": "260px"},
                style_cell_conditional=[
                    {"if": {"column_id": c}, "textAlign": "left"}
                    for c in ["toponimo", "categoria", "andamento", "verifica", "intervento"]
                ] + [{"if": {"column_id": "toponimo"}, "minWidth": "220px", "fontFamily": "Inter, sans-serif",
                      "fontSize": "12px"}],
                style_data_conditional=[{"if": {"filter_query": '{verifica} = "da controllare"',
                                                "column_id": "verifica"}, "color": "#8c1c2c"}],
            )
            n = len(d)
            riep = [
                html.Div(f"Periodo: {d['periodo'].iloc[0] if 'periodo' in d else ''}"),
                html.Div(f"{n} siti: {int(d['n_incidenti'].sum()):,} incidenti, "
                         f"{int(d['n_pedoni'].sum())} con pedoni".replace(",", ".")),
                html.Div(f"Categorie: " + ", ".join(f"{_CAT_NOMI.get(k, k)} {v}"
                                                   for k, v in d["spf_categoria"].value_counts().items())),
                html.Div(f"Da controllare: {int((d['verifica'] == 'da controllare').sum())}"
                         f" | con intervento: {int((d['intervento'].fillna('') != '').sum())}"),
            ]
            return fig, tabella, riep
        except Exception:
            log.error("Errore classifiche:\n%s", traceback.format_exc())
            return _figura_vuota("Errore"), _msg_placeholder("Errore nel calcolo."), ""

    @app.callback(
        Output("cls-download", "data"),
        Input("cls-scarica", "n_clicks"),
        State("cls-classifica", "value"),
        State("cls-top", "value"),
        State("cls-categoria", "value"),
        State("cls-periodo", "value"),
        State("cls-tipo", "value"),
        prevent_initial_call=True,
    )
    def scarica_classifica(_, classifica, top, categorie, periodo, tipo):
        if tipo == "combinate":
            c = _comb(periodo)
            col = f"rango_{classifica}"
            d = c[c[col].le(int(top or 100))].sort_values(col)
            d = d[[col] + [x for x in d.columns if not x.startswith("rango_") and x != "coords"]]
            return dict(content=d.to_csv(index=False, sep=";", decimal=","),
                        filename=f"top{int(top or 100)}_combinata_{classifica}_{str(periodo).split(' ')[0]}.csv")
        if tipo == "segmenti":
            d = _lista_segmenti(_seg(periodo), classifica, top)
            col = f"rango_{classifica}"
            d = d[[col] + [c for c in d.columns if c != col and not c.startswith("rango_") and c != "coords"]]
            return dict(content=d.to_csv(index=False, sep=";", decimal=","),
                        filename=f"top{int(top or 100)}_tratti_{classifica}_{str(periodo).split(' ')[0]}.csv")
        d = _lista_classifica(_cls(periodo), classifica, top, categorie)
        col_rango = _CLASSIFICHE.get(classifica, _CLASSIFICHE["eccesso_EPDO"])[0]
        d = d[[col_rango] + [c for c in d.columns if c != col_rango and not c.startswith("rango_")]]
        return dict(content=d.to_csv(index=False, sep=";", decimal=","),
                    filename=f"top{int(top or 100)}_{classifica}_{str(periodo).split(' ')[0]}.csv")


_SEG_METRICA = {"eccesso_EPDO": ("excess_EPDO_i", "Eccesso EPDO"),
                "eccesso_vulnerabile": ("excess_EPDO_vulnerabile", "Eccesso EPDO vulnerabile"),
                "incidenti": ("n_incidenti", "Incidenti"), "EPDO": ("EPDO", "EPDO"),
                "vulnerabile": ("EPDO_vulnerabile", "EPDO vulnerabile"),
                "pedoni_EPDO": ("EPDO_pedoni", "EPDO pedoni"), "densita": ("incidenti_per_100m", "Incidenti / 100 m")}


def _lista_segmenti(seg: pd.DataFrame | None, classifica: str, top: int) -> pd.DataFrame:
    if seg is None:
        return pd.DataFrame()
    col = f"rango_{classifica}" if f"rango_{classifica}" in seg else "rango_incidenti"
    return seg[seg[col].le(int(top or 100))].sort_values(col)


def _vista_segmenti(seg: pd.DataFrame | None, classifica: str, top: int):
    """Mappa, tabella e riepilogo degli ambiti lungo le strade (t01)."""
    if seg is None:
        return (_figura_vuota("Ambiti stradali non trovati: eseguire t00 e t01"),
                _msg_placeholder("Ambiti stradali non trovati: eseguire t00_incidenti_segmenti e "
                                 "t01_cluster_segmenti."), "")
    classifica = classifica if classifica in _SEG_METRICA else "incidenti"
    d = _lista_segmenti(seg, classifica, top)
    if d.empty:
        return _figura_vuota("Nessun ambito"), _msg_placeholder("Nessun ambito."), ""
    metrica, etichetta = _SEG_METRICA[classifica]
    col = f"rango_{classifica}"
    v = d[metrica].astype(float)
    vmin, vmax = float(v.min()), float(v.max()) or 1.0
    scala = ["#fde0c5", "#f6a67a", "#e0603f", "#b72a2a", "#8c1c2c"]
    fig = go.Figure()
    for _, r in d.iloc[::-1].iterrows():
        t = (float(r[metrica]) - vmin) / ((vmax - vmin) or 1)
        colore = scala[min(int(t * len(scala)), len(scala) - 1)]
        xy = np.asarray(r["coords"].tolist() if hasattr(r["coords"], "tolist") else r["coords"], dtype=object)
        lon = [float(c[0]) for c in xy]
        lat = [float(c[1]) for c in xy]
        testo = (f"<b>{int(r[col])}. {r['via']}</b> (civici {r['civici']})<br>{r['lunghezza_m']:.0f} m, "
                 f"{int(r['n_incidenti'])} incidenti ({int(r['n_pedoni'])} con pedoni)<br>EPDO {int(r['EPDO'])}"
                 f" | EPDO pedoni {int(r['EPDO_pedoni'])}")
        fig.add_trace(_ScatterMap(lat=lat, lon=lon, mode="lines", line=dict(width=6, color=colore),
                                  text=[testo] * len(lat), hoverinfo="text", showlegend=False))
    fig.add_trace(_ScatterMap(lat=d["lat"], lon=d["lon"], mode="markers",
                              marker=dict(size=6, color=v, colorscale=[[i / 4, c] for i, c in enumerate(scala)],
                                          cmin=vmin, cmax=vmax,
                                          colorbar=dict(title=dict(text=etichetta, font=dict(color=_TESTO)),
                                                        tickfont=dict(color=_TESTO))),
                              hoverinfo="skip", showlegend=False))
    fig.update_layout(**{**_LAYOUT_BASE, "margin": dict(l=0, r=0, t=0, b=0)},
                      **{_MAP_KEY: dict(style="carto-positron",
                                        center=dict(lat=float(d["lat"].mean()), lon=float(d["lon"].mean())),
                                        zoom=10)})
    colonne = [(col, "Pos."), ("via", "Via"), ("civici", "Civici"), ("lunghezza_m", "Lungh. m"),
               ("n_incidenti", "Inc."), ("n_pedoni", "Pedoni"), ("n_mortali", "Mortali"), ("EPDO", "EPDO"),
               ("EPDO_pedoni", "EPDO ped."), ("EPDO_vulnerabile", "EPDO vuln."), ("E_i", "Attesi"),
               ("excess_EPDO_i", "Ecc. EPDO"), ("excess_EPDO_vulnerabile", "Ecc. vuln."),
               ("incidenti_per_100m", "Inc./100 m"), ("verifica", "Verifica")]
    colonne = [(c, n) for c, n in colonne if c in d.columns]
    tab = d[[c for c, _ in colonne]].round(1)
    tabella = dash_table.DataTable(
        data=tab.to_dict("records"), columns=[{"name": n, "id": c} for c, n in colonne],
        page_size=25, sort_action="native", filter_action="native",
        style_header={"backgroundColor": "#e5e7eb", "color": _TESTO, "fontWeight": "600",
                      "fontSize": "11px", "border": "none", "whiteSpace": "normal"},
        style_cell={"backgroundColor": _SFONDO, "color": _TESTO, "fontSize": "11px",
                    "border": f"1px solid {_GRIGLIA}", "padding": "4px 6px", "whiteSpace": "normal",
                    "height": "auto"},
        style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ["via", "civici"]],
        style_data_conditional=[{"if": {"filter_query": '{verifica} = "da controllare"', "column_id": "verifica"},
                                 "color": "#8c1c2c"}],
    )
    riep = [
        html.Div(f"Periodo: {d['periodo'].iloc[0] if 'periodo' in d else ''}"),
        html.Div(f"{len(d)} tratti di strada: {int(d['n_incidenti'].sum()):,} incidenti, "
                 f"{int(d['n_pedoni'].sum())} con pedoni, {d['lunghezza_m'].sum() / 1000:.1f} km".replace(",", ".")),
        html.Div("Solo incidenti con civico geocodificato sugli indirizzi OSM; palo, chilometrica, "
                 "descrizioni e civici non trovati sono trattati a parte (reports/"
                 "segmenti_qualita_localizzazione.xlsx)."),
    ]
    return fig, tabella, riep


_COMB_METRICA = {"eccesso_vulnerabile": ("eccesso_EPDO_vulnerabile", "Eccesso EPDO vulnerabile"),
                 "eccesso_EPDO": ("eccesso_EPDO", "Eccesso EPDO"),
                 "vulnerabile": ("EPDO_vulnerabile", "EPDO vulnerabile (pedoni x5)"),
                 "pedoni_EPDO": ("EPDO_pedoni", "EPDO pedoni"), "EPDO": ("EPDO", "EPDO")}


def _vista_combinata(c: pd.DataFrame | None, classifica: str, top: int):
    """Intersezioni (punti) e tratti di strada (linee) in un'unica classifica
    su grandezze osservate (c01)."""
    if c is None:
        return (_figura_vuota("Classifiche combinate non trovate"),
                _msg_placeholder("Eseguire c01_classifiche_combinate."), "")
    classifica = classifica if classifica in _COMB_METRICA else "eccesso_vulnerabile"
    metrica, etichetta = _COMB_METRICA[classifica]
    col = f"rango_{classifica}"
    d = c[c[col].le(int(top or 100))].sort_values(col)
    if d.empty:
        return _figura_vuota("Nessun sito"), _msg_placeholder("Nessun sito."), ""
    v = d[metrica].astype(float)
    vmin, vmax = float(v.min()), float(v.max()) or 1.0
    scala = ["#fde0c5", "#f6a67a", "#e0603f", "#b72a2a", "#8c1c2c"]

    def colore(x):
        t = (float(x) - vmin) / ((vmax - vmin) or 1)
        return scala[min(int(t * len(scala)), len(scala) - 1)]

    fig = go.Figure()
    for _, r in d[d["tipo"] == "tratto di strada"].iloc[::-1].iterrows():
        xy = r["coords"].tolist() if hasattr(r["coords"], "tolist") else r["coords"]
        testo = (f"<b>{int(r[col])}. {r['sito']}</b><br>Tratto di strada, {r['lunghezza_m']:.0f} m<br>"
                 f"{int(r['n_incidenti'])} incidenti ({int(r['n_pedoni'])} con pedoni)<br>{etichetta}: {r[metrica]:.0f}")
        fig.add_trace(_ScatterMap(lat=[float(p[1]) for p in xy], lon=[float(p[0]) for p in xy], mode="lines",
                                  line=dict(width=6, color=colore(r[metrica])), text=[testo] * len(xy),
                                  hoverinfo="text", showlegend=False))
    i = d[d["tipo"] == "intersezione"]
    if len(i):
        fig.add_trace(_ScatterMap(
            lat=i["lat"], lon=i["lon"], mode="markers",
            marker=dict(size=13, color=[colore(x) for x in i[metrica]]),
            text=[f"<b>{int(r[col])}. {r['sito']}</b><br>{r['categoria']}<br>{int(r['n_incidenti'])} incidenti "
                  f"({int(r['n_pedoni'])} con pedoni)<br>{etichetta}: {r[metrica]:.0f}"
                  + (f"<br>Eccesso EPDO vulnerabile: {r['eccesso_EPDO_vulnerabile']:.0f}"
                     if pd.notna(r['eccesso_EPDO_vulnerabile']) else "") for _, r in i.iterrows()],
            hoverinfo="text", showlegend=False))
    fig.add_trace(_ScatterMap(lat=d["lat"], lon=d["lon"], mode="markers",
                              marker=dict(size=1, color=v, colorscale=[[k / 4, x] for k, x in enumerate(scala)],
                                          cmin=vmin, cmax=vmax,
                                          colorbar=dict(title=dict(text=etichetta, font=dict(color=_TESTO)),
                                                        tickfont=dict(color=_TESTO))),
                              hoverinfo="skip", showlegend=False))
    fig.update_layout(**{**_LAYOUT_BASE, "margin": dict(l=0, r=0, t=0, b=0)},
                      **{_MAP_KEY: dict(style="carto-positron",
                                        center=dict(lat=float(d["lat"].mean()), lon=float(d["lon"].mean())),
                                        zoom=10)})
    colonne = [(col, "Pos."), ("sito", "Sito"), ("categoria", "Tipo"), ("n_incidenti", "Inc."),
               ("n_pedoni", "Pedoni"), ("n_mortali", "Mortali"), ("EPDO", "EPDO"), ("EPDO_pedoni", "EPDO ped."),
               ("EPDO_vulnerabile", "EPDO vuln."), ("atteso", "Attesi"), ("eccesso_EPDO", "Ecc. EPDO"),
               ("eccesso_EPDO_vulnerabile", "Ecc. vuln."),
               ("lunghezza_m", "Lungh. m"), ("verifica", "Verifica")]
    tab = d[[x for x, _ in colonne]].round(1)
    tabella = dash_table.DataTable(
        data=tab.to_dict("records"), columns=[{"name": n, "id": x} for x, n in colonne],
        page_size=25, sort_action="native", filter_action="native",
        style_header={"backgroundColor": "#e5e7eb", "color": _TESTO, "fontWeight": "600",
                      "fontSize": "11px", "border": "none", "whiteSpace": "normal"},
        style_cell={"backgroundColor": _SFONDO, "color": _TESTO, "fontSize": "11px",
                    "border": f"1px solid {_GRIGLIA}", "padding": "4px 6px", "whiteSpace": "normal",
                    "height": "auto"},
        style_cell_conditional=[{"if": {"column_id": x}, "textAlign": "left"} for x in ["sito", "categoria"]]
        + [{"if": {"column_id": "sito"}, "minWidth": "220px"}],
        style_data_conditional=[{"if": {"filter_query": '{verifica} = "da controllare"', "column_id": "verifica"},
                                 "color": "#8c1c2c"}],
    )
    riep = [
        html.Div(f"Periodo: {d['periodo'].dropna().iloc[0] if d['periodo'].notna().any() else ''}"),
        html.Div(f"{len(d)} siti: " + ", ".join(f"{k} {v}" for k, v in d["tipo"].value_counts().items())),
        html.Div("Atteso: SPF delle intersezioni e SPF dei segmenti stradali (rete TomTom). Un tratto puo' "
                 "essere lungo fino a 300 m, un incrocio e' un punto: nelle classifiche su valori osservati i "
                 "tratti raccolgono piu' incidenti per costruzione; l'eccesso tiene conto della lunghezza."),
    ]
    return fig, tabella, riep
