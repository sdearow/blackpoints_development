"""Layout Dash della dashboard Black Point Roma.

Cinque tab principali:
1. Mappa: segmenti e intersezioni colorati per fascia di priorita'
2. Analisi SPF: scatter O vs E, diagnostica modelli
3. Analisi EB: distribuzioni eccesso, top siti
4. Sensitivita' pesi: slider pesi ICP, confronto ranking
5. Vista decisionale: matrice di rischio, classifica top-N
"""

from __future__ import annotations

from dash import dash_table, dcc, html

COLORI_FASCE = {
    "monitoraggio": "#2ecc71",
    "bassa": "#f1c40f",
    "media": "#e67e22",
    "alta": "#e74c3c",
    "altissima": "#8b0000",
}

ORDINE_FASCE = ["monitoraggio", "bassa", "media", "alta", "altissima"]

# Impostato da app.crea_app in base a config dashboard.modalita: con True i
# controlli relativi ai segmenti restano nel layout (i callback li usano)
# ma nascosti, e i selettori di tipo sito sono fissati su "intersezione".
SOLO_INTERSEZIONI = False
# Periodi di analisi con classifiche disponibili (impostato da app.crea_app).
PERIODI: list[str] = []


def _se_segmenti(stile: dict) -> dict:
    """Stile di un elemento che ha senso solo se ci sono i segmenti."""
    return {**stile, "display": "none"} if SOLO_INTERSEZIONI else stile


def _tipo_default() -> str:
    return "intersezione" if SOLO_INTERSEZIONI else "segmento"

# Tema chiaro: bianco e grigio con dettagli rosso scuro (Roma Servizi per la
# Mobilita').
ROSSO_RSM = "#8c1c2c"

STILE_CARD = {
    "backgroundColor": "#ffffff",
    "border": "1px solid #e5e7eb",
    "borderRadius": "8px",
    "padding": "16px",
    "marginBottom": "12px",
}

STILE_TITOLO_CARD = {
    "color": ROSSO_RSM,
    "fontSize": "13px",
    "fontWeight": "600",
    "textTransform": "uppercase",
    "letterSpacing": "0.05em",
    "marginBottom": "10px",
}


def _legenda_fasce() -> html.Div:
    items = []
    for fascia in ORDINE_FASCE:
        items.append(
            html.Div(
                [
                    html.Span(
                        style={
                            "display": "inline-block",
                            "width": "12px",
                            "height": "12px",
                            "borderRadius": "50%",
                            "backgroundColor": COLORI_FASCE[fascia],
                            "marginRight": "6px",
                        }
                    ),
                    html.Span(fascia.capitalize(), style={"color": "#1f2937", "fontSize": "12px"}),
                ],
                style={"display": "flex", "alignItems": "center", "marginBottom": "4px"},
            )
        )
    return html.Div(items)


def _pannello_filtri() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.P("Tipo sito", style=STILE_TITOLO_CARD),
                    dcc.Checklist(
                        id="filtro-tipo",
                        options=[
                            {"label": " Segmenti", "value": "segmento"},
                            {"label": " Intersezioni", "value": "intersezione"},
                        ],
                        value=(["intersezione"] if SOLO_INTERSEZIONI
                               else ["segmento", "intersezione"]),
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=_se_segmenti(STILE_CARD),
            ),
            html.Div(
                [
                    html.P("Intersezioni", style=STILE_TITOLO_CARD),
                    dcc.RadioItems(
                        id="filtro-intersezioni",
                        options=[
                            {"label": " Tutte", "value": "tutte"},
                            {"label": " Semaforizzate", "value": "semaforizzata"},
                            {"label": " Non semaforizzate", "value": "non_semaforizzata"},
                        ],
                        value="tutte",
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Rete", style=STILE_TITOLO_CARD),
                    dcc.RadioItems(
                        id="filtro-hin",
                        options=[
                            {"label": " Tutta la rete", "value": "tutta"},
                            {"label": " Solo HIN", "value": "hin"},
                        ],
                        value="tutta",
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=_se_segmenti(STILE_CARD),
            ),
            html.Div(
                [
                    html.P("Fascia priorita'", style=STILE_TITOLO_CARD),
                    dcc.Checklist(
                        id="filtro-fascia",
                        options=[{"label": f" {f.capitalize()}", "value": f} for f in ORDINE_FASCE],
                        value=ORDINE_FASCE,
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Ordina per", style=STILE_TITOLO_CARD),
                    dcc.RadioItems(
                        id="filtro-metrica",
                        options=[
                            {"label": " ICP", "value": "ICP"},
                            {"label": " N. incidenti", "value": "n_incidenti"},
                            {"label": " Eccesso EPDO", "value": "excess_EPDO_i"},
                        ] + ([] if SOLO_INTERSEZIONI else [
                            {"label": " KSI/km", "value": "ksi_km"},
                            {"label": " Hotspot NKDE", "value": "nkde_max"},
                        ]),
                        value="ICP",
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Mostra top N", style=STILE_TITOLO_CARD),
                    dcc.Slider(
                        id="slider-top-n",
                        min=50,
                        max=5000,
                        step=50,
                        value=500,
                        marks={50: "50", 250: "250", 500: "500", 1000: "1k", 2500: "2.5k", 5000: "5k"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Legenda", style=STILE_TITOLO_CARD),
                    _legenda_fasce(),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "220px", "flexShrink": "0"},
    )


def _pannello_mappa() -> html.Div:
    return html.Div(
        [
            dcc.Graph(
                id="mappa-principale",
                style={"height": "calc(100vh - 100px)"},
                config={"scrollZoom": True, "displayModeBar": True},
            ),
        ],
        style={"flex": "1", "minWidth": "0"},
    )


def _pannello_dettaglio() -> html.Div:
    return html.Div(
        [
            html.Div(
                id="dettaglio-header",
                children=[
                    html.P(
                        "Seleziona un sito sulla mappa per vedere il dettaglio.",
                        style={"color": "#6b7280", "fontStyle": "italic", "fontSize": "14px"},
                    )
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Componenti ICP (normalizzate 0-100)", style=STILE_TITOLO_CARD),
                    dcc.Graph(id="radar-componenti", style={"height": "260px"},
                              config={"displayModeBar": False}),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Incidenti per gravita'", style=STILE_TITOLO_CARD),
                    dcc.Graph(id="bar-gravita", style={"height": "180px"},
                              config={"displayModeBar": False}),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "340px", "flexShrink": "0", "overflowY": "auto",
               "maxHeight": "calc(100vh - 100px)"},
    )


def tab_mappa() -> html.Div:
    return html.Div(
        [
            _pannello_filtri(),
            _pannello_mappa(),
            _pannello_dettaglio(),
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px",
               "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Tab 2 — Analisi SPF
# =====================================================================

def tab_spf() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Filtro tipo sito", style=STILE_TITOLO_CARD),
                            dcc.RadioItems(
                                id="spf-tipo-sito",
                                options=[
                                    {"label": " Segmenti", "value": "segmento"},
                                    {"label": " Intersezioni", "value": "intersezione"},
                                ],
                                value=_tipo_default(),
                                labelStyle={"display": "inline-block", "color": "#1f2937",
                                            "fontSize": "13px", "marginRight": "16px"},
                                inputStyle={"marginRight": "6px"},
                            ),
                        ],
                        style=_se_segmenti({**STILE_CARD, "display": "inline-block"}),
                    ),
                    html.Div(
                        [
                            html.P("Filtro categoria SPF", style=STILE_TITOLO_CARD),
                            dcc.Dropdown(
                                id="spf-categoria",
                                placeholder="Tutte le categorie",
                                multi=True,
                                style={"backgroundColor": "#e5e7eb", "color": "#1f2937"},
                            ),
                        ],
                        style={**STILE_CARD, "display": "inline-block", "minWidth": "300px",
                               "marginLeft": "12px"},
                    ),
                ],
                style={"display": "flex", "alignItems": "flex-start", "flexWrap": "wrap"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Osservati vs Predetti SPF (binned)", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="spf-scatter-oe", style={"height": "420px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.P("Distribuzione residui di Pearson", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="spf-residui", style={"height": "420px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                ],
                style={"display": "flex", "gap": "12px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Distribuzione incidenti per sito", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="spf-hist-incidenti", style={"height": "350px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.P("Riepilogo modelli SPF", style=STILE_TITOLO_CARD),
                            html.Div(id="spf-riepilogo-modelli"),
                        ],
                        style={**STILE_CARD, "flex": "1", "overflowX": "auto"},
                    ),
                ],
                style={"display": "flex", "gap": "12px"},
            ),
        ],
        style={"padding": "12px", "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Tab 3 — Analisi EB
# =====================================================================

def tab_eb() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.P("Filtro tipo sito", style=STILE_TITOLO_CARD),
                    dcc.RadioItems(
                        id="eb-tipo-sito",
                        options=[
                            {"label": " Segmenti", "value": "segmento"},
                            {"label": " Intersezioni", "value": "intersezione"},
                        ],
                        value=_tipo_default(),
                        labelStyle={"display": "inline-block", "color": "#1f2937",
                                    "fontSize": "13px", "marginRight": "16px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=_se_segmenti(STILE_CARD),
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Distribuzione excess_i (EB - SPF)", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="eb-hist-excess", style={"height": "380px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.P("Distribuzione excess EPDO", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="eb-hist-epdo", style={"height": "380px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                ],
                style={"display": "flex", "gap": "12px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Peso EB (w_i) vs n_incidenti", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="eb-scatter-peso", style={"height": "380px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.P("Top 30 siti per eccesso EPDO", style=STILE_TITOLO_CARD),
                            dash_table.DataTable(
                                id="eb-tabella-top",
                                page_size=15,
                                sort_action="native",
                                style_header={
                                    "backgroundColor": "#e5e7eb",
                                    "color": "#1f2937",
                                    "fontWeight": "600",
                                    "fontSize": "11px",
                                    "border": "none",
                                },
                                style_cell={
                                    "backgroundColor": "#ffffff",
                                    "color": "#1f2937",
                                    "fontSize": "11px",
                                    "border": "1px solid #e5e7eb",
                                    "padding": "4px 8px",
                                },
                            ),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                ],
                style={"display": "flex", "gap": "12px"},
            ),
        ],
        style={"padding": "12px", "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Tab 4 — Sensitivita' pesi
# =====================================================================

def _slider_peso(id_slider: str, label: str, valore: float) -> html.Div:
    return html.Div(
        [
            html.Label(label, style={"color": "#1f2937", "fontSize": "13px",
                                     "fontWeight": "600", "marginBottom": "4px"}),
            dcc.Slider(
                id=id_slider,
                min=0, max=100, step=5,
                value=int(valore * 100),
                marks={0: "0", 25: "25", 50: "50", 75: "75", 100: "100"},
                tooltip={"placement": "bottom", "always_visible": True},
            ),
        ],
        style={"marginBottom": "16px"},
    )


def tab_sensitivita() -> html.Div:
    # --- Colonna sinistra: ranking con pesi default (solo Eccesso EPDO) ---
    colonna_sinistra = html.Div(
        [
            html.Div(
                [
                    html.P("Filtri", style=STILE_TITOLO_CARD),
                    html.Label("Categoria stradale (segmenti)",
                               style=_se_segmenti({"color": "#1f2937", "fontSize": "12px",
                                                   "fontWeight": "600"})),
                    dcc.Dropdown(
                        id="sens-filtro-categoria",
                        placeholder="Tutte le categorie",
                        multi=True,
                        style=_se_segmenti({"backgroundColor": "#e5e7eb", "color": "#1f2937",
                                            "marginBottom": "12px", "marginTop": "4px"}),
                    ),
                    html.Label("Tipo intersezione",
                               style={"color": "#1f2937", "fontSize": "12px",
                                      "fontWeight": "600"}),
                    dcc.RadioItems(
                        id="sens-filtro-int",
                        options=[
                            {"label": " Tutte", "value": "tutte"},
                            {"label": " Semaforizzate", "value": "semaforizzata"},
                            {"label": " Non semaforizzate", "value": "non_semaforizzata"},
                        ],
                        value="tutte",
                        labelStyle={"display": "block", "color": "#1f2937",
                                    "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                        style={"marginTop": "4px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Ranking segmenti — pesi default (solo Eccesso EPDO)",
                           style=STILE_TITOLO_CARD),
                    html.Div(id="sens-rank-seg-default"),
                ],
                style=_se_segmenti(STILE_CARD),
            ),
            html.Div(
                [
                    html.P("Ranking intersezioni — pesi default (solo Eccesso EPDO)",
                           style=STILE_TITOLO_CARD),
                    html.Div(id="sens-rank-int-default"),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"flex": "1", "minWidth": "0"},
    )

    # --- Colonna destra: ranking con pesi personalizzati ---
    colonna_destra = html.Div(
        [
            html.Div(
                [
                    html.P("Pesi ICP personalizzati (normalizzati a somma = 1)",
                           style=STILE_TITOLO_CARD),
                    _slider_peso("peso-A", "A — Eccesso EB-EPDO", 1.00),
                    _slider_peso("peso-B", "B — Severita'", 0.00),
                    _slider_peso("peso-C", "C — Vulnerabilita' pedoni", 0.00),
                    html.Div(_slider_peso("peso-D", "D — Dispersione velocita'", 0.00),
                             style=_se_segmenti({})),
                    html.Div(id="pesi-normalizzati",
                             style={"color": "#4b5563", "fontSize": "12px",
                                    "marginTop": "8px"}),
                    html.Div(
                        [
                            html.Span("Spearman rho vs default — ",
                                      style={"color": "#4b5563", "fontSize": "12px"}),
                            html.Span(id="sens-rho-seg",
                                      style=_se_segmenti({"fontSize": "12px",
                                                          "fontWeight": "700"})),
                            html.Span(id="sens-rho-int",
                                      style={"fontSize": "12px", "fontWeight": "700",
                                             "marginLeft": "12px"}),
                        ],
                        style={"marginTop": "10px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Ranking segmenti — pesi personalizzati",
                           style=STILE_TITOLO_CARD),
                    html.Div(id="sens-rank-seg-nuovo"),
                ],
                style=_se_segmenti(STILE_CARD),
            ),
            html.Div(
                [
                    html.P("Ranking intersezioni — pesi personalizzati",
                           style=STILE_TITOLO_CARD),
                    html.Div(id="sens-rank-int-nuovo"),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"flex": "1", "minWidth": "0"},
    )

    return html.Div(
        [colonna_sinistra, colonna_destra],
        style={"display": "flex", "gap": "12px",
               "padding": "12px", "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Tab 5 — Vista decisionale
# =====================================================================

def tab_decisionale() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.P("Matrice di rischio (eccesso EB x severita')", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="scatter-matrice", style={"height": "450px"},
                                      config={"displayModeBar": True}),
                        ],
                        style={**STILE_CARD, "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.P("Distribuzione per fascia", style=STILE_TITOLO_CARD),
                            dcc.Graph(id="bar-fasce", style={"height": "450px"},
                                      config={"displayModeBar": False}),
                        ],
                        style={**STILE_CARD, "width": "300px", "flexShrink": "0"},
                    ),
                ],
                style={"display": "flex", "gap": "12px"},
            ),
            html.Div(
                [
                    html.P("Filtro categoria per classifica", style=STILE_TITOLO_CARD),
                    dcc.Dropdown(
                        id="dec-filtro-categoria",
                        placeholder="Tutte le categorie (classifica globale)",
                        multi=True,
                        style={"backgroundColor": "#e5e7eb", "color": "#1f2937"},
                    ),
                ],
                style={**STILE_CARD, "maxWidth": "500px"},
            ),
            html.Div(
                [
                    html.P("Top 50 siti per ICP", style=STILE_TITOLO_CARD),
                    dash_table.DataTable(
                        id="tabella-top",
                        page_size=20,
                        sort_action="native",
                        filter_action="native",
                        style_header={
                            "backgroundColor": "#e5e7eb",
                            "color": "#1f2937",
                            "fontWeight": "600",
                            "fontSize": "12px",
                            "border": "none",
                        },
                        style_cell={
                            "backgroundColor": "#ffffff",
                            "color": "#1f2937",
                            "fontSize": "12px",
                            "border": "1px solid #e5e7eb",
                            "padding": "6px 10px",
                        },
                        style_data_conditional=[
                            {"if": {"filter_query": '{fascia_priorita} = "altissima"'},
                             "backgroundColor": "#fbe9eb", "color": "#8c1c2c"},
                            {"if": {"filter_query": '{fascia_priorita} = "alta"'},
                             "backgroundColor": "#fdf2f3"},
                        ],
                    ),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"padding": "12px", "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Tab Classifiche — liste top X dei black spot (intersezioni)
# =====================================================================

CRITERI_DASH = [
    {"label": " Eccesso EPDO", "value": "eccesso"},
    {"label": " Numero di incidenti", "value": "incidenti"},
    {"label": " Priorita' agli utenti vulnerabili (eccesso EPDO, pedoni pesati x5)", "value": "vulnerabili"},
    {"label": " Solo utenti vulnerabili (incidenti con pedoni pesati per gravita')", "value": "pedoni"},
]


_BOTTONE = {"padding": "6px 10px", "border": "none", "borderRadius": "6px", "fontWeight": "600",
            "cursor": "pointer", "fontSize": "12px", "marginRight": "6px", "marginTop": "6px"}


STILE_LISTA_COMPATTA = {"flex": "0 0 440px", "minWidth": "360px", "maxWidth": "460px"}
STILE_LISTA_ESTESA = {"flex": "3", "minWidth": "420px"}
STILE_MAPPA_GRANDE = {"flex": "1", "minWidth": "420px"}
STILE_MAPPA_PICCOLA = {"flex": "2", "minWidth": "340px"}


def _pannello_correzioni() -> html.Div:
    """Correzione della posizione degli incidenti del sito selezionato."""
    return html.Div(
        [
            dcc.Checklist(id="cls-correggi", options=[{"label": " Correggi posizioni degli incidenti",
                                                       "value": "on"}],
                          value=[], inputStyle={"marginRight": "6px"},
                          labelStyle={"fontWeight": "600", "color": "#8c1c2c", "fontSize": "13px"}),
            html.Div(
                [
                    html.Div(id="cls-corr-istruzioni", style={"fontSize": "12px", "color": "#1f2937",
                                                              "margin": "6px 0"}),
                    dcc.Checklist(id="cls-corr-check", options=[], value=[],
                                  labelStyle={"display": "block", "fontSize": "11px", "color": "#1f2937"},
                                  inputStyle={"marginRight": "6px"},
                                  style={"maxHeight": "180px", "overflowY": "auto"}),
                    dcc.Input(id="cls-corr-nota", type="text", placeholder="Nota (facoltativa)", debounce=False,
                              style={"width": "100%", "marginTop": "6px", "padding": "5px", "fontSize": "12px",
                                     "border": "1px solid #d1d5db", "borderRadius": "6px"}),
                    html.Div([
                        html.Button("Salva nuova posizione", id="cls-corr-salva",
                                    style={**_BOTTONE, "backgroundColor": "#8c1c2c", "color": "#ffffff"}),
                        html.Button("Escludi dal sito (posizione ignota)", id="cls-corr-escludi",
                                    style={**_BOTTONE, "backgroundColor": "#e5e7eb", "color": "#1f2937"}),
                        html.Button("Annulla selezione", id="cls-corr-annulla",
                                    style={**_BOTTONE, "backgroundColor": "#ffffff", "color": "#8c1c2c",
                                           "border": "1px solid #8c1c2c"}),
                    ]),
                    html.Div(id="cls-corr-msg", style={"fontSize": "12px", "color": "#8c1c2c", "marginTop": "6px"}),
                    html.P("Correzioni salvate per questo sito", style={**STILE_TITOLO_CARD, "marginTop": "12px"}),
                    dash_table.DataTable(
                        id="cls-corr-dt", data=[], row_selectable="multi", selected_rows=[], page_size=8,
                        columns=[{"name": n, "id": c} for c, n in
                                 [("data", "Data"), ("vie", "Vie"), ("azione", "Correzione"), ("nota", "Nota"),
                                  ("data_modifica", "Salvata il")]],
                        style_header={"backgroundColor": "#e5e7eb", "fontWeight": "600", "fontSize": "11px"},
                        style_cell={"fontSize": "11px", "textAlign": "left", "whiteSpace": "normal",
                                    "height": "auto", "padding": "3px 6px"}),
                    html.Button("Annulla le correzioni selezionate", id="cls-corr-rimuovi",
                                style={**_BOTTONE, "backgroundColor": "#ffffff", "color": "#1f2937",
                                       "border": "1px solid #d1d5db"}),
                    html.P("Le correzioni si salvano in data/raw/correzioni_incidenti.csv e restano in rosso sulla "
                           "mappa. Le classifiche cambiano dopo aver lanciato run_pipeline_correzioni.",
                           style={"fontSize": "11px", "color": "#6b7280", "marginTop": "8px"}),
                ],
                id="cls-corr-corpo", style={"display": "none"},
            ),
            dcc.Store(id="cls-corr-ids", data=[]),
            dcc.Store(id="cls-corr-dest"),
            dcc.Store(id="cls-corr-ver", data=0),
        ],
        style={"marginTop": "10px", "borderTop": "1px solid #e5e7eb", "paddingTop": "8px"},
    )


def tab_classifiche() -> html.Div:
    stile_label = {"display": "block", "color": "#1f2937", "fontSize": "13px",
                   "marginBottom": "6px"}
    titolo = {**STILE_TITOLO_CARD, "marginTop": "16px"}
    controlli = html.Div(
        [
            html.P("Siti", style=STILE_TITOLO_CARD),
            dcc.RadioItems(id="cls-tipo",
                           options=[{"label": " Intersezioni", "value": "I"},
                                    {"label": " Intersezioni + tratti stradali", "value": "IS"}],
                           value="I", labelStyle=stile_label, inputStyle={"marginRight": "6px"}),
            html.P("Classifica", style=titolo),
            dcc.RadioItems(id="cls-classifica", options=CRITERI_DASH, value="eccesso",
                           labelStyle=stile_label, inputStyle={"marginRight": "6px"}),
            html.P("Periodo dei dati", style=titolo),
            dcc.Dropdown(id="cls-periodo", options=[{"label": p, "value": p} for p in PERIODI],
                         value=PERIODI[0] if PERIODI else None, clearable=False),
            html.P("Primi X siti", style=titolo),
            dcc.Input(id="cls-top", type="number", min=1, max=500, step=1, value=100, debounce=True,
                      style={"width": "100px", "fontSize": "15px", "padding": "6px",
                             "backgroundColor": "#f9fafb", "color": "#1f2937",
                             "border": "1px solid #d1d5db", "borderRadius": "6px"}),
            html.P("Sito selezionato", style=titolo),
            dcc.Checklist(id="cls-mostra",
                          options=[{"label": " Incidenti del sito (incrocio assegnato o civico geocodificato)",
                                    "value": "mod"},
                                   {"label": " Posizione registrata (solo coordinate affidabili)", "value": "reg"}],
                          value=["mod"], labelStyle=stile_label, inputStyle={"marginRight": "6px"}),
            html.Button("Torna alla vista d'insieme", id="cls-reset",
                        style={"marginTop": "4px", "padding": "6px 10px", "backgroundColor": "#ffffff",
                               "color": "#8c1c2c", "border": "1px solid #8c1c2c", "borderRadius": "6px",
                               "fontWeight": "600", "cursor": "pointer", "fontSize": "12px"}),
            html.P("Riepilogo", style=titolo),
            html.Div(id="cls-riepilogo", style={"color": "#1f2937", "fontSize": "13px", "lineHeight": "1.5"}),
            dcc.Store(id="cls-sel"),
        ],
        style={**STILE_CARD, "flex": "0 0 270px", "minWidth": "250px"},
    )
    tabella = dash_table.DataTable(
        id="cls-dt", data=[], columns=[], page_size=20, sort_action="native", filter_action="native",
        markdown_options={"html": True}, tooltip_delay=0, tooltip_duration=None,
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#e5e7eb", "color": "#1f2937", "fontWeight": "600",
                      "fontSize": "11px", "border": "none", "whiteSpace": "normal"},
        style_filter={"backgroundColor": "#f9fafb"},
        style_cell={"backgroundColor": "#ffffff", "color": "#1f2937", "fontSize": "11px",
                    "border": "1px solid #e5e7eb", "padding": "4px 6px", "whiteSpace": "normal",
                    "height": "auto", "cursor": "pointer"},
        style_cell_conditional=[
            {"if": {"column_id": c}, "textAlign": "left"} for c in ["sito", "tipo", "andamento", "intervento"]
        ] + [{"if": {"column_id": "sito"}, "minWidth": "200px", "maxWidth": "380px", "fontSize": "12px"},
             {"if": {"column_id": "intervento"}, "maxWidth": "200px"}],
        css=[{"selector": ".dash-cell-value p", "rule": "margin: 0;"},
             {"selector": ".show-hide", "rule": "display: none;"},
             {"selector": ".badge", "rule": "background:#8c1c2c;color:#fff;border-radius:4px;"
                                            "padding:0 5px;margin-left:6px;font-size:10px;white-space:nowrap;"}],
    )
    return html.Div(
        [
            html.Div(
                [
                    controlli,
                    html.Div([
                        html.Div([
                            html.P(id="cls-titolo-lista", style={**STILE_TITOLO_CARD, "flex": "1", "margin": "0"}),
                            html.Button("Estendi tabella", id="cls-estendi", n_clicks=0,
                                        style={**_BOTTONE, "marginTop": "0", "backgroundColor": "#ffffff",
                                               "color": "#8c1c2c", "border": "1px solid #8c1c2c"}),
                        ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "8px"}),
                        tabella],
                        id="cls-card-lista", style={**STILE_CARD, **STILE_LISTA_COMPATTA}),
                    html.Div([dcc.Graph(id="cls-mappa", style={"height": "780px"}, responsive=True,
                                        config={"scrollZoom": True}),
                              _pannello_correzioni()],
                             id="cls-card-mappa", style={**STILE_CARD, **STILE_MAPPA_GRANDE}),
                ],
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "flex-start"},
            ),
            html.Div(
                [
                    html.P("Esporta", style=STILE_TITOLO_CARD),
                    html.Button("Scarica la lista (CSV)", id="cls-scarica",
                                style={"padding": "8px 12px", "backgroundColor": "#8c1c2c", "color": "#ffffff",
                                       "border": "none", "borderRadius": "6px", "fontWeight": "600",
                                       "cursor": "pointer"}),
                    dcc.Download(id="cls-download"),
                    html.P(
                        "La classifica si stila tra i 500 siti con piu' incidenti (per ogni configurazione). "
                        "Siti: incroci, con i nodi della stessa piazza o dello stesso incrocio spezzato uniti; "
                        "tratti: incidenti vicini lungo la stessa via (al piu' 150 m), esclusi quelli gia' "
                        "assegnati agli incroci. EPDO: mortale 12, ferito 3, solo danni 1. Eccesso: EPDO oltre "
                        "l'atteso del modello (SPF) per siti simili. Utenti vulnerabili: incidenti con pedoni "
                        "pesati 5 volte. Etichetta rossa 'da controllare': localizzazione o assegnazione degli "
                        "incidenti da verificare (passare il mouse sul nome per i motivi). Clic su un nome: "
                        "la mappa si sposta sul sito e mostra i suoi incidenti nella posizione usata dal modello "
                        "(incrocio a cui sono assegnati o civico geocodificato), raggruppati per punto; la posizione "
                        "registrata si puo' aggiungere solo per gli incidenti con coordinate affidabili "
                        "(gen 2019 - mar 2022 e da nov 2025, se coerenti con le vie dichiarate).",
                        style={"color": "#6b7280", "fontSize": "12px", "marginTop": "10px"}),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"padding": "12px", "backgroundColor": "#f3f4f6"},
    )


# =====================================================================
# Layout principale
# =====================================================================

def costruisci_layout(mostra_moduli_pss: bool = False) -> html.Div:
    """Layout principale.

    ``mostra_moduli_pss``: se True aggiunge le tab dei moduli PSS
    (Equita', Scenari, Valutazione). Default False: la dashboard mostra
    solo l'identificazione dei black spot (config ``dashboard``).
    """
    tab_style = {"color": "#6b7280", "backgroundColor": "#f3f4f6",
                 "border": "none", "padding": "6px 16px"}
    tab_selected = {"color": "#ffffff", "backgroundColor": ROSSO_RSM,
                    "border": "none", "padding": "6px 16px", "fontWeight": "600"}
    tab_pss = [
        dcc.Tab(label="Equita'", value="equita",
                style=tab_style, selected_style=tab_selected),
        dcc.Tab(label="Scenari", value="scenari",
                style=tab_style, selected_style=tab_selected),
        dcc.Tab(label="Valutazione", value="valutazione",
                style=tab_style, selected_style=tab_selected),
    ] if mostra_moduli_pss else []
    return html.Div(
        [
            html.Div(
                [
                    html.H1(
                        "Black Point Roma",
                        style={"color": ROSSO_RSM, "fontSize": "18px",
                               "margin": "0", "fontWeight": "700"},
                    ),
                    html.Span(
                        "Sistema di identificazione dei siti ad alta incidentalita'",
                        style={"color": "#6b7280", "fontSize": "12px"},
                    ),
                    html.Div(
                        dcc.Tabs(
                            id="tabs-principale",
                            value="classifiche" if SOLO_INTERSEZIONI else "mappa",
                            children=[
                                *([dcc.Tab(label="Classifiche", value="classifiche",
                                           style=tab_style, selected_style=tab_selected)]
                                  if SOLO_INTERSEZIONI else []),
                                dcc.Tab(label="Mappa", value="mappa",
                                        style=tab_style, selected_style=tab_selected),
                                dcc.Tab(label="Analisi SPF", value="spf",
                                        style=tab_style, selected_style=tab_selected),
                                dcc.Tab(label="Analisi EB", value="eb",
                                        style=tab_style, selected_style=tab_selected),
                                dcc.Tab(label="Sensitivita' pesi", value="sensitivita",
                                        style=tab_style, selected_style=tab_selected),
                                *tab_pss,
                                dcc.Tab(label="Vista decisionale", value="decisionale",
                                        style=tab_style, selected_style=tab_selected),
                            ],
                        ),
                        style={"marginLeft": "auto"},
                    ),
                ],
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "16px",
                    "padding": "10px 16px",
                    "backgroundColor": "#ffffff",
                    "borderBottom": f"3px solid {ROSSO_RSM}",
                },
            ),
            html.Div(id="contenuto-tab"),
            dcc.Store(id="sito-selezionato"),
            dcc.Store(id="pesi-correnti",
                      data={"A": 100, "B": 0, "C": 0, "D": 0}),
        ],
        style={"fontFamily": "'Inter', 'Segoe UI', sans-serif",
               "backgroundColor": "#f3f4f6", "minHeight": "100vh"},
    )


# ---------------------------------------------------------------------------
# Tab Equita' (Modulo B del PSS)
# ---------------------------------------------------------------------------

# Palette bivariata 3x3 (Stevens purple-blue): righe = bisogno (1=basso,
# 3=alto), colonne = dotazione (1=bassa, 3=alta). "3-1" = alto bisogno e
# bassa dotazione -> il mismatch da evidenziare.
COLORI_BIVARIATA = {
    "1-1": "#e8e8e8", "1-2": "#ace4e4", "1-3": "#5ac8c8",
    "2-1": "#dfb0d6", "2-2": "#a5add3", "2-3": "#5698b9",
    "3-1": "#be64ac", "3-2": "#8c62aa", "3-3": "#3b4994",
}


def _legenda_bivariata() -> html.Div:
    """Griglia 3x3 della choropleth bivariata (bisogno x dotazione)."""
    righe = []
    for b in (3, 2, 1):  # bisogno alto in alto
        celle = []
        for d in (1, 2, 3):
            celle.append(html.Div(style={
                "width": "22px", "height": "22px",
                "backgroundColor": COLORI_BIVARIATA[f"{b}-{d}"],
                "outline": "2px solid #8c1c2c" if (b, d) == (3, 1) else "none",
            }))
        righe.append(html.Div(celle, style={"display": "flex", "gap": "2px",
                                            "marginBottom": "2px"}))
    return html.Div(
        [
            html.Div(righe),
            html.Div("dotazione →", style={"color": "#6b7280", "fontSize": "10px"}),
            html.Div("↑ bisogno", style={"color": "#6b7280", "fontSize": "10px"}),
            html.Div("bordo rosa = zona prioritaria (3-1)",
                     style={"color": "#8c1c2c", "fontSize": "10px",
                            "marginTop": "4px"}),
        ]
    )


def tab_equita() -> html.Div:
    pannello_controlli = html.Div(
        [
            html.Div(
                [
                    html.P("Vista mappa", style=STILE_TITOLO_CARD),
                    dcc.RadioItems(
                        id="equita-vista",
                        options=[
                            {"label": " Bivariata bisogno x dotazione", "value": "bivariata"},
                            {"label": " Bisogno", "value": "bisogno"},
                            {"label": " Vulnerabilita' sociale", "value": "vulnerabilita"},
                            {"label": " Dotazione interventi", "value": "dotazione"},
                            {"label": " Equity priority zones", "value": "priority"},
                            {"label": " Cluster LISA", "value": "lisa"},
                        ],
                        value="bivariata",
                        labelStyle={"display": "block", "color": "#1f2937", "fontSize": "13px"},
                        inputStyle={"marginRight": "6px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Tipologia interventi", style=STILE_TITOLO_CARD),
                    dcc.Dropdown(
                        id="equita-tipo",
                        options=[],   # popolato dal callback
                        value="dot_totale",
                        clearable=False,
                        style={"fontSize": "12px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Legenda bivariata", style=STILE_TITOLO_CARD),
                    _legenda_bivariata(),
                ],
                style=STILE_CARD,
            ),
            html.Div(id="equita-indici", style=STILE_CARD),
        ],
        style={"width": "250px", "flexShrink": "0"},
    )

    pannello_grafici = html.Div(
        [
            html.Div(
                [
                    html.P("Curva di Lorenz della dotazione", style=STILE_TITOLO_CARD),
                    dcc.Graph(id="equita-lorenz", style={"height": "260px"},
                              config={"displayModeBar": False}),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Sensibilita' (concentration index per schema di pesi)",
                           style=STILE_TITOLO_CARD),
                    html.Div(id="equita-sensibilita"),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "320px", "flexShrink": "0"},
    )

    return html.Div(
        [
            pannello_controlli,
            html.Div(
                dcc.Graph(
                    id="equita-mappa",
                    style={"height": "calc(100vh - 100px)"},
                    config={"scrollZoom": True},
                ),
                style={"flexGrow": "1"},
            ),
            pannello_grafici,
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px"},
    )


# ---------------------------------------------------------------------------
# Tab Scenari / Ottimizzazione (Modulo C del PSS)
# ---------------------------------------------------------------------------


def tab_scenari() -> html.Div:
    pannello_controlli = html.Div(
        [
            html.Div(
                [
                    html.P("Peso equita'", style=STILE_TITOLO_CARD),
                    html.Div("efficienza  <->  equita'",
                             style={"color": "#6b7280", "fontSize": "11px",
                                    "marginBottom": "6px"}),
                    dcc.Slider(
                        id="scenari-peso",
                        min=0.0, max=1.0, step=0.1, value=0.5,
                        marks={0: "0", 0.5: "0.5", 1: "1"},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(id="scenari-riepilogo", style=STILE_CARD),
            html.Div(
                [
                    html.P("Come leggere", style=STILE_TITOLO_CARD),
                    html.P(
                        "Ogni scenario propone le localizzazioni ottime "
                        "(MCLP) per il budget configurato. Lo slider sposta "
                        "il peso della domanda dal rischio (excess EPDO) "
                        "alla vulnerabilita' sociale. Gli scenari sono "
                        "pre-calcolati dalla pipeline (s09).",
                        style={"color": "#6b7280", "fontSize": "11px"},
                    ),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "250px", "flexShrink": "0"},
    )

    pannello_grafici = html.Div(
        [
            html.Div(
                [
                    html.P("Frontiera efficienza-equita'", style=STILE_TITOLO_CARD),
                    dcc.Graph(id="scenari-pareto", style={"height": "300px"},
                              config={"displayModeBar": False}),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Siti proposti", style=STILE_TITOLO_CARD),
                    html.Div(id="scenari-tabella"),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "360px", "flexShrink": "0"},
    )

    return html.Div(
        [
            pannello_controlli,
            html.Div(
                dcc.Graph(
                    id="scenari-mappa",
                    style={"height": "calc(100vh - 100px)"},
                    config={"scrollZoom": True},
                ),
                style={"flexGrow": "1"},
            ),
            pannello_grafici,
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px"},
    )


# ---------------------------------------------------------------------------
# Tab Valutazione before-after (Modulo D del PSS)
# ---------------------------------------------------------------------------


def tab_valutazione() -> html.Div:
    pannello_controlli = html.Div(
        [
            html.Div(
                [
                    html.P("Tipologia", style=STILE_TITOLO_CARD),
                    dcc.Dropdown(
                        id="valutazione-tipo",
                        options=[],   # popolato dal callback
                        value="tutti",
                        clearable=False,
                        style={"fontSize": "12px"},
                    ),
                ],
                style=STILE_CARD,
            ),
            html.Div(id="valutazione-riepilogo", style=STILE_CARD),
            html.Div(
                [
                    html.P("Come leggere", style=STILE_TITOLO_CARD),
                    html.P(
                        "theta e' l'indice di efficacia Empirical Bayes "
                        "(Hauer): theta = 0.75 significa -25% di incidenti "
                        "rispetto al controfattuale 'senza intervento'. "
                        "Gli interventi con data segnaposto o con dati "
                        "insufficienti nel dopo restano 'in attesa' e si "
                        "valutano da soli quando le date reali arrivano "
                        "nel CSV di override.",
                        style={"color": "#6b7280", "fontSize": "11px"},
                    ),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "250px", "flexShrink": "0"},
    )

    pannello_grafici = html.Div(
        [
            html.Div(
                [
                    html.P("Efficacia per intervento (theta, IC 95%)",
                           style=STILE_TITOLO_CARD),
                    dcc.Graph(id="valutazione-forest", style={"height": "340px"},
                              config={"displayModeBar": False}),
                ],
                style=STILE_CARD,
            ),
            html.Div(
                [
                    html.P("Dettaglio valutazioni", style=STILE_TITOLO_CARD),
                    html.Div(id="valutazione-tabella"),
                ],
                style=STILE_CARD,
            ),
        ],
        style={"width": "380px", "flexShrink": "0"},
    )

    return html.Div(
        [
            pannello_controlli,
            html.Div(
                dcc.Graph(
                    id="valutazione-mappa",
                    style={"height": "calc(100vh - 100px)"},
                    config={"scrollZoom": True},
                ),
                style={"flexGrow": "1"},
            ),
            pannello_grafici,
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px"},
    )
