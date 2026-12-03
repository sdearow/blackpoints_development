"""Localizzazione teorica dell'incrocio tra due vie su una rete stradale.

Usato per ricollocare gli incidenti registrati "all'intersezione" con
via1/via2 sull'incrocio reale della rete (OSM o TomTom), indipendentemente
dalle coordinate registrate.

Dato il nome di via1 e via2 restituisce i punti in cui le due vie si
incontrano nella rete (uno per ogni incrocio distinto) e il livello di
corrispondenza dei nomi usato, dal piu' sicuro al piu' permissivo:

  nome          nome completo identico (dopo normalizzazione)
  denominazione stesso nome senza tipo di strada (Via/Viale/Piazza...)
  parole        stesse parole significative, in qualsiasi ordine
  compatto      stesso nome senza spazi ("Passo Lombardo"/"Passolombardo")
  suffisso      nome incompleto contenuto in un solo nome di rete
                ("Via Bresadola" -> "Via Giacomo Bresadola")
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import numpy as np
from shapely.ops import nearest_points, unary_union

from src.s00_pulizia_incidenti import ABBREVIAZIONI_STRADA

DUG = {"via", "viale", "piazza", "piazzale", "largo", "lungotevere",
       "circonvallazione", "corso", "vicolo", "piazzetta", "strada",
       "lungomare", "galleria", "ponte", "salita", "clivo", "borgo", "rampa",
       "scalinata", "vialetto", "traversa", "svincolo", "raccordo",
       "passeggiata", "discesa", "parco", "giardino", "viadotto", "rotatoria"}
SANTI = {"s", "san", "santa", "santo", "santi", "ss", "sant"}
PREPOSIZIONI = {"di", "del", "della", "dei", "delle", "degli", "dello", "d",
                "da", "dal", "dalla", "dalle", "al", "alla", "alle", "e",
                "dell", "nell", "sull", "all", "dall", "l", "a", "in", "per"}
NUMERI = {
    "uno": "1", "due": "2", "tre": "3", "quattro": "4", "cinque": "5",
    "sei": "6", "sette": "7", "otto": "8", "nove": "9", "dieci": "10",
    "undici": "11", "dodici": "12", "tredici": "13", "quattordici": "14",
    "quindici": "15", "sedici": "16", "diciassette": "17", "diciotto": "18",
    "diciannove": "19", "venti": "20", "ventuno": "21", "ventidue": "22",
    "ventitre": "23", "ventiquattro": "24", "venticinque": "25",
    "ventisei": "26", "ventisette": "27", "ventotto": "28",
    "ventinove": "29", "trenta": "30", "trentuno": "31",
}
# Ordinali (maschile e femminile): "Gregorio Settimo" = "Gregorio VII",
# "Diciassettesima Olimpiade" = "XVII Olimpiade". La conversione e'
# applicata identica ai nomi del dato e della rete, quindi non altera nomi
# propri come "Primo" (Via Don Primo Mazzolari) nel confronto.
_ORDINALI = ["primo", "secondo", "terzo", "quarto", "quinto", "sesto",
             "settimo", "ottavo", "nono", "decimo", "undicesimo", "dodicesimo",
             "tredicesimo", "quattordicesimo", "quindicesimo", "sedicesimo",
             "diciassettesimo", "diciottesimo", "diciannovesimo", "ventesimo",
             "ventunesimo", "ventiduesimo", "ventitreesimo", "ventiquattresimo",
             "venticinquesimo", "ventiseiesimo", "ventisettesimo", "ventottesimo",
             "ventinovesimo", "trentesimo", "trentunesimo"]
for _n, _o in enumerate(_ORDINALI, start=1):
    NUMERI[_o] = str(_n)
    NUMERI[_o[:-1] + "a"] = str(_n)
# Numeri romani fino a XXXIX (solo I, V, X, L: evita "di", "mi", ...).
ROMANI = re.compile(r"^(?=[ivxl]{2,}$)(xl|l?x{0,3})(ix|iv|v?i{0,3})$")
LIVELLI = ["nome", "denominazione", "parole", "compatto", "suffisso", "simile"]
SOGLIA_SIMILE = 90   # similarita' minima (0-100) per il livello "simile"
MARGINE_SIMILE = 4   # distacco minimo dal secondo nome piu' simile
RAGGIO_VICINANZA_M = 30.0
RAGGIO_CLUSTER_M = 150.0


def _romano(s):
    val = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    tot = 0
    for a, b in zip(s, s[1:] + " "):
        v = val[a]
        tot += -v if b != " " and val.get(b, 0) > v else v
    return str(tot)


def parole_norm(s):
    """Lista di parole normalizzate (minuscolo, senza accenti, abbreviazioni
    espanse, numeri in cifre, senza prefissi di santo)."""
    if not isinstance(s, str) or not s.strip():
        return []
    for pattern, sost in ABBREVIAZIONI_STRADA:
        s = pattern.sub(sost, s)
    # articolo eliso senza apostrofo: "dOro" -> "d Oro", "dellOceano"
    s = re.sub(r"\b(d|dell|nell|sull|all|dall|l)(?=[A-Z])", r"\1 ", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    out = []
    for p in s.split():
        p = NUMERI.get(p, p)
        if ROMANI.match(p):
            p = _romano(p)
        if p not in SANTI:
            out.append(p)
    # Romano di una sola lettera in fondo al nome: "Umberto I", "Pio X".
    if len(out) > 1 and out[-1] in ("i", "v", "x"):
        out[-1] = _romano(out[-1])
    return out


def chiave(s):
    return " ".join(parole_norm(s)) or None


def _chiavi_derivate(parole):
    """Chiavi per i livelli denominazione/parole/compatto."""
    resto = list(parole)
    if resto and resto[0] in DUG:
        resto = resto[1:]
    while resto and resto[0] in PREPOSIZIONI:
        resto = resto[1:]
    denom = " ".join(resto) or None
    signif = [p for p in resto if p not in PREPOSIZIONI]
    bag = " ".join(sorted(signif)) or None
    compatto = "".join(signif) or None
    return denom, bag, compatto, signif


class IndiceIncroci:
    def __init__(self, gdf_rete, col_nome="toponimo", tutti_i_vertici=False):
        """``tutti_i_vertici``: True per reti come OSM, dove una via
        attraversa gli incroci senza interrompersi e l'incrocio e' un
        vertice condiviso a meta' linea (TomTom invece spezza gli archi
        agli incroci, bastano gli estremi)."""
        self.geom_per_chiave = defaultdict(list)
        self.nodi_per_chiave = defaultdict(set)
        self.per_livello = {lv: defaultdict(set) for lv in LIVELLI[1:4]}
        self.signif = {}
        self.nodi_xy = {}
        for geom, nome in zip(gdf_rete.geometry, gdf_rete[col_nome]):
            par = parole_norm(nome)
            if not par or geom is None:
                continue
            k = " ".join(par)
            self.geom_per_chiave[k].append(geom)
            if k not in self.signif:
                denom, bag, comp, signif = _chiavi_derivate(par)
                for lv, v in zip(LIVELLI[1:4], (denom, bag, comp)):
                    if v:
                        self.per_livello[lv][v].add(k)
                self.signif[k] = signif
            linee = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
            if tutti_i_vertici:
                punti = [p for ln in linee for p in ln.coords]
            else:
                punti = (linee[0].coords[0], linee[-1].coords[-1])
            for p in punti:
                nid = (round(p[0] / 1.5), round(p[1] / 1.5))
                self.nodi_xy[nid] = (p[0], p[1])
                self.nodi_per_chiave[k].add(nid)
        self.chiavi = set(self.geom_per_chiave)
        self._denominazioni = list(self.per_livello["denominazione"])
        self._unioni = {}
        self._cache = {}
        self._cache_nomi = {}

    def risolvi_nome(self, nome):
        """(chiavi di rete compatibili, livello)."""
        if nome in self._cache_nomi:
            return self._cache_nomi[nome]
        out = self._risolvi(nome)
        if not out[0] and isinstance(nome, str) and re.search(r"[-/]", nome):
            # due vie nello stesso campo: "Casilina- Filarete"
            chiavi, livelli = set(), []
            for parte in re.split(r"[-/]", nome):
                c, lv = self._risolvi(parte)
                if c:
                    chiavi |= c
                    livelli.append(lv)
            if chiavi:
                out = (chiavi, "composto")
        self._cache_nomi[nome] = out
        return out

    def _risolvi(self, nome):
        par = parole_norm(nome)
        if not par:
            return set(), "vuoto"
        k = " ".join(par)
        if k in self.chiavi:
            return {k}, "nome"
        denom, bag, comp, signif = _chiavi_derivate(par)
        for lv, v in zip(LIVELLI[1:4], (denom, bag, comp)):
            if v and v in self.per_livello[lv]:
                return set(self.per_livello[lv][v]), lv
        # nome incompleto o troncato: parole significative tutte contenute,
        # in coda, in un solo nome di rete (parola lunga almeno 5 lettere)
        if signif and max(len(p) for p in signif) >= 5:
            cand = [c for c, s in self.signif.items()
                    if len(s) > len(signif) and s[-len(signif):] == signif]
            if len(cand) == 1:
                return {cand[0]}, "suffisso"
            if len(nome) >= 38:
                cand = [c for c in self.chiavi if c.startswith(k)]
                if len(cand) == 1:
                    return {cand[0]}, "suffisso"
        # Refusi e varianti di scrittura ("Via Lazzaro Spalanzani"): nome
        # di rete piu' simile, solo se molto simile e nettamente il migliore.
        if denom and len(denom) >= 6:
            from rapidfuzz import fuzz, process
            scelte = process.extract(denom, self._denominazioni, scorer=fuzz.ratio, limit=2)
            if scelte and scelte[0][1] >= SOGLIA_SIMILE and (
                    len(scelte) == 1 or scelte[0][1] - scelte[1][1] >= MARGINE_SIMILE):
                return set(self.per_livello["denominazione"][scelte[0][0]]), "simile"
        return set(), "assente"

    def _unione(self, chiavi):
        key = tuple(sorted(chiavi))
        if key not in self._unioni:
            self._unioni[key] = unary_union(
                [g for c in chiavi for g in self.geom_per_chiave[c]])
        return self._unioni[key]

    def incroci(self, nome1, nome2):
        """(lista di punti (x, y), livello). Livello 'vicinanza' se le vie non
        hanno nodi in comune ma passano entro 30 m; altrimenti
        'via1_assente' / 'via2_assente' / 'non_si_incrociano'."""
        ck = (nome1, nome2)
        if ck in self._cache:
            return self._cache[ck]
        c1, l1 = self.risolvi_nome(nome1)
        c2, l2 = self.risolvi_nome(nome2)
        if not c1:
            out = ([], "via1_assente")
        elif not c2:
            out = ([], "via2_assente")
        else:
            ordine = LIVELLI + ["composto"]
            livello = max(l1, l2, key=ordine.index)
            nodi = set()
            for a in c1:
                for b in c2:
                    nodi |= self.nodi_per_chiave[a] & self.nodi_per_chiave[b]
            if nodi:
                pts = np.array([self.nodi_xy[n] for n in nodi])
                out = (_cluster(pts), livello)
            else:
                g1, g2 = self._unione(c1), self._unione(c2)
                if g1.distance(g2) <= RAGGIO_VICINANZA_M:
                    p1, p2 = nearest_points(g1, g2)
                    out = ([((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)], "vicinanza")
                else:
                    out = ([], "non_si_incrociano")
        self._cache[ck] = out
        return out


def _cluster(pts):
    """Raggruppa i nodi entro 150 m: un baricentro per incrocio distinto."""
    lab = -np.ones(len(pts), int)
    g = 0
    for i in range(len(pts)):
        if lab[i] >= 0:
            continue
        pila = [i]
        lab[i] = g
        while pila:
            j = pila.pop()
            d = np.hypot(pts[:, 0] - pts[j, 0], pts[:, 1] - pts[j, 1])
            vicini = np.where((d <= RAGGIO_CLUSTER_M) & (lab < 0))[0]
            lab[vicini] = g
            pila.extend(vicini.tolist())
        g += 1
    return [tuple(pts[lab == c].mean(axis=0)) for c in range(g)]
