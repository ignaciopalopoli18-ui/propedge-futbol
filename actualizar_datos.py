import difflib
import json
import math
import os
import re
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr

from modules.calibration_audit import audit_negbin_dispersion, calibration_audit
from modules.contextual_splits import compute_referee_profile, elo_band_split
from modules.copula_parlays import ParlayLeg, price_correlated_parlay

TEMPORADA = "2627"
XI_MODELO = 0.0045
N_SIMS = 10000

SESSION = requests.Session()

EUROPA = {
    "premier": {
        "nombre": "Premier League", "codigo": "E0", "espn": "eng.1", "region": "europa",
        "copas": [("eng.fa", "FA Cup"), ("eng.league_cup", "Carabao Cup")],
    },
    "laliga": {
        "nombre": "La Liga", "codigo": "SP1", "espn": "esp.1", "region": "europa",
        "copas": [("esp.copa_del_rey", "Copa del Rey"), ("esp.super_cup", "Supercopa")],
    },
    "serie_a": {
        "nombre": "Serie A", "codigo": "I1", "espn": "ita.1", "region": "europa",
        "copas": [("ita.coppa_italia", "Coppa Italia"), ("ita.super_cup", "Supercoppa")],
    },
    "bundesliga": {
        "nombre": "Bundesliga", "codigo": "D1", "espn": "ger.1", "region": "europa",
        "copas": [("ger.dfb_pokal", "DFB-Pokal")],
    },
    "ligue_1": {
        "nombre": "Ligue 1", "codigo": "F1", "espn": "fra.1", "region": "europa",
        "copas": [("fra.coupe_de_france", "Coupe de France")],
    },
}

LATAM = {
    "argentina": {
        "nombre": "Liga Argentina", "espn": "arg.1", "region": "latam",
        "copas": [("arg.copa", "Copa Argentina"), ("arg.supercopa", "Supercopa Arg.")],
    },
    "brasil": {
        "nombre": "Brasileirão", "espn": "bra.1", "region": "latam",
        "copas": [("bra.copa_do_brazil", "Copa do Brasil")],
    },
}

COLS_FD_CORE = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "HC", "AC", "HS", "AS", "HST", "AST", "HY", "AY"
]

ALIASES = {
    "man city": "manchester city",
    "man united": "manchester united",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "wolves": "wolverhampton wanderers",
    "spurs": "tottenham hotspur",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "leicester": "leicester city",
    "ipswich": "ipswich town",
    "leeds": "leeds united",
    "ath madrid": "atletico madrid",
    "ath bilbao": "athletic club",
    "sociedad": "real sociedad",
    "betis": "real betis",
    "vallecano": "rayo vallecano",
    "espanol": "espanyol",
    "celta": "celta vigo",
    "alaves": "deportivo alaves",
    "milan": "ac milan",
    "inter": "internazionale",
    "verona": "hellas verona",
    "ein frankfurt": "eintracht frankfurt",
    "m gladbach": "borussia monchengladbach",
    "mgladbach": "borussia monchengladbach",
    "dortmund": "borussia dortmund",
    "leverkusen": "bayer leverkusen",
    "bayern munich": "bayern munich",
    "mainz": "mainz",
    "st pauli": "st pauli",
    "paris sg": "paris saint germain",
    "st etienne": "saint etienne",
    "lyon": "olympique lyonnais",
    "marseille": "olympique marseille",
}

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()
    return re.sub(r"\s+", " ", s)

def get_json(url, timeout=14):
    r = SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()

def meses_ultimos(cantidad=6):
    hoy = datetime.now(timezone.utc)
    y, m = hoy.year, hoy.month
    out = []
    for _ in range(cantidad):
        out.append(f"{y}{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return out

def extraer_logo_team(t):
    if not isinstance(t, dict):
        return ""
    if t.get("logo"):
        return t["logo"]
    logos = t.get("logos") or []
    return logos[0].get("href", "") if logos else ""

def cargar_cache_anterior():
    if not os.path.exists("datos.json"):
        return {}
    try:
        with open("datos.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

# ================= ESPN HELPERS =================
def espn_equipos(slug):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams?limit=60"
    out = []
    try:
        data = get_json(url)
        for sp in data.get("sports", []):
            for lg in sp.get("leagues", []):
                for item in lg.get("teams", []):
                    t = item.get("team", {})
                    out.append({
                        "id": str(t.get("id", "")),
                        "display": t.get("displayName", ""),
                        "short": t.get("shortDisplayName", ""),
                        "name": t.get("name", ""),
                        "logo": extraer_logo_team(t),
                    })
    except Exception as e:
        print(f"Aviso logos {slug}: {e}")
    return out

def emparejar_espn(fd_name, lista_espn):
    if not lista_espn:
        return None
    n = norm(fd_name)
    n_alias = ALIASES.get(n, n)

    for e in lista_espn:
        cands = {norm(e["display"]), norm(e["short"]), norm(e["name"])}
        if n in cands or n_alias in cands:
            return e

    tokens = set(n_alias.split())
    best, best_score = None, 0.0
    for e in lista_espn:
        e_norm = norm(e["display"])
        if n_alias in e_norm or e_norm in n_alias:
            return e
        e_tokens = set(e_norm.split())
        inter = len(tokens & e_tokens)
        score = inter / max(1, len(tokens | e_tokens))
        if score > best_score:
            best_score, best = score, e
    if best_score >= 0.45:
        return best

    mapa = {norm(e["display"]): e for e in lista_espn}
    close = difflib.get_close_matches(n_alias, list(mapa.keys()), n=1, cutoff=0.6)
    return mapa[close[0]] if close else None

def emparejar_arbitro(ref_name, ref_bias_dict):
    """Cruza nombres completos de ESPN ('Anthony Taylor') con abreviados ('A Taylor')."""
    if not ref_name or not ref_bias_dict:
        return ""
    if ref_name in ref_bias_dict:
        return ref_name
    nr = norm(ref_name)
    parts = nr.split()
    if not parts:
        return ""
    for k in ref_bias_dict.keys():
        nk = norm(k)
        if nk == nr:
            return k
        kp = nk.split()
        if len(parts) >= 2 and len(kp) >= 2:
            if parts[-1] == kp[-1] and parts[0][0] == kp[0][0]:
                return k
    return ""

def espn_proximos_partidos(slug, id_to_name=None, valid_names=None, dias=14, comp_name="", is_cup=False):
    hoy = datetime.now(timezone.utc)
    limite = hoy + timedelta(days=dias)
    hoy_str = hoy.strftime("%Y-%m-%d")
    lim_str = limite.strftime("%Y-%m-%d")
    meses = sorted({hoy.strftime("%Y%m"), limite.strftime("%Y%m")})

    vistos = set()
    fixtures = []
    for ym in meses:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ym}&limit=200"
        try:
            data = get_json(url)
            for ev in data.get("events", []):
                eid = str(ev.get("id", ""))
                if not eid or eid in vistos:
                    continue
                comp = (ev.get("competitions") or [{}])[0]
                status = comp.get("status") or ev.get("status") or {}
                state = status.get("type", {}).get("state", "")
                ev_date = ev.get("date", "")
                if state != "pre" or not (hoy_str <= ev_date[:10] <= lim_str):
                    continue

                home, away = None, None
                for c in comp.get("competitors", []):
                    tid = str(c.get("team", {}).get("id", ""))
                    tname = c.get("team", {}).get("displayName", "")
                    mapped = id_to_name.get(tid) if id_to_name else tname
                    if not mapped and valid_names and tname in valid_names:
                        mapped = tname
                    if c.get("homeAway") == "home":
                        home = mapped
                    elif c.get("homeAway") == "away":
                        away = mapped

                if valid_names and (home not in valid_names or away not in valid_names):
                    continue

                officials = comp.get("officials") or []
                ref_name = ""
                if officials and isinstance(officials[0], dict):
                    ref_name = officials[0].get("displayName") or officials[0].get("fullName") or ""

                neutral = bool(comp.get("neutralSite", False))
                if home and away and home != away:
                    vistos.add(eid)
                    fixtures.append({
                        "date": ev_date[:16],
                        "home": home,
                        "away": away,
                        "ref": ref_name,
                        "comp": comp_name,
                        "is_cup": is_cup,
                        "neutral": neutral,
                    })
        except Exception as e:
            print(f"Aviso fixture {slug} ({ym}): {e}")

    fixtures.sort(key=lambda x: x["date"])
    return fixtures

def combinar_fixtures_liga_y_copas(info, id_to_name=None, valid_names=None, dias=14):
    """Trae proximos partidos de la liga y suma los cruces entre equipos de Primera en copas/supercopas."""
    todos = espn_proximos_partidos(
        info["espn"], id_to_name=id_to_name, valid_names=valid_names,
        dias=dias, comp_name="", is_cup=False
    )
    vistos = {(f["date"][:10], f["home"], f["away"]) for f in todos}

    for cup_slug, cup_label in info.get("copas", []):
        cup_fx = espn_proximos_partidos(
            cup_slug, id_to_name=id_to_name, valid_names=valid_names,
            dias=dias, comp_name=cup_label, is_cup=True
        )
        for f in cup_fx:
            key = (f["date"][:10], f["home"], f["away"])
            if key not in vistos:
                vistos.add(key)
                todos.append(f)

    todos.sort(key=lambda x: x["date"])
    return todos[:30]

def calcular_ranking_y_tiers(teams_dict):
    tabla = {}
    for team, matches in teams_dict.items():
        pts = gf = ga = 0
        for m in matches:
            g_f = m.get("gf", 0)
            g_a = m.get("ga", 0)
            gf += g_f
            ga += g_a
            if g_f > g_a:
                pts += 3
            elif g_f == g_a:
                pts += 1
        tabla[team] = (pts, gf - ga, gf)

    orden = sorted(tabla.keys(), key=lambda t: tabla[t], reverse=True)
    n = len(orden)
    top_cut = math.ceil(n / 3)
    bot_start = n - math.floor(n / 3) + 1

    ranks, tiers = {}, {}
    for idx, team in enumerate(orden, start=1):
        ranks[team] = idx
        if idx <= top_cut:
            tiers[team] = "top"
        elif idx >= bot_start:
            tiers[team] = "bot"
        else:
            tiers[team] = "mid"
    return ranks, tiers

# ================= EXTRACCION DE PARTIDOS UNICOS =================
def extraer_partidos_unicos(teams_dict):
    partidos = []
    vistos = set()
    for team, mlist in teams_dict.items():
        for m in mlist:
            if m.get("venue") != "H":
                continue
            mid = m.get("id") or f"{m['date']}_{team}_{m['opp']}"
            if mid in vistos:
                continue
            vistos.add(mid)
            p = {
                "id": mid,
                "date": m["date"],
                "days": (datetime.strptime(m["date"], "%Y-%m-%d") - datetime(2020, 1, 1)).days,
                "home": team,
                "away": m["opp"],
                "ref": m.get("ref", ""),
                "goals_h": int(m.get("gf", 0)),
                "goals_a": int(m.get("ga", 0)),
                "corners_h": int(m.get("corners", 0)),
                "corners_a": int(m.get("corners_against", 0)),
                "shots_h": int(m.get("shots", 0)),
                "shots_a": int(m.get("shots_against", 0)),
                "sot_h": int(m.get("sot", 0)),
                "sot_a": int(m.get("sot_against", 0)),
                "saves_h": int(m.get("saves", 0)),
                "saves_a": int(m.get("saves_against", 0)),
                "cards_h": int(m.get("cards", 0)),
                "cards_a": int(m.get("cards_against", 0)),
                "reds_h": int(m.get("reds", 0)),
                "reds_a": int(m.get("reds_against", 0)),
                "fouls_h": int(m.get("fouls", 0)),
                "fouls_a": int(m.get("fouls_against", 0)),
            }
            if "offsides" in m and m["offsides"] is not None:
                p["offsides_h"] = int(m["offsides"])
                p["offsides_a"] = int(m.get("offsides_against", 0))
            partidos.append(p)
    partidos.sort(key=lambda x: (x["date"], x["id"]))
    return partidos

def partidos_a_dataframes(partidos_elo, has_offsides=False):
    """Adapta partidos_elo al formato de DataFrames que usan los modulos contextual_splits."""
    rows = []
    ref_rows = []
    for p in partidos_elo:
        row = {
            "date": p["date"],
            "home_team": p["home"],
            "away_team": p["away"],
            "home_elo": p["elo_h"],
            "away_elo": p["elo_a"],
            "home_corners": p["corners_h"],
            "away_corners": p["corners_a"],
            "home_shots": p["shots_h"],
            "away_shots": p["shots_a"],
            "home_sot": p["sot_h"],
            "away_sot": p["sot_a"],
            "home_saves": p["saves_h"],
            "away_saves": p["saves_a"],
            "home_cards": p["cards_h"],
            "away_cards": p["cards_a"],
            "home_fouls": p["fouls_h"],
            "away_fouls": p["fouls_a"],
        }
        if has_offsides and "offsides_h" in p:
            row["home_offsides"] = p["offsides_h"]
            row["away_offsides"] = p["offsides_a"]
        rows.append(row)

        rf = p.get("ref", "").strip()
        if rf:
            ref_rows.append({
                "referee": rf,
                "total_cards": p["cards_h"] + p["cards_a"],
                "total_fouls": p["fouls_h"] + p["fouls_a"],
            })

    return pd.DataFrame(rows), pd.DataFrame(ref_rows)

# ================= CAPA 1: ELO DINAMICO =================
def calcular_elo_cronologico(partidos, equipos, elo_inicial=None):
    elos = {t: 1500.0 for t in equipos}
    if elo_inicial:
        elos.update(elo_inicial)

    out = []
    for p in partidos:
        h, a = p["home"], p["away"]
        rh = elos.get(h, 1500.0)
        ra = elos.get(a, 1500.0)
        p_copy = dict(p)
        p_copy["elo_h"] = rh
        p_copy["elo_a"] = ra
        out.append(p_copy)

        exp_h = 1.0 / (1.0 + 10.0 ** (-(rh + 65.0 - ra) / 400.0))
        gh, ga = p["goals_h"], p["goals_a"]
        res_h = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        mov = math.log(abs(gh - ga) + 1.7)
        k = 24.0 * mov
        delta = k * (res_h - exp_h)
        elos[h] = rh + delta
        elos[a] = ra - delta

    return out, elos

# ================= CAPA 2: GLM POISSON REGULARIZADO =================
def ajustar_glm_stat(partidos, equipos, stat, xi=XI_MODELO, usar_arbitros=False):
    n_eq = len(equipos)
    t_idx = {t: i for i, t in enumerate(equipos)}

    validos = [p for p in partidos if f"{stat}_h" in p and f"{stat}_a" in p]
    if len(validos) < 12:
        return None

    refs = []
    r_idx = {}
    if usar_arbitros:
        ref_counts = {}
        for p in validos:
            rf = p.get("ref", "").strip()
            if rf:
                ref_counts[rf] = ref_counts.get(rf, 0) + 1
        refs = sorted([r for r, c in ref_counts.items() if c >= 2])
        r_idx = {r: i for i, r in enumerate(refs)}

    n_ref = len(refs)
    max_day = max(p["days"] for p in validos)

    m = len(validos)
    atk_i = np.zeros(2 * m, dtype=np.int32)
    def_i = np.zeros(2 * m, dtype=np.int32)
    ref_i = np.full(2 * m, -1, dtype=np.int32)
    is_h = np.zeros(2 * m, dtype=np.float64)
    d_elo = np.zeros(2 * m, dtype=np.float64)
    y = np.zeros(2 * m, dtype=np.float64)
    w = np.zeros(2 * m, dtype=np.float64)

    for k, p in enumerate(validos):
        wt = math.exp(-xi * (max_day - p["days"]))
        hi = t_idx.get(p["home"], 0)
        ai = t_idx.get(p["away"], 0)
        ri = r_idx.get(p.get("ref", "").strip(), -1) if usar_arbitros else -1
        ediff = (p["elo_h"] - p["elo_a"]) / 400.0

        atk_i[2 * k] = hi
        def_i[2 * k] = ai
        ref_i[2 * k] = ri
        is_h[2 * k] = 1.0
        d_elo[2 * k] = ediff
        y[2 * k] = p[f"{stat}_h"]
        w[2 * k] = wt

        atk_i[2 * k + 1] = ai
        def_i[2 * k + 1] = hi
        ref_i[2 * k + 1] = ri
        is_h[2 * k + 1] = 0.0
        d_elo[2 * k + 1] = -ediff
        y[2 * k + 1] = p[f"{stat}_a"]
        w[2 * k + 1] = wt

    mean_y = float(np.average(y, weights=w))
    if mean_y <= 0.01:
        return None
    w = w / np.mean(w)

    lam_team = max(2.5, mean_y * 1.4)
    lam_elo = 3.0
    lam_ref = max(3.5, mean_y * 2.0)

    n_params = 3 + 2 * n_eq + n_ref
    x0 = np.zeros(n_params, dtype=np.float64)
    x0[0] = math.log(max(0.05, mean_y))

    has_ref_mask = ref_i >= 0
    ref_valid_idx = ref_i[has_ref_mask]

    def loss_and_grad(theta):
        b0 = theta[0]
        h_adv = theta[1]
        e_slp = theta[2]
        atk = theta[3:3 + n_eq]
        df = theta[3 + n_eq:3 + 2 * n_eq]
        rf = theta[3 + 2 * n_eq:] if n_ref > 0 else None

        eta = b0 + h_adv * is_h + e_slp * d_elo + atk[atk_i] + df[def_i]
        if n_ref > 0:
            eta[has_ref_mask] += rf[ref_valid_idx]
        eta = np.clip(eta, -4.5, 4.5)
        mu = np.exp(eta)

        loss = float(np.sum(w * (mu - y * eta)))
        loss += 0.5 * lam_team * (float(np.dot(atk, atk)) + float(np.dot(df, df)))
        loss += 0.5 * lam_elo * (e_slp * e_slp)
        if n_ref > 0:
            loss += 0.5 * lam_ref * float(np.dot(rf, rf))

        r = w * (mu - y)
        grad = np.zeros_like(theta)
        grad[0] = np.sum(r)
        grad[1] = np.dot(r, is_h)
        grad[2] = np.dot(r, d_elo) + lam_elo * e_slp
        grad[3:3 + n_eq] = np.bincount(atk_i, weights=r, minlength=n_eq) + lam_team * atk
        grad[3 + n_eq:3 + 2 * n_eq] = np.bincount(def_i, weights=r, minlength=n_eq) + lam_team * df
        if n_ref > 0:
            grad[3 + 2 * n_eq:] = np.bincount(ref_valid_idx, weights=r[has_ref_mask], minlength=n_ref) + lam_ref * rf
        return loss, grad

    res = minimize(loss_and_grad, x0, method="L-BFGS-B", jac=True, options={"maxiter": 160})
    th = res.x
    b0, h_adv, e_slp = float(th[0]), float(th[1]), float(th[2])
    atk = th[3:3 + n_eq]
    df = th[3 + n_eq:3 + 2 * n_eq]
    rf = th[3 + 2 * n_eq:] if n_ref > 0 else np.array([])

    eta = b0 + h_adv * is_h + e_slp * d_elo + atk[atk_i] + df[def_i]
    if n_ref > 0:
        eta[has_ref_mask] += rf[ref_valid_idx]
    mu = np.exp(np.clip(eta, -4.5, 4.5))

    num_a = float(np.sum(w * ((y - mu) ** 2 - mu)))
    den_a = float(np.sum(w * (mu ** 2)))
    alpha = max(0.0, min(1.5, num_a / den_a)) if den_a > 1e-6 else 0.0

    res_h = (y[0::2] - mu[0::2]) / np.sqrt(np.maximum(mu[0::2], 0.25))
    res_a = (y[1::2] - mu[1::2]) / np.sqrt(np.maximum(mu[1::2], 0.25))
    if len(res_h) >= 10 and np.std(res_h) > 1e-6 and np.std(res_a) > 1e-6:
        rho = float(np.corrcoef(res_h, res_a)[0, 1])
        if math.isnan(rho):
            rho = 0.0
        rho = max(-0.55, min(0.55, rho))
    else:
        rho = 0.0

    modelo = {
        "beta0": round(b0, 5),
        "home_adv": round(h_adv, 5),
        "elo_slope": round(e_slp, 5),
        "alpha": round(alpha, 4),
        "rho": round(rho, 4),
        "atk": {t: round(float(atk[i]), 5) for i, t in enumerate(equipos)},
        "def": {t: round(float(df[i]), 5) for i, t in enumerate(equipos)},
        "ref_bias": {r: round(float(rf[i]), 5) for i, r in enumerate(refs)},
    }

    if stat == "goals":
        mu_h_arr = mu[0::2]
        mu_a_arr = mu[1::2]
        yh_arr = y[0::2].astype(int)
        ya_arr = y[1::2].astype(int)
        w_m = w[0::2]

        def dc_nll(rho_dc):
            tau = np.ones_like(mu_h_arr)
            m00 = (yh_arr == 0) & (ya_arr == 0)
            m01 = (yh_arr == 0) & (ya_arr == 1)
            m10 = (yh_arr == 1) & (ya_arr == 0)
            m11 = (yh_arr == 1) & (ya_arr == 1)
            tau[m00] = 1.0 - mu_h_arr[m00] * mu_a_arr[m00] * rho_dc
            tau[m01] = 1.0 + mu_h_arr[m01] * rho_dc
            tau[m10] = 1.0 + mu_a_arr[m10] * rho_dc
            tau[m11] = 1.0 - rho_dc
            if np.any(tau <= 1e-4):
                return 1e9
            return -float(np.sum(w_m * np.log(tau)))

        opt_dc = minimize_scalar(dc_nll, bounds=(-0.22, 0.22), method="bounded")
        modelo["rho_dc"] = round(float(opt_dc.x), 4)

    return modelo

def estimar_tasas_atajada(partidos, equipos, xi=XI_MODELO):
    if not partidos:
        return 0.68, {t: 0.68 for t in equipos}
    max_day = max(p["days"] for p in partidos)
    tot_sav, tot_sot = 0.0, 0.0
    by_team = {t: [0.0, 0.0] for t in equipos}
    for p in partidos:
        w = math.exp(-xi * (max_day - p["days"]))
        sh, sota = p["saves_h"], p["sot_a"]
        sa, soth = p["saves_a"], p["sot_h"]
        if sota > 0:
            tot_sav += w * min(sh, sota)
            tot_sot += w * sota
            by_team[p["home"]][0] += w * min(sh, sota)
            by_team[p["home"]][1] += w * sota
        if soth > 0:
            tot_sav += w * min(sa, soth)
            tot_sot += w * soth
            by_team[p["away"]][0] += w * min(sa, soth)
            by_team[p["away"]][1] += w * soth

    league_p = (tot_sav / tot_sot) if tot_sot > 0 else 0.68
    league_p = max(0.45, min(0.85, league_p))
    prior_m = 20.0
    rates = {}
    for t in equipos:
        sv, st = by_team[t]
        p_t = (sv + prior_m * league_p) / (st + prior_m)
        rates[t] = round(max(0.45, min(0.88, p_t)), 4)
    return round(league_p, 4), rates

def resumen_arbitros(partidos, cards_model, ref_df=None):
    stats = {}
    for p in partidos:
        rf = p.get("ref", "").strip()
        if not rf:
            continue
        rec = stats.setdefault(rf, {"matches": 0, "y": 0, "r": 0, "f": 0})
        rec["matches"] += 1
        rec["y"] += p["cards_h"] + p["cards_a"]
        rec["r"] += p["reds_h"] + p["reds_a"]
        rec["f"] += p["fouls_h"] + p["fouls_a"]

    biases = (cards_model or {}).get("ref_bias", {})
    use_eb = ref_df is not None and not ref_df.empty and float(ref_df["total_fouls"].sum()) > 0

    out = {}
    for rf, rec in stats.items():
        if rec["matches"] < 2:
            continue
        m = rec["matches"]
        entry = {
            "matches": m,
            "avg_yellows": round(rec["y"] / m, 2),
            "avg_reds": round(rec["r"] / m, 2),
            "avg_fouls": round(rec["f"] / m, 1),
            "bias": round(float(biases.get(rf, 0.0)), 4),
        }
        if use_eb:
            try:
                prof = compute_referee_profile(ref_df, rf)
                entry["shrunk_cards_avg"] = prof.get("shrunk_cards_avg")
                entry["cards_per_foul"] = prof.get("cards_per_foul")
                entry["strictness_index"] = prof.get("strictness_index")
                entry["style_tag"] = prof.get("style_tag", "Promedio de liga")
                entry["dampened_multiplier"] = prof.get("dampened_multiplier")
            except Exception:
                pass
        out[rf] = entry
    return dict(sorted(out.items(), key=lambda kv: kv[1]["avg_yellows"], reverse=True))

# ================= CAPA 3: DIXON-COLES + COPULA MONTE CARLO =================
def predecir_mu(modelo, home, away, elo_h, elo_a, ref="", neutral=False):
    ediff = (elo_h - elo_a) / 400.0
    rb_map = modelo.get("ref_bias", {})
    ref_key = emparejar_arbitro(ref, rb_map) if ref else ""
    rb = rb_map.get(ref_key, 0.0) if ref_key else 0.0

    h_term = 0.5 * modelo["home_adv"] if neutral else modelo["home_adv"]
    a_term = 0.5 * modelo["home_adv"] if neutral else 0.0

    eta_h = (
        modelo["beta0"] + h_term + modelo["elo_slope"] * ediff
        + modelo["atk"].get(home, 0.0) + modelo["def"].get(away, 0.0) + rb
    )
    eta_a = (
        modelo["beta0"] + a_term - modelo["elo_slope"] * ediff
        + modelo["atk"].get(away, 0.0) + modelo["def"].get(home, 0.0) + rb
    )
    return math.exp(max(-4.0, min(4.5, eta_h))), math.exp(max(-4.0, min(4.5, eta_a)))

def dixon_coles_resumen(mu_h, mu_a, rho_dc):
    max_g = 9
    gh = np.arange(max_g)
    ga = np.arange(max_g)
    fact = np.array([math.factorial(i) for i in range(max_g)], dtype=np.float64)
    pmf_h = np.exp(-mu_h) * (mu_h ** gh) / fact
    pmf_a = np.exp(-mu_a) * (mu_a ** ga) / fact
    mat = np.outer(pmf_h, pmf_a)

    mat[0, 0] *= max(0.05, 1.0 - mu_h * mu_a * rho_dc)
    mat[0, 1] *= max(0.05, 1.0 + mu_h * rho_dc)
    mat[1, 0] *= max(0.05, 1.0 + mu_a * rho_dc)
    mat[1, 1] *= max(0.05, 1.0 - rho_dc)
    mat = mat / np.sum(mat)

    p1 = float(np.sum(np.tril(mat, k=-1)))
    px = float(np.sum(np.diag(mat)))
    p2 = float(np.sum(np.triu(mat, k=1)))

    p_o25 = 0.0
    p_btts = 0.0
    scores = []
    for i in range(max_g):
        for j in range(max_g):
            pr = float(mat[i, j])
            if i + j >= 3:
                p_o25 += pr
            if i >= 1 and j >= 1:
                p_btts += pr
            scores.append((pr, f"{i}-{j}"))
    scores.sort(reverse=True)
    top3 = [[sc, round(pr, 4)] for pr, sc in scores[:3]]

    return {
        "mu_h": round(mu_h, 2),
        "mu_a": round(mu_a, 2),
        "mu_t": round(mu_h + mu_a, 2),
        "p1": round(p1, 4),
        "px": round(px, 4),
        "p2": round(p2, 4),
        "p_o25": round(p_o25, 4),
        "p_btts": round(p_btts, 4),
        "top_scores": top3,
    }

def nb_cdf_tabla(mu, alpha, max_k=70):
    if mu <= 1e-4:
        return np.ones(max_k + 1, dtype=np.float64)
    cdf = np.zeros(max_k + 1, dtype=np.float64)
    if alpha < 1e-4:
        pmf = math.exp(-mu)
        acc = pmf
        cdf[0] = acc
        for k in range(1, max_k + 1):
            pmf *= mu / k
            acc += pmf
            cdf[k] = acc
    else:
        r = 1.0 / alpha
        p = r / (r + mu)
        pmf = math.exp(r * math.log(p))
        acc = pmf
        cdf[0] = acc
        for k in range(1, max_k + 1):
            pmf *= ((r + k - 1.0) / k) * (1.0 - p)
            acc += pmf
            cdf[k] = acc
    cdf[-1] = 1.0
    return np.minimum(1.0, cdf)

def extraer_lineas(sim_arr, mu):
    base = max(1, int(round(mu)))
    cand = sorted({max(0.5, base + d - 0.5) for d in (-2, -1, 0, 1, 2, 3)})
    return [[ln, round(float(np.mean(sim_arr > ln)), 4)] for ln in cand]

def simular_stat_copula(mu_h, mu_a, alpha, rho, seed, n_sims=N_SIMS):
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n_sims)
    z2 = rng.standard_normal(n_sims)
    z_a = rho * z1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * z2
    u_h = ndtr(z1)
    u_a = ndtr(z_a)

    max_k = max(40, int(max(mu_h, mu_a) * 4 + 25))
    cdf_h = nb_cdf_tabla(mu_h, alpha, max_k)
    cdf_a = nb_cdf_tabla(mu_a, alpha, max_k)

    sim_h = np.searchsorted(cdf_h, u_h)
    sim_a = np.searchsorted(cdf_a, u_a)
    sim_t = sim_h + sim_a

    return sim_h, sim_a, {
        "mu_h": round(mu_h, 2),
        "mu_a": round(mu_a, 2),
        "mu_t": round(mu_h + mu_a, 2),
        "rho": round(rho, 3),
        "p10_t": int(np.percentile(sim_t, 10)),
        "p90_t": int(np.percentile(sim_t, 90)),
        "lines_h": extraer_lineas(sim_h, mu_h),
        "lines_a": extraer_lineas(sim_a, mu_a),
        "lines_t": extraer_lineas(sim_t, mu_h + mu_a),
    }

def simular_atajadas_condicional(sim_sot_h, sim_sot_a, p_save_h, p_save_a, seed):
    rng = np.random.default_rng(seed)
    sim_sav_h = rng.binomial(sim_sot_a, p_save_h)
    sim_sav_a = rng.binomial(sim_sot_h, p_save_a)
    sim_t = sim_sav_h + sim_sav_a
    mu_h = float(np.mean(sim_sav_h))
    mu_a = float(np.mean(sim_sav_a))
    return sim_sav_h, sim_sav_a, {
        "mu_h": round(mu_h, 2),
        "mu_a": round(mu_a, 2),
        "mu_t": round(mu_h + mu_a, 2),
        "rho": 0.0,
        "p10_t": int(np.percentile(sim_t, 10)),
        "p90_t": int(np.percentile(sim_t, 90)),
        "lines_h": extraer_lineas(sim_sav_h, mu_h),
        "lines_a": extraer_lineas(sim_sav_a, mu_a),
        "lines_t": extraer_lineas(sim_t, mu_h + mu_a),
    }

# ================= CAPA 4: BACKTEST WALK-FORWARD + AUDITORIA =================
def backtest_liga(partidos, equipos, stats_eval):
    if len(partidos) < 32:
        return None
    n_test = min(40, max(10, len(partidos) // 4))
    split = len(partidos) - n_test
    train_raw = partidos[:split]
    test_raw = partidos[split:]

    train_elo, elos = calcular_elo_cronologico(train_raw, equipos)

    modelos = {}
    for st in ["goals"] + stats_eval:
        mod = ajustar_glm_stat(train_elo, equipos, st, xi=XI_MODELO, usar_arbitros=(st == "cards"))
        if mod:
            modelos[st] = mod

    base_avg = {}
    for st in stats_eval:
        vals_t = {t: [] for t in equipos}
        all_v = []
        for p in train_raw:
            if f"{st}_h" in p:
                vals_t[p["home"]].append(p[f"{st}_h"])
                vals_t[p["away"]].append(p[f"{st}_a"])
                all_v.extend([p[f"{st}_h"], p[f"{st}_a"]])
        lg_m = float(np.mean(all_v)) if all_v else 1.0
        base_avg[st] = {t: (float(np.mean(v)) if v else lg_m) for t, v in vals_t.items()}

    err_mod = {st: [] for st in stats_eval}
    err_base = {st: [] for st in stats_eval}
    mu_team_eval = {st: [] for st in stats_eval}
    y_team_eval = {st: [] for st in stats_eval}

    brier_1x2 = []
    brier_base = []
    o25_ok = []
    p_o25_list = []
    y_o25_list = []

    for p in test_raw:
        h, a = p["home"], p["away"]
        rh = elos.get(h, 1500.0)
        ra = elos.get(a, 1500.0)

        if "goals" in modelos:
            mu_h, mu_a = predecir_mu(modelos["goals"], h, a, rh, ra)
            dc = dixon_coles_resumen(mu_h, mu_a, modelos["goals"].get("rho_dc", 0.0))
            gh, ga = p["goals_h"], p["goals_a"]
            y1 = 1.0 if gh > ga else 0.0
            yx = 1.0 if gh == ga else 0.0
            y2 = 1.0 if gh < ga else 0.0
            brier_1x2.append((dc["p1"] - y1) ** 2 + (dc["px"] - yx) ** 2 + (dc["p2"] - y2) ** 2)
            brier_base.append((0.45 - y1) ** 2 + (0.27 - yx) ** 2 + (0.28 - y2) ** 2)
            is_o25 = 1.0 if (gh + ga) >= 3 else 0.0
            o25_ok.append(1.0 if (dc["p_o25"] >= 0.5) == bool(is_o25) else 0.0)
            p_o25_list.append(dc["p_o25"])
            y_o25_list.append(is_o25)

        for st in stats_eval:
            if st not in modelos or f"{st}_h" not in p:
                continue
            rf = p.get("ref", "") if st == "cards" else ""
            mu_h, mu_a = predecir_mu(modelos[st], h, a, rh, ra, ref=rf)
            real_tot = p[f"{st}_h"] + p[f"{st}_a"]
            pred_tot = mu_h + mu_a
            naive_tot = base_avg[st].get(h, 1.0) + base_avg[st].get(a, 1.0)
            err_mod[st].append(abs(pred_tot - real_tot))
            err_base[st].append(abs(naive_tot - real_tot))
            mu_team_eval[st].extend([mu_h, mu_a])
            y_team_eval[st].extend([p[f"{st}_h"], p[f"{st}_a"]])

        exp_h = 1.0 / (1.0 + 10.0 ** (-(rh + 65.0 - ra) / 400.0))
        res_h = 1.0 if p["goals_h"] > p["goals_a"] else (0.5 if p["goals_h"] == p["goals_a"] else 0.0)
        delta = 24.0 * math.log(abs(p["goals_h"] - p["goals_a"]) + 1.7) * (res_h - exp_h)
        elos[h] = rh + delta
        elos[a] = ra - delta

    res_stats = {}
    for st in stats_eval:
        if err_mod[st]:
            m_mae = float(np.mean(err_mod[st]))
            b_mae = float(np.mean(err_base[st]))
            impr = ((b_mae - m_mae) / b_mae * 100.0) if b_mae > 0 else 0.0
            entry = {
                "mae_model": round(m_mae, 2),
                "mae_base": round(b_mae, 2),
                "improve_pct": round(impr, 1),
            }
            if st in modelos and len(mu_team_eval[st]) >= 12:
                try:
                    entry["dispersion_audit"] = audit_negbin_dispersion(
                        np.array(mu_team_eval[st]),
                        np.array(y_team_eval[st]),
                        modelos[st]["alpha"],
                    )
                except Exception:
                    pass
            res_stats[st] = entry

    o25_cal = None
    if len(y_o25_list) >= 12 and 0 < sum(y_o25_list) < len(y_o25_list):
        try:
            o25_cal = calibration_audit(np.array(p_o25_list), np.array(y_o25_list), n_bins=5)
        except Exception:
            o25_cal = None

    return {
        "n_test": len(test_raw),
        "brier_1x2": round(float(np.mean(brier_1x2)), 3) if brier_1x2 else None,
        "brier_base": round(float(np.mean(brier_base)), 3) if brier_base else None,
        "o25_acc": round(float(np.mean(o25_ok)) * 100.0, 1) if o25_ok else None,
        "o25_calibration": o25_cal,
        "stats": res_stats,
    }

# ================= MOTOR PREDICTIVO POR LIGA (+ COPAS) =================
def construir_motor_predictivo(teams_dict, fixtures, has_offsides=False):
    equipos = sorted(teams_dict.keys())
    partidos_raw = extraer_partidos_unicos(teams_dict)
    partidos_elo, elos_act = calcular_elo_cronologico(partidos_raw, equipos)
    matches_df, ref_df = partidos_a_dataframes(partidos_elo, has_offsides=has_offsides)

    stats_glm = ["corners", "shots", "sot", "cards", "fouls"]
    split_stats = ["corners", "sot", "saves", "cards"]
    if has_offsides:
        stats_glm.append("offsides")
        split_stats.append("offsides")

    modelos = {}
    for st in ["goals"] + stats_glm:
        mod = ajustar_glm_stat(partidos_elo, equipos, st, xi=XI_MODELO, usar_arbitros=(st == "cards"))
        if mod:
            modelos[st] = mod

    lg_save_p, save_rates = estimar_tasas_atajada(partidos_elo, equipos)
    referees = resumen_arbitros(partidos_elo, modelos.get("cards"), ref_df=ref_df)

    predictions = []
    for fx in fixtures:
        h, a = fx["home"], fx["away"]
        if h not in elos_act or a not in elos_act:
            continue
        eh, ea = elos_act[h], elos_act[a]
        ref_raw = fx.get("ref", "")
        ref_matched = emparejar_arbitro(ref_raw, (modelos.get("cards") or {}).get("ref_bias", {})) or ref_raw
        is_neutral = bool(fx.get("neutral", False))

        pred = {
            "date": fx["date"],
            "home": h,
            "away": a,
            "ref": ref_matched,
            "comp": fx.get("comp", ""),
            "is_cup": bool(fx.get("is_cup", False)),
            "neutral": is_neutral,
            "elo_h": round(eh, 0),
            "elo_a": round(ea, 0),
            "stats": {},
        }

        if "goals" in modelos:
            mu_gh, mu_ga = predecir_mu(modelos["goals"], h, a, eh, ea, neutral=is_neutral)
            pred["goals"] = dixon_coles_resumen(mu_gh, mu_ga, modelos["goals"].get("rho_dc", 0.0))

        sim_sot_h = sim_sot_a = None
        for st in stats_glm:
            mod = modelos.get(st)
            if not mod:
                continue
            rf = ref_matched if st == "cards" else ""
            mu_h, mu_a = predecir_mu(mod, h, a, eh, ea, ref=rf, neutral=is_neutral)
            seed = zlib.crc32(f"{fx['date']}_{h}_{a}_{fx.get('comp','')}_{st}".encode()) & 0xFFFFFFFF
            sh, sa, resumen = simular_stat_copula(mu_h, mu_a, mod["alpha"], mod["rho"], seed)
            pred["stats"][st] = resumen
            if st == "sot":
                sim_sot_h, sim_sot_a = sh, sa

        if sim_sot_h is not None and sim_sot_a is not None:
            seed_sv = zlib.crc32(f"{fx['date']}_{h}_{a}_{fx.get('comp','')}_saves".encode()) & 0xFFFFFFFF
            sim_sav_h, sim_sav_a, saves_res = simular_atajadas_condicional(
                sim_sot_h, sim_sot_a,
                save_rates.get(h, lg_save_p),
                save_rates.get(a, lg_save_p),
                seed_sv,
            )
            pred["stats"]["saves"] = saves_res

            # Combinadas correlacionadas reales (SOT + Atajadas del arquero rival)
            try:
                sim_df = pd.DataFrame({
                    "home_sot": sim_sot_h,
                    "away_sot": sim_sot_a,
                    "home_saves": sim_sav_h,
                    "away_saves": sim_sav_a,
                })
                l_hsot = max(1.5, round(pred["stats"]["sot"]["mu_h"]) - 0.5)
                l_asav = max(1.5, round(saves_res["mu_a"]) - 0.5)
                l_asot = max(1.5, round(pred["stats"]["sot"]["mu_a"]) - 0.5)
                l_hsav = max(1.5, round(saves_res["mu_h"]) - 0.5)

                pred["sgp_angles"] = [
                    price_correlated_parlay(sim_df, [
                        ParlayLeg(f"{h} SOT +{l_hsot}", "home_sot", ">", l_hsot),
                        ParlayLeg(f"Arq. {a} Atajadas +{l_asav}", "away_saves", ">", l_asav),
                    ]),
                    price_correlated_parlay(sim_df, [
                        ParlayLeg(f"{a} SOT +{l_asot}", "away_sot", ">", l_asot),
                        ParlayLeg(f"Arq. {h} Atajadas +{l_hsav}", "home_saves", ">", l_hsav),
                    ]),
                ]
            except Exception:
                pass

        # Splits historicos por banda de Elo comparable (O'Haire)
        if not matches_df.empty:
            try:
                pred["elo_splits"] = {
                    "home": elo_band_split(matches_df, h, ea, True, split_stats),
                    "away": elo_band_split(matches_df, a, eh, False, split_stats),
                }
            except Exception:
                pass

        predictions.append(pred)

    backtest = backtest_liga(partidos_raw, equipos, stats_glm)

    return {
        "elo": {t: round(v, 1) for t, v in elos_act.items()},
        "save_rates": save_rates,
        "league_save_rate": lg_save_p,
        "referees": referees,
        "model": modelos,
        "predictions": predictions,
        "backtest": backtest,
    }

# ================= EUROPA (FOOTBALL-DATA + ESPN + COPAS) =================
def procesar_europa(info):
    url = f"https://www.football-data.co.uk/mmz4281/{TEMPORADA}/{info['codigo']}.csv"
    df = pd.read_csv(url)
    df = df.dropna(subset=[c for c in COLS_FD_CORE if c in df.columns])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")

    equipos = {}
    for _, row in df.iterrows():
        fecha = row["Date"].strftime("%Y-%m-%d")
        local, visita = row["HomeTeam"], row["AwayTeam"]
        fthg, ftag = int(row["FTHG"]), int(row["FTAG"])
        ataj_loc = max(0, int(row["AST"]) - ftag)
        ataj_vis = max(0, int(row["HST"]) - fthg)
        hf = int(row["HF"]) if "HF" in df.columns and pd.notna(row["HF"]) else 0
        af = int(row["AF"]) if "AF" in df.columns and pd.notna(row["AF"]) else 0
        hr = int(row["HR"]) if "HR" in df.columns and pd.notna(row["HR"]) else 0
        ar = int(row["AR"]) if "AR" in df.columns and pd.notna(row["AR"]) else 0
        ref = str(row["Referee"]).strip() if "Referee" in df.columns and pd.notna(row["Referee"]) else ""
        mid = f"{fecha}_{local}_{visita}"

        equipos.setdefault(local, []).append({
            "id": mid, "date": fecha, "opp": visita, "venue": "H", "ref": ref,
            "gf": fthg, "ga": ftag,
            "corners": int(row["HC"]), "corners_against": int(row["AC"]),
            "shots": int(row["HS"]),   "shots_against": int(row["AS"]),
            "sot": int(row["HST"]),    "sot_against": int(row["AST"]),
            "saves": ataj_loc,         "saves_against": ataj_vis,
            "cards": int(row["HY"]),   "cards_against": int(row["AY"]),
            "reds": hr,                "reds_against": ar,
            "fouls": hf,               "fouls_against": af,
        })
        equipos.setdefault(visita, []).append({
            "id": mid, "date": fecha, "opp": local, "venue": "A", "ref": ref,
            "gf": ftag, "ga": fthg,
            "corners": int(row["AC"]), "corners_against": int(row["HC"]),
            "shots": int(row["AS"]),   "shots_against": int(row["HS"]),
            "sot": int(row["AST"]),    "sot_against": int(row["HST"]),
            "saves": ataj_vis,         "saves_against": ataj_loc,
            "cards": int(row["AY"]),   "cards_against": int(row["HY"]),
            "reds": ar,                "reds_against": hr,
            "fouls": af,               "fouls_against": hf,
        })

    equipos = dict(sorted(equipos.items()))

    lista_espn = espn_equipos(info["espn"])
    logos, id_to_fd = {}, {}
    for fd_team in equipos.keys():
        match = emparejar_espn(fd_team, lista_espn)
        if match:
            if match["logo"]:
                logos[fd_team] = match["logo"]
            id_to_fd[match["id"]] = fd_team

    fixtures = combinar_fixtures_liga_y_copas(
        info, id_to_name=id_to_fd, valid_names=set(equipos.keys()), dias=14
    )
    ranks, tiers = calcular_ranking_y_tiers(equipos)
    motor = construir_motor_predictivo(equipos, fixtures, has_offsides=False)

    return {
        "name": info["nombre"],
        "region": info["region"],
        "has_offsides": False,
        "logos": logos,
        "ranks": ranks,
        "tiers": tiers,
        "fixtures": fixtures,
        "teams": equipos,
        **motor,
    }

# ================= LATAM (ESPN + CACHE INCREMENTAL + COPAS) =================
def _stat_int(stats_map, keys, default=None):
    for k in keys:
        if k in stats_map:
            try:
                val = str(stats_map[k]).replace("%", "").strip()
                return int(float(val))
            except Exception:
                pass
    return default

def _bajar_resumen_espn(slug, event_id):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event_id}"
    try:
        data = get_json(url, timeout=12)
        comp = (data.get("header", {}).get("competitions") or [{}])[0]
        fecha = comp.get("date", "")[:10]
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            return None

        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            return None

        h_id = str(home_c["team"]["id"])
        a_id = str(away_c["team"]["id"])
        h_name = home_c["team"]["displayName"]
        a_name = away_c["team"]["displayName"]
        h_logo = extraer_logo_team(home_c["team"])
        a_logo = extraer_logo_team(away_c["team"])
        h_goals = int(float(home_c.get("score", 0) or 0))
        a_goals = int(float(away_c.get("score", 0) or 0))

        officials = data.get("gameInfo", {}).get("officials") or []
        ref_name = ""
        if officials and isinstance(officials[0], dict):
            ref_name = officials[0].get("displayName") or officials[0].get("fullName") or ""

        box_teams = data.get("boxscore", {}).get("teams", [])
        stats_by_id = {}
        for bt in box_teams:
            tid = str(bt.get("team", {}).get("id", ""))
            smap = {s.get("name"): s.get("displayValue") for s in bt.get("statistics", [])}
            stats_by_id[tid] = smap

        hs = stats_by_id.get(h_id, {})
        as_ = stats_by_id.get(a_id, {})

        hc = _stat_int(hs, ["wonCorners", "corners"])
        ac = _stat_int(as_, ["wonCorners", "corners"])
        hsh = _stat_int(hs, ["totalShots", "shotsTotal"])
        ash = _stat_int(as_, ["totalShots", "shotsTotal"])
        if hc is None and hsh is None:
            return None

        hc, ac = hc or 0, ac or 0
        hsh, ash = hsh or 0, ash or 0
        hsot = _stat_int(hs, ["shotsOnTarget", "onTargetShots"], 0)
        asot = _stat_int(as_, ["shotsOnTarget", "onTargetShots"], 0)
        hy = _stat_int(hs, ["yellowCards"], 0)
        ay = _stat_int(as_, ["yellowCards"], 0)
        hr = _stat_int(hs, ["redCards"], 0)
        ar = _stat_int(as_, ["redCards"], 0)
        hf = _stat_int(hs, ["foulsCommitted", "fouls"], 0)
        af = _stat_int(as_, ["foulsCommitted", "fouls"], 0)
        hoff = _stat_int(hs, ["offsides"], 0)
        aoff = _stat_int(as_, ["offsides"], 0)

        hsav = _stat_int(hs, ["saves", "goalkeeperSaves"])
        asav = _stat_int(as_, ["saves", "goalkeeperSaves"])
        if hsav is None:
            hsav = max(0, asot - a_goals)
        if asav is None:
            asav = max(0, hsot - h_goals)

        return (
            h_name,
            h_logo,
            {
                "id": str(event_id), "date": fecha, "opp": a_name, "venue": "H", "ref": ref_name,
                "gf": h_goals, "ga": a_goals,
                "corners": hc, "corners_against": ac,
                "shots": hsh, "shots_against": ash,
                "sot": hsot, "sot_against": asot,
                "saves": hsav, "saves_against": asav,
                "cards": hy, "cards_against": ay,
                "reds": hr, "reds_against": ar,
                "fouls": hf, "fouls_against": af,
                "offsides": hoff, "offsides_against": aoff,
            },
            a_name,
            a_logo,
            {
                "id": str(event_id), "date": fecha, "opp": h_name, "venue": "A", "ref": ref_name,
                "gf": a_goals, "ga": h_goals,
                "corners": ac, "corners_against": hc,
                "shots": ash, "shots_against": hsh,
                "sot": asot, "sot_against": hsot,
                "saves": asav, "saves_against": hsav,
                "cards": ay, "cards_against": hy,
                "reds": ar, "reds_against": hr,
                "fouls": af, "fouls_against": hf,
                "offsides": aoff, "offsides_against": hoff,
            },
        )
    except Exception:
        return None

def procesar_latam(clave, info, cache_anterior):
    slug = info["espn"]
    prev_lg = cache_anterior.get("leagues", {}).get(clave, {})
    prev_teams = prev_lg.get("teams", {})
    logos = dict(prev_lg.get("logos", {}))

    equipos = {}
    conocidos = set()
    for tname, mlist in prev_teams.items():
        valid_cached = [m for m in mlist if "fouls" in m and "offsides" in m]
        if valid_cached:
            equipos[tname] = list(valid_cached)
            for m in valid_cached:
                if m.get("id"):
                    conocidos.add(str(m["id"]))

    nuevos_ids = []
    vistos = set()
    for ym in meses_ultimos(6):
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ym}&limit=200"
        try:
            data = get_json(url, timeout=14)
            for ev in data.get("events", []):
                eid = str(ev.get("id", ""))
                comp = (ev.get("competitions") or [{}])[0]
                status = comp.get("status") or ev.get("status") or {}
                completed = status.get("type", {}).get("completed", False)
                if completed and eid and eid not in conocidos and eid not in vistos:
                    vistos.add(eid)
                    nuevos_ids.append(eid)
        except Exception as e:
            print(f"Aviso mes {slug} ({ym}): {e}")

    print(f"{info['nombre']}: {len(nuevos_ids)} partidos nuevos para bajar")

    if nuevos_ids:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_bajar_resumen_espn, slug, eid) for eid in nuevos_ids]
            for fut in as_completed(futs):
                res = fut.result()
                if not res:
                    continue
                h_name, h_logo, h_rec, a_name, a_logo, a_rec = res
                equipos.setdefault(h_name, []).append(h_rec)
                equipos.setdefault(a_name, []).append(a_rec)
                if h_logo:
                    logos[h_name] = h_logo
                if a_logo:
                    logos[a_name] = a_logo

    equipos_limpios = {}
    for tname, mlist in equipos.items():
        por_id = {m["id"]: m for m in mlist if m.get("id")}
        ordenados = sorted(por_id.values(), key=lambda x: x["date"])[-38:]
        if ordenados:
            equipos_limpios[tname] = ordenados
    equipos_limpios = dict(sorted(equipos_limpios.items()))

    lista_espn = espn_equipos(slug)
    id_to_latam = {}
    for e in lista_espn:
        if e["display"] and e["logo"]:
            logos[e["display"]] = e["logo"]
        if e["id"] and e["display"] in equipos_limpios:
            id_to_latam[e["id"]] = e["display"]

    fixtures = combinar_fixtures_liga_y_copas(
        info, id_to_name=id_to_latam, valid_names=set(equipos_limpios.keys()), dias=14
    )
    ranks, tiers = calcular_ranking_y_tiers(equipos_limpios)
    motor = construir_motor_predictivo(equipos_limpios, fixtures, has_offsides=True)

    return {
        "name": info["nombre"],
        "region": info["region"],
        "has_offsides": True,
        "logos": logos,
        "ranks": ranks,
        "tiers": tiers,
        "fixtures": fixtures,
        "teams": equipos_limpios,
        **motor,
    }

def main():
    cache_prev = cargar_cache_anterior()
    salida = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "season": TEMPORADA,
        "model_version": "V4.2-Elo-RidgeGLM-CopulaMC-Pro",
        "leagues": {}
    }

    for clave, info in EUROPA.items():
        try:
            salida["leagues"][clave] = procesar_europa(info)
            lg = salida["leagues"][clave]
            cups_cnt = sum(1 for p in lg["predictions"] if p.get("is_cup"))
            print(f"OK Europa: {lg['name']} ({len(lg['teams'])} eq, {len(lg['predictions'])} pred [{cups_cnt} copa], {len(lg['referees'])} arb)")
        except Exception as e:
            print(f"Error Europa {info['nombre']}: {e}")
            if clave in cache_prev.get("leagues", {}):
                salida["leagues"][clave] = cache_prev["leagues"][clave]

    for clave, info in LATAM.items():
        try:
            salida["leagues"][clave] = procesar_latam(clave, info, cache_prev)
            lg = salida["leagues"][clave]
            cups_cnt = sum(1 for p in lg["predictions"] if p.get("is_cup"))
            print(f"OK Latam: {lg['name']} ({len(lg['teams'])} eq, {len(lg['predictions'])} pred [{cups_cnt} copa], {len(lg['referees'])} arb)")
        except Exception as e:
            print(f"Error Latam {info['nombre']}: {e}")
            if clave in cache_prev.get("leagues", {}):
                salida["leagues"][clave] = cache_prev["leagues"][clave]

    with open("datos.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, separators=(",", ":"))

if __name__ == "__main__":
    main()
