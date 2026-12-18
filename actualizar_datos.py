import difflib
import json
import math
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

TEMPORADA = "2627"

# Sin User-Agent custom: ESPN devuelve 403 a strings custom/browser y 200 al default de requests
SESSION = requests.Session()

EUROPA = {
    "premier":    {"nombre": "Premier League", "codigo": "E0",  "espn": "eng.1", "region": "europa"},
    "laliga":     {"nombre": "La Liga",        "codigo": "SP1", "espn": "esp.1", "region": "europa"},
    "serie_a":    {"nombre": "Serie A",        "codigo": "I1",  "espn": "ita.1", "region": "europa"},
    "bundesliga": {"nombre": "Bundesliga",     "codigo": "D1",  "espn": "ger.1", "region": "europa"},
    "ligue_1":    {"nombre": "Ligue 1",        "codigo": "F1",  "espn": "fra.1", "region": "europa"},
}

LATAM = {
    "argentina": {"nombre": "Liga Argentina", "espn": "arg.1", "region": "latam"},
    "brasil":    {"nombre": "Brasileirão",    "espn": "bra.1", "region": "latam"},
}

COLS_FD = [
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

def espn_proximos_partidos(slug, id_to_name=None, dias=14):
    """Consulta mes actual (y siguiente si cruza de mes) usando dates=YYYYMM."""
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
                    if c.get("homeAway") == "home":
                        home = mapped
                    elif c.get("homeAway") == "away":
                        away = mapped
                if home and away:
                    vistos.add(eid)
                    fixtures.append({
                        "date": ev_date[:16],
                        "home": home,
                        "away": away,
                    })
        except Exception as e:
            print(f"Aviso fixture {slug} ({ym}): {e}")

    fixtures.sort(key=lambda x: x["date"])
    return fixtures[:20]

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

# ================= EUROPA (FOOTBALL-DATA + ESPN) =================
def procesar_europa(info):
    url = f"https://www.football-data.co.uk/mmz4281/{TEMPORADA}/{info['codigo']}.csv"
    df = pd.read_csv(url)
    df = df[[c for c in COLS_FD if c in df.columns]].dropna()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")

    equipos = {}
    for idx, row in df.iterrows():
        fecha = row["Date"].strftime("%Y-%m-%d")
        local, visita = row["HomeTeam"], row["AwayTeam"]
        fthg, ftag = int(row["FTHG"]), int(row["FTAG"])
        ataj_loc = max(0, int(row["AST"]) - ftag)
        ataj_vis = max(0, int(row["HST"]) - fthg)
        mid = f"{fecha}_{local}_{visita}"

        equipos.setdefault(local, []).append({
            "id": mid, "date": fecha, "opp": visita, "venue": "H",
            "gf": fthg, "ga": ftag,
            "corners": int(row["HC"]),      "corners_against": int(row["AC"]),
            "shots": int(row["HS"]),        "shots_against": int(row["AS"]),
            "sot": int(row["HST"]),         "sot_against": int(row["AST"]),
            "saves": ataj_loc,              "saves_against": ataj_vis,
            "cards": int(row["HY"]),        "cards_against": int(row["AY"]),
        })
        equipos.setdefault(visita, []).append({
            "id": mid, "date": fecha, "opp": local, "venue": "A",
            "gf": ftag, "ga": fthg,
            "corners": int(row["AC"]),      "corners_against": int(row["HC"]),
            "shots": int(row["AS"]),        "shots_against": int(row["HS"]),
            "sot": int(row["AST"]),         "sot_against": int(row["HST"]),
            "saves": ataj_vis,              "saves_against": ataj_loc,
            "cards": int(row["AY"]),        "cards_against": int(row["HY"]),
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

    fixtures = espn_proximos_partidos(info["espn"], id_to_name=id_to_fd, dias=14)
    ranks, tiers = calcular_ranking_y_tiers(equipos)

    return {
        "name": info["nombre"],
        "region": info["region"],
        "logos": logos,
        "ranks": ranks,
        "tiers": tiers,
        "fixtures": fixtures,
        "teams": equipos,
    }

# ================= LATAM (ESPN + CACHE INCREMENTAL) =================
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
                "id": str(event_id), "date": fecha, "opp": a_name, "venue": "H",
                "gf": h_goals, "ga": a_goals,
                "corners": hc, "corners_against": ac,
                "shots": hsh, "shots_against": ash,
                "sot": hsot, "sot_against": asot,
                "saves": hsav, "saves_against": asav,
                "cards": hy, "cards_against": ay,
            },
            a_name,
            a_logo,
            {
                "id": str(event_id), "date": fecha, "opp": h_name, "venue": "A",
                "gf": a_goals, "ga": h_goals,
                "corners": ac, "corners_against": hc,
                "shots": ash, "shots_against": hsh,
                "sot": asot, "sot_against": hsot,
                "saves": asav, "saves_against": hsav,
                "cards": ay, "cards_against": hy,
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
        equipos[tname] = list(mlist)
        for m in mlist:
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
    for e in lista_espn:
        if e["display"] and e["logo"]:
            logos[e["display"]] = e["logo"]

    fixtures = espn_proximos_partidos(slug, id_to_name=None, dias=14)
    fixtures = [f for f in fixtures if f["home"] in equipos_limpios and f["away"] in equipos_limpios]
    ranks, tiers = calcular_ranking_y_tiers(equipos_limpios)

    return {
        "name": info["nombre"],
        "region": info["region"],
        "logos": logos,
        "ranks": ranks,
        "tiers": tiers,
        "fixtures": fixtures,
        "teams": equipos_limpios,
    }

def main():
    cache_prev = cargar_cache_anterior()
    salida = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "season": TEMPORADA,
        "leagues": {}
    }

    for clave, info in EUROPA.items():
        try:
            salida["leagues"][clave] = procesar_europa(info)
            lg = salida["leagues"][clave]
            print(f"OK Europa: {lg['name']} ({len(lg['teams'])} eq, {len(lg['logos'])} escudos, {len(lg['fixtures'])} fixtures)")
        except Exception as e:
            print(f"Error Europa {info['nombre']}: {e}")
            if clave in cache_prev.get("leagues", {}):
                salida["leagues"][clave] = cache_prev["leagues"][clave]

    for clave, info in LATAM.items():
        try:
            salida["leagues"][clave] = procesar_latam(clave, info, cache_prev)
            lg = salida["leagues"][clave]
            print(f"OK Latam: {lg['name']} ({len(lg['teams'])} eq, {len(lg['logos'])} escudos, {len(lg['fixtures'])} fixtures)")
        except Exception as e:
            print(f"Error Latam {info['nombre']}: {e}")
            if clave in cache_prev.get("leagues", {}):
                salida["leagues"][clave] = cache_prev["leagues"][clave]

    with open("datos.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, separators=(",", ":"))

if __name__ == "__main__":
    main()
