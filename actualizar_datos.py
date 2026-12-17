import json
from datetime import datetime, timezone
import pandas as pd

# Temporada actual 2026/27 en football-data.co.uk
TEMPORADA = "2627"

LIGAS = {
    "premier":    {"nombre": "Premier League", "codigo": "E0"},
    "laliga":     {"nombre": "La Liga",        "codigo": "SP1"},
    "serie_a":    {"nombre": "Serie A",        "codigo": "I1"},
    "bundesliga": {"nombre": "Bundesliga",     "codigo": "D1"},
    "ligue_1":    {"nombre": "Ligue 1",        "codigo": "F1"},
}

COLS_REQUERIDAS = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "HC", "AC", "HS", "AS", "HST", "AST", "HY", "AY"
]

def procesar_liga(codigo):
    url = f"https://www.football-data.co.uk/mmz4281/{TEMPORADA}/{codigo}.csv"
    df = pd.read_csv(url)

    # Nos quedamos solo con partidos completos que traigan todas las stats
    df = df[[c for c in COLS_REQUERIDAS if c in df.columns]].dropna()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")

    equipos = {}

    for _, row in df.iterrows():
        fecha = row["Date"].strftime("%Y-%m-%d")
        local, visita = row["HomeTeam"], row["AwayTeam"]

        # Atajadas estimadas = remates al arco del rival menos goles recibidos
        atajadas_local = max(0, int(row["AST"]) - int(row["FTAG"]))
        atajadas_visita = max(0, int(row["HST"]) - int(row["FTHG"]))

        # Registro visto desde el equipo LOCAL
        equipos.setdefault(local, []).append({
            "date": fecha,
            "opp": visita,
            "venue": "H",
            "corners": int(row["HC"]),      "corners_against": int(row["AC"]),
            "shots": int(row["HS"]),        "shots_against": int(row["AS"]),
            "sot": int(row["HST"]),         "sot_against": int(row["AST"]),
            "saves": atajadas_local,        "saves_against": atajadas_visita,
            "cards": int(row["HY"]),        "cards_against": int(row["AY"]),
        })

        # Registro visto desde el equipo VISITANTE
        equipos.setdefault(visita, []).append({
            "date": fecha,
            "opp": local,
            "venue": "A",
            "corners": int(row["AC"]),      "corners_against": int(row["HC"]),
            "shots": int(row["AS"]),        "shots_against": int(row["HS"]),
            "sot": int(row["AST"]),         "sot_against": int(row["HST"]),
            "saves": atajadas_visita,       "saves_against": atajadas_local,
            "cards": int(row["AY"]),        "cards_against": int(row["HY"]),
        })

    # Ordenamos los nombres alfabeticamente para que el menu quede prolijo
    return dict(sorted(equipos.items()))

def main():
    salida = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "season": TEMPORADA,
        "leagues": {}
    }

    for clave, info in LIGAS.items():
        try:
            salida["leagues"][clave] = {
                "name": info["nombre"],
                "teams": procesar_liga(info["codigo"])
            }
            print(f"OK: {info['nombre']} ({len(salida['leagues'][clave]['teams'])} equipos)")
        except Exception as e:
            print(f"Error en {info['nombre']}: {e}")

    with open("datos.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, separators=(",", ":"))

if __name__ == "__main__":
    main()
