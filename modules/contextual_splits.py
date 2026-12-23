import numpy as np
import pandas as pd


def elo_band_split(
    matches_df: pd.DataFrame,
    team_name: str,
    target_opp_elo: float,
    is_home: bool,
    stat_cols: list[str],
    elo_band: float = 90.0,
    min_samples: int = 4,
    decay_half_life: float | None = 12.0,
) -> dict:
    """
    Calcula promedios del equipo solo contra rivales de un Elo comparable al de hoy,
    respetando la condición de Local/Visitante.

    Espera matches_df ordenado cronológicamente con columnas:
    ['date', 'home_team', 'away_team', 'home_elo', 'away_elo',
     'home_<stat>', 'away_<stat>', ...]
    """
    if is_home:
        team_games = matches_df[matches_df["home_team"] == team_name].copy()
        team_games["opp_elo"] = team_games["away_elo"]
        prefix, opp_prefix = "home_", "away_"
    else:
        team_games = matches_df[matches_df["away_team"] == team_name].copy()
        team_games["opp_elo"] = team_games["home_elo"]
        prefix, opp_prefix = "away_", "home_"

    if team_games.empty:
        return {"n_matches": 0, "filter_mode": "no_data", "stats": {}}

    # 1) Intento principal: rivales dentro de +- elo_band puntos del rival actual
    filtered = team_games[(team_games["opp_elo"] - target_opp_elo).abs() <= elo_band]
    mode = f"elo_band_+-{int(elo_band)}"

    # 2) Fallback: si hay pocos partidos, usar el tercil de Elo correspondiente
    if len(filtered) < min_samples:
        q33, q66 = matches_df[["home_elo", "away_elo"]].stack().quantile([0.33, 0.66])
        if target_opp_elo >= q66:
            filtered = team_games[team_games["opp_elo"] >= q66]
            mode = "tier_top_third"
        elif target_opp_elo <= q33:
            filtered = team_games[team_games["opp_elo"] <= q33]
            mode = "tier_bottom_third"
        else:
            filtered = team_games[(team_games["opp_elo"] > q33) & (team_games["opp_elo"] < q66)]
            mode = "tier_mid_third"

    # 3) Fallback final: todos los partidos en esa condición de localía
    if len(filtered) < 2:
        filtered = team_games
        mode = "all_venue_fallback"

    # Pesos por recencia exponencial (opcional)
    n = len(filtered)
    if decay_half_life and n > 1:
        ages = np.arange(n - 1, -1, -1, dtype=float)
        weights = 0.5 ** (ages / decay_half_life)
        weights /= weights.sum()
    else:
        weights = np.full(n, 1.0 / n)

    stats_out = {}
    for s in stat_cols:
        col_for = f"{prefix}{s}"
        col_against = f"{opp_prefix}{s}"
        entry = {}
        if col_for in filtered.columns:
            entry["for_avg"] = round(float(np.sum(filtered[col_for].to_numpy() * weights)), 2)
        if col_against in filtered.columns:
            entry["against_avg"] = round(float(np.sum(filtered[col_against].to_numpy() * weights)), 2)
        if entry:
            stats_out[s] = entry

    return {
        "team": team_name,
        "venue": "home" if is_home else "away",
        "target_opp_elo": round(target_opp_elo, 1),
        "n_matches": int(n),
        "filter_mode": mode,
        "stats": stats_out,
    }


def compute_referee_profile(
    ref_matches_df: pd.DataFrame,
    referee_name: str,
    prior_strength_k: float = 18.0,
    dampening_gamma: float = 0.65,
) -> dict:
    """
    Calcula el perfil arbitral con Empirical Bayes shrinkage y ratio Tarjetas/Falta.
    Espera columnas: ['referee', 'total_cards', 'total_fouls'].

    - prior_strength_k: partidos "fantasma" de la media de liga para amortiguar muestras chicas.
    - dampening_gamma: atenúa el multiplicador (0.65 típico) para evitar double counting
      con los equipos cuando se usa fuera del GLM.
    """
    league_cards_avg = float(ref_matches_df["total_cards"].mean())
    league_fouls_avg = float(ref_matches_df["total_fouls"].mean())
    league_cpf = league_cards_avg / max(league_fouls_avg, 1e-6)

    ref_df = ref_matches_df[ref_matches_df["referee"] == referee_name]
    n_games = len(ref_df)

    if n_games == 0:
        return {
            "referee": referee_name,
            "n_games": 0,
            "shrunk_cards_avg": round(league_cards_avg, 2),
            "cards_per_foul": round(league_cpf, 4),
            "strictness_index": 1.0,
            "glm_log_residual": 0.0,
            "dampened_multiplier": 1.0,
        }

    raw_cards = float(ref_df["total_cards"].mean())
    raw_fouls = float(ref_df["total_fouls"].mean())

    # Empirical Bayes Shrinkage
    shrunk_cards = (n_games * raw_cards + prior_strength_k * league_cards_avg) / (n_games + prior_strength_k)
    shrunk_fouls = (n_games * raw_fouls + prior_strength_k * league_fouls_avg) / (n_games + prior_strength_k)
    shrunk_cpf = shrunk_cards / max(shrunk_fouls, 1e-6)

    raw_ratio = shrunk_cards / max(league_cards_avg, 1e-6)

    # Para meter directo en un GLM log-lineal (log-residual sin doble conteo)
    glm_log_residual = float(np.log(raw_ratio))

    # Si se aplica como ajuste multiplicativo externo, se amortigua con gamma
    dampened_multiplier = float(raw_ratio ** dampening_gamma)

    # Clasificación legible para tarjeta PNG / UI
    strictness_index = shrunk_cpf / max(league_cpf, 1e-6)
    if strictness_index >= 1.12:
        style_tag = "Gatillo fácil (muchas tarjetas por falta)"
    elif strictness_index <= 0.88:
        style_tag = "Permisivo (cobra o deja jugar sin amonestar)"
    else:
        style_tag = "Promedio de liga"

    return {
        "referee": referee_name,
        "n_games": int(n_games),
        "raw_cards_avg": round(raw_cards, 2),
        "shrunk_cards_avg": round(shrunk_cards, 2),
        "shrunk_fouls_avg": round(shrunk_fouls, 2),
        "cards_per_foul": round(shrunk_cpf, 4),
        "strictness_index": round(strictness_index, 3),
        "style_tag": style_tag,
        "glm_log_residual": round(glm_log_residual, 4),
        "dampened_multiplier": round(dampened_multiplier, 4),
    }
