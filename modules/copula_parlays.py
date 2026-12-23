from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ParlayLeg:
    label: str
    stat: str         # ej: 'home_corners', 'total_corners', 'away_saves', 'home_sot'
    operator: str     # '>=', '>', '<=', '<', '=='
    threshold: float


def enrich_simulation_matrix(sim_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega columnas derivadas útiles sobre la salida de tu simulación Monte Carlo.
    Espera columnas base como home_goals, away_goals, home_corners, away_corners,
    home_sot, away_sot, home_saves, away_saves, home_cards, away_cards.
    """
    df = sim_df.copy()
    pairs = [
        ("goals", "total_goals"),
        ("corners", "total_corners"),
        ("sot", "total_sot"),
        ("saves", "total_saves"),
        ("cards", "total_cards"),
        ("offsides", "total_offsides"),
    ]
    for base, total_col in pairs:
        h_col, a_col = f"home_{base}", f"away_{base}"
        if h_col in df.columns and a_col in df.columns:
            df[total_col] = df[h_col] + df[a_col]

    if "home_goals" in df.columns and "away_goals" in df.columns:
        df["goal_diff"] = df["home_goals"] - df["away_goals"]
    return df


def _eval_leg_mask(sim_df: pd.DataFrame, leg: ParlayLeg) -> np.ndarray:
    vals = sim_df[leg.stat].to_numpy()
    ops = {
        ">=": vals >= leg.threshold,
        ">": vals > leg.threshold,
        "<=": vals <= leg.threshold,
        "<": vals < leg.threshold,
        "==": vals == leg.threshold,
    }
    if leg.operator not in ops:
        raise ValueError(f"Operador no soportado: {leg.operator}")
    return ops[leg.operator]


def price_correlated_parlay(
    sim_df: pd.DataFrame,
    legs: list[ParlayLeg],
    book_parlay_odd: float | None = None,
) -> dict:
    """
    Calcula la probabilidad real conjunta de una combinada del mismo partido (SGP)
    directamente desde las simulaciones con cópula y la compara contra independencia.
    """
    df = enrich_simulation_matrix(sim_df)
    n_sims = len(df)

    masks = []
    leg_details = []
    p_independent = 1.0

    for leg in legs:
        m = _eval_leg_mask(df, leg)
        p_leg = float(np.mean(m))
        p_independent *= p_leg
        masks.append(m)
        leg_details.append({
            "label": leg.label,
            "p_marginal": round(p_leg, 4),
            "fair_odd_marginal": round(1.0 / max(p_leg, 1e-6), 3),
        })

    joint_mask = np.logical_and.reduce(masks)
    p_joint = float(np.mean(joint_mask))

    # Factor de correlación (> 1 correlación positiva favorable, < 1 legs contradictorios)
    corr_factor = p_joint / max(p_independent, 1e-9)

    # Error estándar Monte Carlo para saber si necesitás más simulaciones
    mc_se = float(np.sqrt(max(p_joint * (1.0 - p_joint), 1e-9) / n_sims))

    res = {
        "n_sims": int(n_sims),
        "legs": leg_details,
        "p_independent": round(p_independent, 4),
        "p_joint_copula": round(p_joint, 4),
        "mc_std_error": round(mc_se, 4),
        "fair_odd_independent": round(1.0 / max(p_independent, 1e-6), 3),
        "fair_odd_copula": round(1.0 / max(p_joint, 1e-6), 3),
        "correlation_factor": round(corr_factor, 3),
        "correlation_tag": (
            "POSITIVA (sinergia)" if corr_factor >= 1.05
            else "NEGATIVA (conflicto)" if corr_factor <= 0.95
            else "NEUTRA"
        ),
    }

    if book_parlay_odd is not None:
        res["book_odd"] = book_parlay_odd
        res["ev_copula_pct"] = round(((p_joint * book_parlay_odd) - 1.0) * 100, 2)

    return res


def game_state_scenarios(
    sim_df: pd.DataFrame,
    favorite_side: str = "home",
) -> dict:
    """
    Desglosa las medias esperadas de stats según el guion del partido (Game State).
    Ideal para mostrar en la ficha pre-partido o detectar ángulos de apuestas Live.
    """
    df = enrich_simulation_matrix(sim_df)
    diff = df["goal_diff"] if favorite_side == "home" else -df["goal_diff"]
    fav_prefix = "home" if favorite_side == "home" else "away"
    dog_prefix = "away" if favorite_side == "home" else "home"

    states = {
        "favorite_wins": diff > 0,
        "draw": diff == 0,
        "favorite_loses": diff < 0,
    }

    tracked_cols = [
        c for c in [
            f"{fav_prefix}_corners",
            "total_corners",
            f"{dog_prefix}_saves",
            f"{fav_prefix}_sot",
            "total_cards",
        ]
        if c in df.columns
    ]

    output = {}
    for name, mask in states.items():
        sub = df[mask]
        if len(sub) == 0:
            continue
        output[name] = {
            "scenario_prob": round(len(sub) / len(df), 4),
            "means": {col: round(float(sub[col].mean()), 2) for col in tracked_cols},
        }
    return output
