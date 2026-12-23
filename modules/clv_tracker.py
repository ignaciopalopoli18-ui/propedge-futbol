import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from modules.market_blending import devig_power


def compute_bet_clv(
    odds_taken: float,
    closing_odds_side: float | None,
    closing_odds_opp: float | None = None,
) -> dict:
    """
    Calcula el CLV de una apuesta.
    Si existe el par completo al cierre (side + opp), calcula el CLV No-Vig (estándar pro).
    Si solo existe la cuota del lado elegido, cae a CLV bruto con flag.
    """
    if closing_odds_side is None or closing_odds_side <= 1.0:
        return {"clv_pct": None, "clv_type": "missing"}

    if closing_odds_opp is not None and closing_odds_opp > 1.0:
        p_close_novig = float(devig_power([closing_odds_side, closing_odds_opp])[0])
        clv_ev = (odds_taken * p_close_novig) - 1.0
        return {
            "clv_pct": round(clv_ev * 100, 3),
            "p_close_novig": round(p_close_novig, 4),
            "clv_type": "novig_ev",
        }

    # Fallback: comparación directa de precios (incluye vig, menos preciso)
    raw_clv = (odds_taken / closing_odds_side) - 1.0
    return {
        "clv_pct": round(raw_clv * 100, 3),
        "p_close_novig": None,
        "clv_type": "raw_price",
    }


def summarize_clv_and_edge(bets_df: pd.DataFrame) -> dict:
    """
    Espera un DataFrame con columnas:
    ['market', 'odds_taken', 'stake', 'closing_odds_side', 'closing_odds_opp', 'status']
    donde status in {'won', 'lost', 'void', 'pending'}.
    """
    df = bets_df.copy()

    # Calcular CLV fila por fila
    clv_res = df.apply(
        lambda r: compute_bet_clv(
            r["odds_taken"],
            r.get("closing_odds_side"),
            r.get("closing_odds_opp"),
        ),
        axis=1,
    )
    df["clv_pct"] = [x["clv_pct"] for x in clv_res]

    # Profit en unidades
    def calc_profit(row):
        if row["status"] == "won":
            return row["stake"] * (row["odds_taken"] - 1.0)
        if row["status"] == "lost":
            return -row["stake"]
        return 0.0

    df["profit"] = df.apply(calc_profit, axis=1)

    def _agg_block(sub: pd.DataFrame) -> dict:
        settled = sub[sub["status"].isin(["won", "lost"])]
        with_clv = sub.dropna(subset=["clv_pct"])

        n_settled = len(settled)
        total_staked = float(settled["stake"].sum()) if n_settled else 0.0
        total_profit = float(settled["profit"].sum()) if n_settled else 0.0
        roi_pct = (total_profit / total_staked * 100) if total_staked > 0 else 0.0

        # p-value de PnL (Buchdahl / Z-test bajo H0: cuota justa = cuota tomada, EV=0)
        if n_settled >= 10:
            var_sum = float(np.sum((settled["stake"] ** 2) * (settled["odds_taken"] - 1.0)))
            z_pnl = total_profit / np.sqrt(var_sum) if var_sum > 0 else 0.0
            p_val_pnl = float(1.0 - stats.norm.cdf(z_pnl))
        else:
            p_val_pnl = None

        # Estadísticas de CLV (t-test unilateral H0: mean(CLV) <= 0)
        n_clv = len(with_clv)
        if n_clv >= 5:
            clv_vals = with_clv["clv_pct"].to_numpy(dtype=float)
            mean_clv = float(np.mean(clv_vals))
            beat_close_rate = float(np.mean(clv_vals > 0) * 100)
            t_stat, p_two = stats.ttest_1samp(clv_vals, 0.0)
            p_val_clv = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
        else:
            mean_clv = float(with_clv["clv_pct"].mean()) if n_clv else None
            beat_close_rate = None
            p_val_clv = None

        return {
            "n_settled": int(n_settled),
            "roi_pct": round(roi_pct, 2),
            "profit_units": round(total_profit, 2),
            "p_value_pnl": round(p_val_pnl, 4) if p_val_pnl is not None else None,
            "n_with_clv": int(n_clv),
            "avg_clv_pct": round(mean_clv, 2) if mean_clv is not None else None,
            "beat_closing_rate_pct": round(beat_close_rate, 1) if beat_close_rate is not None else None,
            "p_value_clv": round(p_val_clv, 4) if p_val_clv is not None else None,
        }

    summary = {
        "overall": _agg_block(df),
        "by_market": {
            market: _agg_block(grp)
            for market, grp in df.groupby("market")
        },
    }
    return summary
