import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit


def devig_power(odds: list[float]) -> np.ndarray:
    """
    Elimina el overround (vig) mediante el Power Method:
    busca k > 0 tal que sum((1 / odd_i) ** k) = 1.
    Ideal para mercados de 2 vías (Over/Under de corners, atajadas, tarjetas).
    """
    odds_arr = np.asarray(odds, dtype=float)
    if np.any(odds_arr <= 1.0):
        raise ValueError("Todas las cuotas deben ser estrictamente mayores a 1.0")

    implied = 1.0 / odds_arr
    overround = implied.sum()

    # Si no hay margen (o hay arbitraje), normaliza directamente
    if overround <= 1.0:
        return implied / overround

    def objective(k: float) -> float:
        return float(np.sum(implied ** k) - 1.0)

    k_opt = brentq(objective, 1.0, 20.0)
    fair_probs = implied ** k_opt
    return fair_probs / fair_probs.sum()


def benter_blend(
    p_model: float | np.ndarray,
    p_market_novig: float | np.ndarray,
    alpha: float = 0.60,
    beta: float = 0.40,
    intercept: float = 0.0,
) -> float | np.ndarray:
    """
    Combina probabilidades en espacio log-odds al estilo Bill Benter:
        logit(P_blend) = intercept + alpha * logit(P_model) + beta * logit(P_market)

    Si alpha + beta = 1 y intercept = 0, es un pooling logarítmico puro.
    """
    eps = 1e-6
    pm = np.clip(p_model, eps, 1.0 - eps)
    pk = np.clip(p_market_novig, eps, 1.0 - eps)

    z = intercept + alpha * logit(pm) + beta * logit(pk)
    return expit(z)


def fit_benter_weights(
    p_model_hist: np.ndarray,
    p_market_hist: np.ndarray,
    y_true: np.ndarray,
    free_intercept: bool = False,
) -> dict:
    """
    Calibra los pesos óptimos (alpha, beta) minimizando Log-Loss histórico.
    Recomendación: correr un fit separado por mercado (corners, saves, cards, offsides).
    """
    eps = 1e-6
    lm = logit(np.clip(p_model_hist, eps, 1.0 - eps))
    lk = logit(np.clip(p_market_hist, eps, 1.0 - eps))
    y = np.asarray(y_true, dtype=float)

    def neg_log_likelihood(params: np.ndarray) -> float:
        if free_intercept:
            alpha, beta, c = params
        else:
            alpha, beta = params
            c = 0.0
        p = np.clip(expit(c + alpha * lm + beta * lk), eps, 1.0 - eps)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    init = np.array([0.5, 0.5, 0.0]) if free_intercept else np.array([0.5, 0.5])
    bounds = [(0.0, 2.0), (0.0, 2.0), (-1.0, 1.0)] if free_intercept else [(0.0, 2.0), (0.0, 2.0)]

    res = minimize(neg_log_likelihood, init, method="L-BFGS-B", bounds=bounds)

    # Log-Loss solo mercado vs solo modelo vs blended (sirve para saber si aportás señal real)
    ll_market = float(-np.mean(y * np.log(np.clip(p_market_hist, eps, 1 - eps)) +
                               (1 - y) * np.log(np.clip(1 - p_market_hist, eps, 1 - eps))))
    ll_model = float(-np.mean(y * np.log(np.clip(p_model_hist, eps, 1 - eps)) +
                              (1 - y) * np.log(np.clip(1 - p_model_hist, eps, 1 - eps))))

    out = {
        "alpha_model": round(float(res.x[0]), 4),
        "beta_market": round(float(res.x[1]), 4),
        "intercept": round(float(res.x[2]), 4) if free_intercept else 0.0,
        "logloss_market_only": round(ll_market, 5),
        "logloss_model_only": round(ll_model, 5),
        "logloss_blended": round(float(res.fun), 5),
        "model_adds_signal": float(res.fun) < ll_market,
    }
    return out


def evaluate_bet_benter(
    p_model: float,
    sharp_odds_pair: tuple[float, float],
    target_book_odd: float,
    alpha: float = 0.60,
    beta: float = 0.40,
    kelly_fraction: float = 0.25,
    min_ev: float = 0.03,
) -> dict:
    """
    Evalúa un pick completo:
    - sharp_odds_pair: (cuota_lado_elegido, cuota_lado_opuesto) de la casa de referencia.
    - target_book_odd: cuota disponible donde efectivamente apostarías.
    """
    p_sharp_novig = float(devig_power(list(sharp_odds_pair))[0])
    p_blend = float(benter_blend(p_model, p_sharp_novig, alpha=alpha, beta=beta))

    ev_pure = (p_model * target_book_odd) - 1.0
    ev_blend = (p_blend * target_book_odd) - 1.0

    # Kelly fraccionado usando la probabilidad blended (mucho más seguro contra falsos positivos)
    b = target_book_odd - 1.0
    full_kelly = max(0.0, (b * p_blend - (1.0 - p_blend)) / b)
    stake_pct = min(full_kelly * kelly_fraction, 0.03)  # tope 3% de banca

    # Alerta de discrepancia extrema: posible lesión/rotación que tu modelo no vio
    model_market_gap = abs(p_model - p_sharp_novig)

    return {
        "p_model": round(p_model, 4),
        "p_market_novig": round(p_sharp_novig, 4),
        "p_blended": round(p_blend, 4),
        "fair_odd_pure": round(1.0 / p_model, 3),
        "fair_odd_blended": round(1.0 / p_blend, 3),
        "ev_pure_pct": round(ev_pure * 100, 2),
        "ev_blended_pct": round(ev_blend * 100, 2),
        "recommended_stake_pct": round(stake_pct * 100, 2),
        "is_value": ev_blend >= min_ev,
        "flag_check_lineups": model_market_gap > 0.14,
    }
