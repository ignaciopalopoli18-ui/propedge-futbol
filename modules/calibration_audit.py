import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


def calibration_audit(
    p_pred: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Audita probabilidades binarias (ej. Over/Under de un mercado específico).
    Devuelve Brier Score, Log-Loss, ECE, pendiente de calibración (overconfidence)
    y tabla de bins lista para graficar una Reliability Curve en el frontend.
    """
    eps = 1e-6
    p = np.clip(np.asarray(p_pred, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)

    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # Ajuste de calibración logística: logit(P_real) = a + b * logit(P_pred)
    # Ideal: a = 0 (sin sesgo), b = 1 (calibración perfecta).
    # b < 0.90 indica sobreconfianza / posible double counting.
    lp = logit(p)

    def nll(params):
        a, b = params
        q = np.clip(expit(a + b * lp), eps, 1.0 - eps)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    cal_fit = minimize(nll, x0=[0.0, 1.0], method="BFGS")
    cal_intercept, cal_slope = float(cal_fit.x[0]), float(cal_fit.x[1])

    # Bins por cuantiles (evita bins vacíos en los extremos)
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")

    bins_summary = []
    ece = 0.0
    n_total = len(df)

    for interval, grp in df.groupby("bin", observed=False):
        n_k = len(grp)
        mean_p = float(grp["p"].mean())
        emp_rate = float(grp["y"].mean())
        ece += (n_k / n_total) * abs(mean_p - emp_rate)

        # Error estándar aproximado de la tasa empírica
        se = float(np.sqrt(max(emp_rate * (1.0 - emp_rate), 1e-6) / n_k))
        bins_summary.append({
            "bin_range": f"{interval.left:.2f}-{interval.right:.2f}",
            "n": int(n_k),
            "mean_pred": round(mean_p, 4),
            "actual_rate": round(emp_rate, 4),
            "gap": round(emp_rate - mean_p, 4),
            "se": round(se, 4),
        })

    if cal_slope < 0.88:
        diagnosis = "SOBRECONFIANZA: revisar double counting, subir alpha en Ridge o aumentar dispersión NB."
    elif cal_slope > 1.12:
        diagnosis = "SUBCONFIANZA: el modelo está demasiado regularizado o muy conservador."
    else:
        diagnosis = "CALIBRACIÓN SALUDABLE: las probabilidades reflejan bien la frecuencia real."

    return {
        "n_samples": int(n_total),
        "brier_score": round(brier, 5),
        "log_loss": round(logloss, 5),
        "ece": round(float(ece), 5),
        "calibration_intercept": round(cal_intercept, 4),
        "calibration_slope": round(cal_slope, 4),
        "diagnosis": diagnosis,
        "reliability_bins": bins_summary,
    }


def audit_negbin_dispersion(
    mu_pred: np.ndarray,
    y_counts: np.ndarray,
    current_alpha_nb: float,
) -> dict:
    """
    Audita si el parámetro de sobredispersión alpha_nb de la Binomial Negativa
    (Var = mu + alpha_nb * mu^2) ajusta bien a los conteos reales (corners, saves, etc.).
    """
    mu = np.asarray(mu_pred, dtype=float)
    y = np.asarray(y_counts, dtype=float)

    # Varianza teórica bajo tu alpha actual
    var_current = mu + current_alpha_nb * (mu ** 2)
    pearson_chi2 = float(np.sum(((y - mu) ** 2) / var_current))
    dispersion_ratio = pearson_chi2 / max(len(y) - 1, 1)

    # Estimación empírica por método de momentos de alpha_nb óptimo
    # E[(y - mu)^2 - mu] = alpha_nb * mu^2
    num = np.sum(((y - mu) ** 2) - mu)
    den = np.sum(mu ** 2)
    alpha_empirical = max(0.0, float(num / den))

    return {
        "current_alpha_nb": round(current_alpha_nb, 5),
        "empirical_alpha_nb": round(alpha_empirical, 5),
        "pearson_dispersion_ratio": round(dispersion_ratio, 4),
        "status": (
            "OK (cerca de 1.0)"
            if 0.90 <= dispersion_ratio <= 1.10
            else "DESCALIBRADO: reemplazar current_alpha_nb por empirical_alpha_nb"
        ),
    }
