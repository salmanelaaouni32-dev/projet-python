"""
Membre 2 : Modèles linéaires et probabilistes.

Algorithmes implémentés :
    1. Régression linéaire simple
    2. Régression polynomiale
    3. Régression linéaire multiple
    4. Régression logistique
    5. K plus proches voisins (KNN) - classification ou régression
    6. Naïf Bayésien (Gaussian Naive Bayes)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from dataclasses import dataclass

try:
    from evaluation.metrics_plots import evaluate_classification, evaluate_regression
except ImportError:  
    evaluate_classification = evaluate_regression = None


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _prepare_xy(df: pd.DataFrame, features: List[str], target: str):
    """Vérifie les colonnes, supprime les NaN et retourne X (DataFrame) et y (Series)."""
    if df is None or df.empty:
        raise ValueError("Le jeu de données est vide.")
    if not features:
        raise ValueError("Sélectionnez au moins une variable explicative.")
    if target in features:
        raise ValueError("La variable cible ne peut pas être aussi une variable explicative.")

    cols = list(features) + [target]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes introuvables : {missing}")

    data = df[cols].dropna()
    if len(data) < 10:
        raise ValueError("Pas assez de lignes valides (minimum 10) après suppression des NaN.")

    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
    if non_numeric:
        raise ValueError(
            f"Variables explicatives non numériques : {non_numeric}. "
            "Encodez-les d'abord dans la page « Gestion des données »."
        )
    return data[features], data[target]


def _check_numeric_target(y: pd.Series):
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("La variable cible doit être numérique pour une régression.")


def _check_classification_target(y: pd.Series):
    if y.nunique() < 2:
        raise ValueError("La variable cible doit avoir au moins 2 classes.")
    if pd.api.types.is_float_dtype(y) and y.nunique() > 20:
        raise ValueError(
            "La cible semble continue (trop de valeurs distinctes). "
            "Choisissez une cible catégorielle pour la classification."
        )


def _split(X, y, test_size, random_state, stratify=False):
    strat = y if (stratify and y.value_counts().min() >= 2) else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )


def _regression_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def _classification_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1 (weighted)": float(f1_score(y_true, y_pred, average="weighted")),
    }


def _build_result(
    name: str,
    task: str,
    model: Any,
    features: List[str],
    target: str,
    X_train,
    X_test,
    y_train,
    y_test,
    y_pred,
    params: Dict[str, Any],
    y_proba: Optional[np.ndarray] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Format de sortie commun à tous les modèles (utilisé par évaluation/export)."""
    metrics = (
        _regression_metrics(y_test, y_pred)
        if task == "regression"
        else _classification_metrics(y_test, y_pred)
    )
    if task == "classification":
        classes = list(getattr(model, "classes_", np.unique(y_test)))
        extra = extra or {}
        extra["classes"] = classes
        extra["confusion_matrix"] = confusion_matrix(y_test, y_pred, labels=classes)
    return {
        "name": name,
        "task": task,  # "regression" ou "classification"
        "model": model,
        "features": list(features),
        "target": target,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": np.asarray(y_pred),
        "y_proba": y_proba,
        "metrics": metrics,
        "params": params,
        "extra": extra or {},
    }


# ---------------------------------------------------------------------------
# 1. Régression linéaire simple
# ---------------------------------------------------------------------------
def linear_simple(df, features, target, test_size=0.2, random_state=42,
                  fit_intercept=True, **_):
    """y = a*x + b (une seule variable explicative)."""
    if len(features) != 1:
        raise ValueError("La régression simple utilise exactement UNE variable explicative.")
    X, y = _prepare_xy(df, features, target)
    _check_numeric_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state)

    model = LinearRegression(fit_intercept=fit_intercept).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    a, b = float(model.coef_[0]), float(model.intercept_)
    return _build_result(
        "Régression linéaire simple", "regression", model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"test_size": test_size, "random_state": random_state},
        extra={"coef": a, "intercept": b, "equation": f"{target} = {a:.4f} × {features[0]} + {b:.4f}"},
    )


# ---------------------------------------------------------------------------
# 2. Régression polynomiale
# ---------------------------------------------------------------------------
def polynomial(df, features, target, degree=2, test_size=0.2, random_state=42, **_):
    """Régression polynomiale de degré `degree` sur une variable explicative."""
    if len(features) != 1:
        raise ValueError("La régression polynomiale utilise exactement UNE variable explicative.")
    if degree < 1:
        raise ValueError("Le degré doit être ≥ 1.")
    X, y = _prepare_xy(df, features, target)
    _check_numeric_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state)

    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("lin", LinearRegression()),
    ]).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    coefs = model.named_steps["lin"].coef_
    intercept = float(model.named_steps["lin"].intercept_)
    terms = " + ".join(
        f"{c:.4f}·{features[0]}^{i + 1}" for i, c in enumerate(coefs)
    )
    return _build_result(
        f"Régression polynomiale (degré {degree})", "regression", model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"degree": degree, "test_size": test_size, "random_state": random_state},
        extra={"coefs": coefs.tolist(), "intercept": intercept,
               "equation": f"{target} = {intercept:.4f} + {terms}"},
    )


# ---------------------------------------------------------------------------
# 3. Régression linéaire multiple
# ---------------------------------------------------------------------------
def linear_multiple(df, features, target, test_size=0.2, random_state=42,
                    fit_intercept=True, **_):
    """y = b0 + b1*x1 + ... + bn*xn."""
    if len(features) < 2:
        raise ValueError("La régression multiple nécessite au moins 2 variables explicatives.")
    X, y = _prepare_xy(df, features, target)
    _check_numeric_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state)

    model = LinearRegression(fit_intercept=fit_intercept).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    coefs = pd.Series(model.coef_, index=features, name="Coefficient")
    return _build_result(
        "Régression linéaire multiple", "regression", model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"test_size": test_size, "random_state": random_state},
        extra={"coefs": coefs, "intercept": float(model.intercept_)},
    )


# ---------------------------------------------------------------------------
# 4. Régression logistique
# ---------------------------------------------------------------------------
def logistic(df, features, target, C=1.0, max_iter=1000, test_size=0.2,
             random_state=42, **_):
    """Classification binaire ou multiclasse. Les variables sont standardisées."""
    X, y = _prepare_xy(df, features, target)
    _check_classification_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state, stratify=True)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=max_iter)),
    ]).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)

    clf = model.named_steps["clf"]
    coefs = pd.DataFrame(clf.coef_, columns=features,
                         index=[f"classe {c}" for c in clf.classes_]
                         if clf.coef_.shape[0] > 1 else ["coef"])
    return _build_result(
        "Régression logistique", "classification", model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"C": C, "max_iter": max_iter, "test_size": test_size,
                "random_state": random_state},
        y_proba=y_proba,
        extra={"coefs": coefs},
    )


# ---------------------------------------------------------------------------
# 5. K plus proches voisins
# ---------------------------------------------------------------------------
def knn(df, features, target, k=5, task="classification", weights="uniform",
        metric="euclidean", test_size=0.2, random_state=42, **_):
    """KNN en classification ou régression. Les variables sont standardisées."""
    if task not in ("classification", "regression"):
        raise ValueError("task doit être 'classification' ou 'regression'.")
    X, y = _prepare_xy(df, features, target)
    if task == "regression":
        _check_numeric_target(y)
    else:
        _check_classification_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state,
                                    stratify=(task == "classification"))
    if k > len(X_tr):
        raise ValueError(f"k ({k}) ne peut pas dépasser la taille du train ({len(X_tr)}).")

    Est = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", Est(n_neighbors=k, weights=weights, metric=metric)),
    ]).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te) if task == "classification" else None

    return _build_result(
        f"K plus proches voisins (k={k})", task, model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"k": k, "task": task, "weights": weights, "metric": metric,
                "test_size": test_size, "random_state": random_state},
        y_proba=y_proba,
    )


def knn_k_curve(df, features, target, k_max=20, task="classification",
                test_size=0.2, random_state=42) -> pd.DataFrame:
    """Score en fonction de k (accuracy ou R²) : aide au choix du meilleur k."""
    rows = []
    X, y = _prepare_xy(df, features, target)
    n_train = int(len(X) * (1 - test_size))
    for k in range(1, min(k_max, n_train) + 1):
        res = knn(df, features, target, k=k, task=task,
                  test_size=test_size, random_state=random_state)
        score = res["metrics"]["Accuracy" if task == "classification" else "R2"]
        rows.append({"k": k, "score": score})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Naïf Bayésien
# ---------------------------------------------------------------------------
def naive_bayes(df, features, target, var_smoothing=1e-9, test_size=0.2,
                random_state=42, **_):
    """Gaussian Naive Bayes (variables explicatives continues)."""
    X, y = _prepare_xy(df, features, target)
    _check_classification_target(y)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state, stratify=True)

    model = GaussianNB(var_smoothing=var_smoothing).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)
    return _build_result(
        "Naïf Bayésien (Gaussien)", "classification", model, features, target,
        X_tr, X_te, y_tr, y_te, y_pred,
        params={"var_smoothing": var_smoothing, "test_size": test_size,
                "random_state": random_state},
        y_proba=y_proba,
        extra={
            "class_prior": {str(c): float(p) for c, p in zip(model.classes_, model.class_prior_)},
            "theta_means": pd.DataFrame(model.theta_, columns=features,
                                        index=model.classes_),
        },
    )


# ---------------------------------------------------------------------------
# Registre des modèles (utilisé par l'interface et par le membre 4)
# ---------------------------------------------------------------------------
MODELS = {
    "Régression linéaire simple": linear_simple,
    "Régression polynomiale": polynomial,
    "Régression linéaire multiple": linear_multiple,
    "Régression logistique": logistic,
    "K plus proches voisins (KNN)": knn,
    "Naïf Bayésien": naive_bayes,
}


def run_model(name: str, df: pd.DataFrame, features: List[str], target: str,
              **params) -> Dict[str, Any]:
    """Point d'entrée unique : entraîne le modèle `name` et retourne le résultat."""
    if name not in MODELS:
        raise KeyError(f"Modèle inconnu : {name}. Choix : {list(MODELS)}")
    result = MODELS[name](df, features, target, **params)
    result["key"] = name  # clé du registre MODELS
    return result


# ---------------------------------------------------------------------------
# Graphiques (matplotlib) - retournent une Figure, utilisable pour l'export PNG
# ---------------------------------------------------------------------------
def plot_regression_line(result: Dict[str, Any]):
    """Nuage de points + courbe ajustée (régression simple / polynomiale)."""
    import matplotlib.pyplot as plt

    feat = result["features"][0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(result["X_train"][feat], result["y_train"], alpha=0.5, label="Train")
    ax.scatter(result["X_test"][feat], result["y_test"], alpha=0.8,
               color="tab:orange", label="Test")
    all_x = pd.concat([result["X_train"][feat], result["X_test"][feat]])
    grid = pd.DataFrame({feat: np.linspace(all_x.min(), all_x.max(), 300)})
    ax.plot(grid[feat], result["model"].predict(grid), color="red", lw=2, label="Modèle")
    ax.set_xlabel(feat)
    ax.set_ylabel(result["target"])
    ax.set_title(result["name"])
    ax.legend()
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(result: Dict[str, Any]):
    """Valeurs réelles vs prédites (toutes les régressions)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    y_t, y_p = np.asarray(result["y_test"]), result["y_pred"]
    ax.scatter(y_t, y_p, alpha=0.7)
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    ax.plot(lims, lims, "r--", label="Prédiction parfaite")
    ax.set_xlabel("Valeurs réelles")
    ax.set_ylabel("Valeurs prédites")
    ax.set_title(f"Réel vs prédit - {result['name']}")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_residuals(result: Dict[str, Any]):
    """Résidus (y - y_pred) en fonction des valeurs prédites."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    res = np.asarray(result["y_test"]) - result["y_pred"]
    ax.scatter(result["y_pred"], res, alpha=0.7)
    ax.axhline(0, color="red", ls="--")
    ax.set_xlabel("Valeurs prédites")
    ax.set_ylabel("Résidus")
    ax.set_title("Analyse des résidus")
    fig.tight_layout()
    return fig


def plot_confusion(result: Dict[str, Any]):
    """Matrice de confusion (classification)."""
    import matplotlib.pyplot as plt

    cm = result["extra"]["confusion_matrix"]
    classes = result["extra"]["classes"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion - {result['name']}")
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_k_curve(curve: pd.DataFrame, task: str = "classification"):
    """Courbe score = f(k) pour le KNN."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["k"], curve["score"], marker="o")
    best = curve.loc[curve["score"].idxmax()]
    ax.axvline(best["k"], color="red", ls="--", label=f"Meilleur k = {int(best['k'])}")
    ax.set_xlabel("k (nombre de voisins)")
    ax.set_ylabel("Accuracy" if task == "classification" else "R²")
    ax.set_title("Choix de k")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_coefficients(result: Dict[str, Any]):
    """Diagramme en barres des coefficients (régression multiple / logistique)."""
    import matplotlib.pyplot as plt

    coefs = result["extra"]["coefs"]
    if isinstance(coefs, pd.Series):
        coefs = coefs.to_frame().T
    fig, ax = plt.subplots(figsize=(6, 4))
    coefs.T.plot(kind="barh", ax=ax)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Coefficients du modèle")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Page Streamlit
# ---------------------------------------------------------------------------
def render_linear_bayes_page(df: Optional[pd.DataFrame] = None):
    """
    Page Streamlit « Modèles linéaires et probabilistes ».

    À appeler depuis app.py :
        from models.linear_bayes import render_linear_bayes_page
        render_linear_bayes_page(st.session_state.get("df"))

    Le résultat est stocké dans st.session_state["results"][nom_du_modèle]
    pour être réutilisé par la page d'évaluation / comparaison / export.
    """
    import streamlit as st

    st.header("📈 Modèles linéaires et probabilistes")

    if df is None or df.empty:
        st.warning("Chargez d'abord un jeu de données dans la page « Données ».")
        return

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) < 2:
        st.error("Le jeu de données doit contenir au moins 2 colonnes numériques.")
        return

    model_name = st.selectbox("Algorithme", list(MODELS))
    with st.expander("ℹ️ Description de l'algorithme"):
        st.markdown(DESCRIPTIONS[model_name])

    # --- Choix des variables ------------------------------------------------
    is_classif_default = model_name in ("Régression logistique", "Naïf Bayésien")
    target = st.selectbox("Variable cible (y)", df.columns.tolist(),
                          index=len(df.columns) - 1)
    candidates = [c for c in numeric_cols if c != target]

    params: Dict[str, Any] = {}
    if model_name in ("Régression linéaire simple", "Régression polynomiale"):
        features = [st.selectbox("Variable explicative (x)", candidates)]
    else:
        default = candidates if len(candidates) <= 6 else candidates[:6]
        features = st.multiselect("Variables explicatives (X)", candidates,
                                  default=default)

    # --- Hyperparamètres ----------------------------------------------------
    c1, c2 = st.columns(2)
    params["test_size"] = c1.slider("Taille du jeu de test", 0.1, 0.5, 0.2, 0.05)
    params["random_state"] = int(c2.number_input("random_state", 0, 9999, 42))

    if model_name == "Régression polynomiale":
        params["degree"] = st.slider("Degré du polynôme", 1, 10, 2)
    elif model_name == "Régression logistique":
        params["C"] = st.number_input("C (inverse de la régularisation)", 0.001, 100.0, 1.0)
    elif model_name == "K plus proches voisins (KNN)":
        params["task"] = st.radio("Tâche", ["classification", "regression"], horizontal=True)
        params["k"] = st.slider("k (nombre de voisins)", 1, 30, 5)
        params["weights"] = st.selectbox("Pondération", ["uniform", "distance"])
        params["metric"] = st.selectbox("Distance", ["euclidean", "manhattan", "chebyshev"])
    elif model_name == "Naïf Bayésien":
        params["var_smoothing"] = st.number_input(
            "var_smoothing", value=1e-9, format="%.1e", min_value=1e-12, max_value=1.0)

    # --- Entraînement -------------------------------------------------------
    if st.button("🚀 Entraîner le modèle", type="primary"):
        try:
            with st.spinner("Entraînement en cours..."):
                result = run_model(model_name, df, features, target, **params)
        except ValueError as e:
            st.error(str(e))
            return
        st.session_state.setdefault("results", {})[result["name"]] = result
        st.session_state["last_result"] = result
        st.success(f"Modèle « {result['name']} » entraîné.")

    result = st.session_state.get("last_result")
    if not result or result.get("key") != model_name:
        return

    # --- Résultats ----------------------------------------------------------
    st.subheader("Résultats")
    cols = st.columns(len(result["metrics"]))
    for col, (k, v) in zip(cols, result["metrics"].items()):
        col.metric(k, f"{v:.4f}")

    extra = result["extra"]
    if "equation" in extra:
        st.code(extra["equation"])
    if "coefs" in extra and isinstance(extra["coefs"], (pd.Series, pd.DataFrame)):
        st.write("**Coefficients**")
        st.dataframe(extra["coefs"])
        if "intercept" in extra:
            st.caption(f"Ordonnée à l'origine : {extra['intercept']:.4f}")
    if "class_prior" in extra:
        st.write("**Probabilités a priori**", extra["class_prior"])
        st.write("**Moyennes par classe**")
        st.dataframe(extra["theta_means"])

    st.subheader("Visualisations")
    if result["task"] == "regression":
        if len(result["features"]) == 1:
            st.pyplot(plot_regression_line(result))
        st.pyplot(plot_actual_vs_predicted(result))
        st.pyplot(plot_residuals(result))
        if model_name == "Régression linéaire multiple":
            st.pyplot(plot_coefficients(result))
    else:
        st.pyplot(plot_confusion(result))
        if model_name == "Régression logistique":
            st.pyplot(plot_coefficients(result))

    if model_name == "K plus proches voisins (KNN)":
        if st.checkbox("Afficher la courbe de choix de k"):
            curve = knn_k_curve(df, features, target, task=params["task"],
                                test_size=params["test_size"],
                                random_state=params["random_state"])
            st.pyplot(plot_k_curve(curve, params["task"]))

    pred_df = pd.DataFrame({"y_reel": np.asarray(result["y_test"]),
                            "y_pred": result["y_pred"]})
    with st.expander("Voir les prédictions sur le jeu de test"):
        st.dataframe(pred_df)


# ---------------------------------------------------------------------------
# Descriptions 
# ---------------------------------------------------------------------------
DESCRIPTIONS = {
    "Régression linéaire simple": (
        "Modélise la relation **y = a·x + b** entre une variable explicative et la cible "
        "en minimisant la somme des carrés des erreurs (MCO). "
        "Métriques : R², RMSE."),
    "Régression polynomiale": (
        "Étend la régression linéaire en ajoutant les puissances de x "
        "(**y = b0 + b1·x + b2·x² + ...**). Permet de capturer des relations non linéaires ; "
        "un degré trop élevé provoque du surapprentissage."),
    "Régression linéaire multiple": (
        "Généralise la régression simple à plusieurs variables : "
        "**y = b0 + b1·x1 + ... + bn·xn**. Chaque coefficient mesure l'effet d'une variable "
        "toutes choses égales par ailleurs."),
    "Régression logistique": (
        "Modèle de **classification** : estime P(y=1|x) avec la fonction sigmoïde "
        "(softmax en multiclasse). Les variables sont standardisées. "
        "Métriques : accuracy, F1, matrice de confusion."),
    "K plus proches voisins (KNN)": (
        "Prédit selon les **k observations les plus proches** (vote majoritaire en "
        "classification, moyenne en régression). Sensible à l'échelle : les variables sont "
        "standardisées. Le choix de k contrôle le compromis biais/variance."),
    "Naïf Bayésien": (
        "Classifieur probabiliste basé sur le **théorème de Bayes** avec l'hypothèse "
        "d'indépendance des variables conditionnellement à la classe. "
        "Version gaussienne : chaque variable suit une loi normale par classe. "
        "Rapide et efficace sur de petits jeux de données."),
}

# ---------------------------------------------------------------------------
# Adaptateurs pour models/registry.py (le registre cherche des CLASSES)
# ---------------------------------------------------------------------------
@dataclass
class _RunOutput:
    pipeline: Any
    evaluation: Any
    figures: Dict[str, Any]
    y_test: Any
    y_pred: Any


class _RegistryAdapter:
    """Appelle les fonctions du module avec le format attendu par registry.py."""
    _fn = None
    _task = "regression"
    _label = ""
    random_state = 42

    def _kwargs(self) -> Dict[str, Any]:
        return {}

    def _pick_fn(self, feats):
        return self._fn

    def run(self, X, y, test_size=0.2, model_name=None):
        if evaluate_regression is None:
            raise ImportError("Le module evaluation.metrics_plots est introuvable.")
        df = X.reset_index(drop=True).copy()
        df["__target__"] = np.asarray(y)
        feats = list(X.columns)
        res = self._pick_fn(feats)(
            df, feats, "__target__",
            test_size=test_size, random_state=self.random_state, **self._kwargs()
        )
        name = model_name or self._label
        if self._task == "regression":
            evaluation = evaluate_regression(
                y_true=res["y_test"], y_pred=res["y_pred"], model_name=name)
            figs = {"pred_vs_true": plot_actual_vs_predicted(res),
                    "residuals": plot_residuals(res)}
            if len(feats) == 1:
                figs["regression_line"] = plot_regression_line(res)
        else:
            evaluation = evaluate_classification(
                y_true=res["y_test"], y_pred=res["y_pred"], model_name=name)
            figs = {"confusion_matrix": plot_confusion(res)}
        coefs = res["extra"].get("coefs")
        if isinstance(coefs, (pd.Series, pd.DataFrame)):
            figs["coefficients"] = plot_coefficients(res)
        return _RunOutput(res["model"], evaluation, figs, res["y_test"], res["y_pred"])


class LinearRegressionModel(_RegistryAdapter):
    _label = "Régression linéaire"

    def __init__(self, fit_intercept=True, random_state=42):
        self.fit_intercept, self.random_state = fit_intercept, random_state

    def _pick_fn(self, feats):
        return linear_simple if len(feats) == 1 else linear_multiple

    def _kwargs(self):
        return {"fit_intercept": bool(self.fit_intercept)}


class PolynomialRegressionModel(_RegistryAdapter):
    _fn = staticmethod(polynomial)
    _label = "Régression polynomiale"

    def __init__(self, degree=2, include_bias=False, random_state=42):
        self.degree, self.random_state = degree, random_state

    def _kwargs(self):
        return {"degree": int(self.degree)}


class LogisticRegressionModel(_RegistryAdapter):
    _fn = staticmethod(logistic)
    _task = "classification"
    _label = "Régression logistique"

    def __init__(self, C=1.0, max_iter=500, random_state=42):
        self.C, self.max_iter, self.random_state = C, max_iter, random_state

    def _kwargs(self):
        return {"C": float(self.C), "max_iter": int(self.max_iter)}


class NaiveBayesModel(_RegistryAdapter):
    _fn = staticmethod(naive_bayes)
    _task = "classification"
    _label = "Naïf Bayésien"

    def __init__(self, var_smoothing=1e-9, random_state=42):
        self.var_smoothing, self.random_state = var_smoothing, random_state

    def _kwargs(self):
        return {"var_smoothing": float(self.var_smoothing)}


class KNNModel(_RegistryAdapter):
    _fn = staticmethod(knn)
    _task = "classification"
    _label = "K plus proches voisins (KNN)"

    def __init__(self, n_neighbors=5, weights="uniform", metric="euclidean", random_state=42):
        self.n_neighbors, self.weights, self.metric = n_neighbors, weights, metric
        self.random_state = random_state

    def _kwargs(self):
        return {"k": int(self.n_neighbors), "task": "classification",
                "weights": str(self.weights), "metric": str(self.metric)}