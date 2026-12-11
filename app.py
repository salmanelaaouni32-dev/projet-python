from __future__ import annotations

import html
import inspect
import io
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from data.preprocessing import (
    PreprocessingConfig,
    audit_dataframe,
    clean_and_prepare_data,
    extract_from_url,
    generate_synthetic_dataset,
    load_dataset_from_bytes,
    parse_pasted_data,
)
from export.exporter import (
    create_run_folder,
    export_evaluation_report,
    export_figures,
    export_model,
    export_predictions_table,
)
from models.registry import (
    MODEL_CATALOG,
    UnifiedRunResult,
    execute_model,
    get_implementation_status,
)

# ---------------------------------------------------------------------------
# CONFIGURATION GLOBALE & DESIGN SYSTEM
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IDIA ML Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Couleurs semi-transparentes : lisibles en thème clair comme en thème sombre.
CUSTOM_CSS = """
<style>
    .block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1320px; }

    .app-header {
        display: flex; justify-content: space-between; align-items: flex-end;
        flex-wrap: wrap; gap: 1rem;
        padding-bottom: 1.1rem; margin-bottom: 0.6rem;
        border-bottom: 1px solid rgba(100,116,139,0.25);
    }
    .app-header h1 { margin: 0; padding: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.025em; }
    .app-header p { margin: 0.3rem 0 0 0; opacity: 0.65; font-size: 0.93rem; }
    .chips { display: flex; flex-wrap: wrap; gap: 0.5rem; }
    .chip {
        border: 1px solid rgba(100,116,139,0.3); border-radius: 8px;
        padding: 0.35rem 0.75rem; min-width: 7.5rem;
    }
    .chip span { display: block; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.07em; opacity: 0.6; }
    .chip b { font-size: 0.9rem; font-weight: 600; }

    .brand { font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em; }
    .brand-sub { font-size: 0.8rem; opacity: 0.6; margin-bottom: 1.4rem; }
    .side-title { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.09em; opacity: 0.55; margin: 0.6rem 0; }
    .step { display: flex; gap: 0.7rem; align-items: flex-start; margin-bottom: 0.85rem; }
    .step i {
        flex: 0 0 1.45rem; height: 1.45rem; border-radius: 50%;
        border: 1px solid rgba(148,163,184,0.5);
        display: flex; align-items: center; justify-content: center;
        font-style: normal; font-size: 0.72rem; font-weight: 600;
    }
    .step.done i { background: #2563eb; border-color: #2563eb; color: #ffffff; }
    .step b { display: block; font-size: 0.88rem; font-weight: 600; }
    .step small { opacity: 0.6; font-size: 0.76rem; overflow-wrap: anywhere; }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(100,116,139,0.25);
        border-top: 3px solid #2563eb;
        padding: 0.8rem 1rem;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 650; }
    .stTabs [data-baseweb="tab-list"] { gap: 1.6rem; }
    .stTabs [data-baseweb="tab"] { padding: 0.7rem 0.1rem; font-weight: 600; }
    h3 { letter-spacing: -0.015em; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
sns.set_theme(style="whitegrid", palette="deep", rc={"axes.titleweight": "bold", "axes.edgecolor": "#cbd5e1"})

# Paramètre de largeur compatible avec les anciennes et nouvelles versions de Streamlit.
FULL_WIDTH: dict[str, Any] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.button).parameters
    else {"use_container_width": True}
)

TASK_LABELS = {
    "classification": "Classification supervisée",
    "regression": "Régression supervisée",
    "clustering": "Clustering non supervisé",
}

_EMOJI_RE = re.compile(
    "(?:[0-9#*]\U0000fe0f?⃣|[\U0001F000-\U0001FAFF\U00002600-\U000027bf\U00002b00-\U00002bff⌀-\U000023ff\U0000fe0f\U0000200d])+[ \t]?"
)


def clean_text(value: Any) -> str:
    """Retire les emojis des textes fournis par les modules internes."""
    return _EMOJI_RE.sub("", str(value)).strip()


# ---------------------------------------------------------------------------
# INITIALISATION DU SESSION STATE
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults: dict[str, Any] = {
        "raw_df": None,
        "dataset_name": "Aucun dataset chargé",
        "prepared_bundle": None,
        "run_history": [],
        "last_result": None,
        "export_zip": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _reset_results() -> None:
    """Invalide les résultats qui ne correspondent plus aux données actives."""
    st.session_state["last_result"] = None
    st.session_state["run_history"] = []
    st.session_state["export_zip"] = None


def _set_new_dataset(df: pd.DataFrame, name: str) -> None:
    if df is None or df.empty:
        raise ValueError("Le jeu de données chargé est vide.")
    st.session_state["raw_df"] = df
    st.session_state["dataset_name"] = name
    st.session_state["prepared_bundle"] = None
    _reset_results()


# L'en-tête et la barre latérale sont remplis en fin de script,
# afin de refléter immédiatement les actions de l'exécution en cours.
header_slot = st.empty()


# ---------------------------------------------------------------------------
# NAVIGATION PAR ONGLETS
# ---------------------------------------------------------------------------
tab_data, tab_viz, tab_prep, tab_ml, tab_compare, tab_docs = st.tabs([
    "Données",
    "Exploration",
    "Préparation",
    "Modélisation",
    "Comparaison & export",
    "Documentation",
])


# ===========================================================================
# ONGLET 1 : ACQUISITION & DIAGNOSTIC QUALITÉ
# ===========================================================================
with tab_data:
    st.subheader("Source de données")
    src_mode = st.radio(
        "Mode d'acquisition",
        [
            "Fichier",
            "URL",
            "Saisie manuelle",
            "Jeux de démonstration",
        ],
        horizontal=True,
    )

    if src_mode == "Fichier":
        uploaded = st.file_uploader(
            "Fichier CSV, Excel, JSON, Parquet ou TSV (séparateur et encodage détectés automatiquement)",
            type=["csv", "xlsx", "xls", "json", "parquet", "tsv", "txt"],
        )
        if uploaded is not None:
            if st.button("Charger ce fichier", type="primary"):
                try:
                    df_loaded = load_dataset_from_bytes(uploaded.getvalue(), uploaded.name)
                    _set_new_dataset(df_loaded, uploaded.name)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erreur lors de la lecture du fichier : {exc}")

    elif src_mode == "URL":
        url_input = st.text_input(
            "URL directe vers un fichier CSV, JSON, Excel ou lien GitHub :",
            placeholder="https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
        )
        if st.button("Extraire les données depuis l'URL", type="primary"):
            try:
                with st.spinner("Téléchargement et analyse en cours..."):
                    df_url = extract_from_url(url_input)
                _set_new_dataset(df_url, url_input.split("/")[-1] or "Dataset URL")
                st.rerun()
            except Exception as exc:
                st.error(f"Impossible d'extraire depuis cette URL : {exc}")

    elif src_mode == "Saisie manuelle":
        sub_create1, sub_create2 = st.tabs(["Coller du texte (CSV / TSV / JSON)", "Éditeur de tableau interactif"])
        with sub_create1:
            sample_csv = "age,salaire,experience,ville,achete\n25,3200,2,Tanger,Non\n34,5400,7,Rabat,Oui\n45,7800,15,Casablanca,Oui\n29,,4,Tanger,Non\n52,9100,22,Rabat,Oui\n23,2800,1,Fes,Non"
            pasted_text = st.text_area("Collez vos données brutes :", value=sample_csv, height=170)
            if st.button("Valider les données collées", type="primary"):
                try:
                    df_pasted = parse_pasted_data(pasted_text)
                    _set_new_dataset(df_pasted, "Données saisies manuellement")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Format non reconnu : {exc}")

        with sub_create2:
            base_edit = st.session_state["raw_df"] if st.session_state["raw_df"] is not None else pd.DataFrame(
                {"feature_1": [1.2, 3.4, 2.1, 5.6], "feature_2": [10.0, 20.5, 15.0, 30.2], "categorie": ["A", "B", "A", "B"], "cible": [0, 1, 0, 1]}
            )
            edited_df = st.data_editor(base_edit, num_rows="dynamic", use_container_width=True)
            if st.button("Enregistrer ce tableau comme dataset actif", type="primary"):
                if edited_df.empty:
                    st.error("Le tableau est vide.")
                else:
                    _set_new_dataset(edited_df, "Tableau édité manuellement")
                    st.rerun()

    else:
        col_p1, col_p2, col_p3, col_p4 = st.columns([2, 1, 1, 1.3])
        preset_choice = col_p1.selectbox(
            "Dataset de démonstration :",
            [
                ("iris", "Iris (classification multiclasse)"),
                ("wine", "Wine Recognition (classification)"),
                ("breast_cancer", "Breast Cancer Wisconsin (classification binaire)"),
                ("diabetes", "Diabetes (régression)"),
                ("classification", "Synthétique : classification"),
                ("regression", "Synthétique : régression"),
                ("clustering", "Synthétique : clustering K-Means"),
            ],
            format_func=lambda x: x[1],
        )
        n_samp = col_p2.number_input("Échantillons", min_value=30, max_value=5000, value=250, step=50)
        n_feat = col_p3.number_input("Variables", min_value=2, max_value=30, value=5)
        inject_dirty = col_p4.checkbox("Ajouter des anomalies", value=False, help="Valeurs manquantes, valeurs aberrantes et doublons.")

        if st.button("Générer / Charger ce dataset", type="primary"):
            try:
                df_gen = generate_synthetic_dataset(
                    preset=preset_choice[0],
                    n_samples=int(n_samp),
                    n_features=int(n_feat),
                    inject_dirty_issues=inject_dirty,
                )
                _set_new_dataset(df_gen, preset_choice[1])
                st.rerun()
            except Exception as exc:
                st.error(f"Impossible de générer ce dataset : {exc}")

    # Diagnostic automatique si un dataset est chargé
    if st.session_state["raw_df"] is not None:
        df_curr: pd.DataFrame = st.session_state["raw_df"]
        st.divider()
        st.subheader("Audit de qualité")
        report = audit_dataframe(df_curr)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Observations", report.n_rows)
        m2.metric("Variables", report.n_cols)
        m3.metric("Valeurs manquantes", sum(report.missing_by_col.values()))
        m4.metric("Lignes dupliquées", report.duplicate_rows)
        m5.metric("Outliers (IQR)", sum(report.outliers_by_col.values()))

        if report.warnings:
            for w in report.warnings:
                st.warning(clean_text(w))
        else:
            st.success("Aucune anomalie structurelle majeure détectée.")

        col_prev, col_meta = st.columns([1.4, 1])
        with col_prev:
            st.markdown("**Aperçu des données brutes**")
            st.dataframe(df_curr.head(20), **FULL_WIDTH)
        with col_meta:
            st.markdown("**Profil par colonne**")
            meta_rows = []
            for c in df_curr.columns:
                meta_rows.append({
                    "Colonne": c,
                    "Type": str(df_curr[c].dtype),
                    "Manquants": f"{report.missing_by_col[c]} ({report.missing_pct_by_col[c]}%)",
                    "Uniques": int(df_curr[c].nunique(dropna=True)),
                    "Outliers": report.outliers_by_col.get(c, 0),
                })
            st.dataframe(pd.DataFrame(meta_rows), hide_index=True, **FULL_WIDTH)


# ===========================================================================
# ONGLET 2 : EXPLORATION VISUELLE DES DONNÉES
# ===========================================================================
with tab_viz:
    st.subheader("Analyse exploratoire")
    if st.session_state["raw_df"] is None:
        st.info("Chargez d'abord un jeu de données dans l'onglet **Données**.")
    else:
        df_v: pd.DataFrame = (
            st.session_state["prepared_bundle"]["df_clean"]
            if st.session_state["prepared_bundle"] is not None
            and st.checkbox("Visualiser sur les données nettoyées (onglet Préparation)", value=False)
            else st.session_state["raw_df"]
        )

        num_cols = df_v.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df_v.columns if c not in num_cols]

        chart_type = st.selectbox(
            "Type de graphique",
            [
                "Distribution univariée (Histogramme + KDE / Boîte à moustaches)",
                "Relation bivariée (Nuage de points / Scatter Plot)",
                "Matrice de corrélation (Heatmap)",
                "Analyse des variables catégorielles (Diagramme en barres)",
                "Matrice de dispersion multi-variables (Pairplot)",
            ],
        )

        if chart_type.startswith("Distribution"):
            if not num_cols:
                st.warning("Aucune variable numérique disponible.")
            else:
                col_sel = st.selectbox("Variable numérique :", num_cols)
                hue_sel = st.selectbox("Colorer par groupe (optionnel) :", ["Aucun"] + cat_cols)
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
                sns.histplot(
                    data=df_v,
                    x=col_sel,
                    hue=None if hue_sel == "Aucun" else hue_sel,
                    kde=True,
                    ax=axes[0],
                    palette=None if hue_sel == "Aucun" else "viridis",
                )
                axes[0].set_title(f"Distribution de {col_sel}")
                sns.boxplot(
                    data=df_v,
                    x=None if hue_sel == "Aucun" else hue_sel,
                    y=col_sel,
                    ax=axes[1],
                    hue=None if hue_sel == "Aucun" else hue_sel,
                    palette=None if hue_sel == "Aucun" else "Set2",
                )
                axes[1].set_title(f"Boîte à moustaches : {col_sel}")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        elif chart_type.startswith("Relation"):
            if len(num_cols) < 2:
                st.warning("Au moins 2 variables numériques sont nécessaires.")
            else:
                c1, c2, c3 = st.columns(3)
                x_var = c1.selectbox("Axe X :", num_cols, index=0)
                y_var = c2.selectbox("Axe Y :", num_cols, index=min(1, len(num_cols) - 1))
                color_var = c3.selectbox("Couleur (optionnel) :", ["Aucun"] + df_v.columns.tolist())
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                sns.scatterplot(
                    data=df_v,
                    x=x_var,
                    y=y_var,
                    hue=None if color_var == "Aucun" else color_var,
                    alpha=0.82,
                    s=55,
                    ax=ax,
                )
                ax.set_title(f"{y_var} en fonction de {x_var}")
                ax.grid(True, linestyle="--", alpha=0.4)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        elif chart_type.startswith("Matrice de corrélation"):
            if len(num_cols) < 2:
                st.warning("Au moins 2 variables numériques sont nécessaires.")
            else:
                corr = df_v[num_cols].corr()
                fig, ax = plt.subplots(figsize=(9, 6))
                sns.heatmap(corr, annot=len(num_cols) <= 12, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
                ax.set_title("Matrice des corrélations (Pearson)")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        elif chart_type.startswith("Analyse des variables catégorielles"):
            if not cat_cols:
                st.info("Aucune variable catégorielle détectée dans ce dataset.")
            else:
                cat_sel = st.selectbox("Variable catégorielle :", cat_cols)
                top_counts = df_v[cat_sel].fillna("Manquant").value_counts().head(20)
                fig, ax = plt.subplots(figsize=(8.5, 4.2))
                sns.barplot(x=top_counts.values, y=top_counts.index.astype(str), color="#2563eb", ax=ax)
                ax.set_title(f"Répartition des modalités : {cat_sel}")
                ax.set_xlabel("Effectif")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        else:
            if len(num_cols) < 2:
                st.warning("Au moins 2 variables numériques sont nécessaires.")
            else:
                chosen_cols = st.multiselect("Sélectionnez 2 à 5 variables :", num_cols, default=num_cols[: min(4, len(num_cols))])
                hue_p = st.selectbox("Variable de classe (optionnel) :", ["Aucun"] + cat_cols)
                if len(chosen_cols) >= 2:
                    plot_cols = chosen_cols + ([hue_p] if hue_p != "Aucun" else [])
                    g = sns.pairplot(df_v[plot_cols].dropna().head(400), hue=None if hue_p == "Aucun" else hue_p, corner=True)
                    st.pyplot(g.fig)
                    plt.close(g.fig)


# ===========================================================================
# ONGLET 3 : NETTOYAGE & PRÉPARATION DES DONNÉES
# ===========================================================================
with tab_prep:
    st.subheader("Nettoyage, imputation et normalisation")
    if st.session_state["raw_df"] is None:
        st.info("Chargez d'abord un jeu de données dans l'onglet **Données**.")
    else:
        df_raw: pd.DataFrame = st.session_state["raw_df"]
        all_cols = df_raw.columns.tolist()

        col_t1, col_t2 = st.columns([1.2, 1.8])
        target_choice = col_t1.selectbox(
            "Variable cible (y). Choisir « Aucune » pour le clustering",
            ["Aucune (Non supervisé)"] + all_cols,
            index=len(all_cols),
        )
        resolved_target = None if target_choice.startswith("Aucune") else target_choice
        candidate_features = [c for c in all_cols if c != resolved_target]
        selected_feats = col_t2.multiselect(
            "Variables explicatives (X)",
            candidate_features,
            default=candidate_features,
        )

        with st.expander("Paramètres de nettoyage et de transformation", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**1. Structure & Anomalies**")
                drop_dups = st.checkbox("Supprimer les doublons", value=True)
                drop_const = st.checkbox("Supprimer colonnes constantes", value=True)
                drop_nan_cols = st.checkbox("Supprimer colonnes 100% vides", value=True)
                drop_ids = st.checkbox("Supprimer colonnes ID détectées", value=True)
                coerce_num = st.checkbox("Convertir nombres texte (ex: 12,5 €)", value=True)
                extract_dt = st.checkbox("Extraire année/mois/jour des dates", value=True)

            with c2:
                st.markdown("**2. Valeurs Manquantes & Outliers**")
                num_imp = st.selectbox(
                    "Imputation numérique :",
                    ["median", "mean", "knn", "zero", "drop_rows"],
                    format_func=lambda x: {
                        "median": "Médiane (robuste)",
                        "mean": "Moyenne",
                        "knn": "KNN Imputer (plus proches voisins)",
                        "zero": "Remplacer par 0",
                        "drop_rows": "Supprimer les lignes incomplètes",
                    }[x],
                )
                cat_imp = st.selectbox(
                    "Imputation catégorielle :",
                    ["most_frequent", "constant_unknown", "drop_rows"],
                    format_func=lambda x: {
                        "most_frequent": "Valeur la plus fréquente (Mode)",
                        "constant_unknown": "Catégorie 'Inconnu'",
                        "drop_rows": "Supprimer les lignes incomplètes",
                    }[x],
                )
                out_strat = st.selectbox(
                    "Gestion des valeurs aberrantes :",
                    ["none", "clip_iqr", "clip_zscore", "remove_iqr"],
                    format_func=lambda x: {
                        "none": "Conserver telles quelles",
                        "clip_iqr": "Winsorisation (Écrêtage IQR)",
                        "clip_zscore": "Écrêtage Z-Score",
                        "remove_iqr": "Supprimer les lignes aberrantes (IQR)",
                    }[x],
                )

            with c3:
                st.markdown("**3. Encodage & Mise à l'échelle**")
                enc_strat = st.selectbox(
                    "Encodage catégoriel :",
                    ["onehot", "ordinal"],
                    format_func=lambda x: "One-Hot Encoding (recommandé)" if x == "onehot" else "Encodage Ordinal (0, 1, 2...)",
                )
                scale_strat = st.selectbox(
                    "Normalisation / Standardisation :",
                    ["standard", "minmax", "robust", "none"],
                    format_func=lambda x: {
                        "standard": "StandardScaler (Z-score : μ=0, σ=1)",
                        "minmax": "MinMaxScaler ([0, 1])",
                        "robust": "RobustScaler (Médiane & IQR)",
                        "none": "Aucune normalisation",
                    }[x],
                )

        if st.button("Exécuter la préparation des données", type="primary", **FULL_WIDTH):
            try:
                cfg = PreprocessingConfig(
                    drop_duplicates=drop_dups,
                    drop_constant_cols=drop_const,
                    drop_all_nan_cols=drop_nan_cols,
                    drop_id_cols=drop_ids,
                    selected_features=selected_feats,
                    target_col=resolved_target,
                    numeric_imputation=num_imp,  # type: ignore
                    categorical_imputation=cat_imp,  # type: ignore
                    outlier_strategy=out_strat,  # type: ignore
                    encoding_strategy=enc_strat,  # type: ignore
                    scaling_strategy=scale_strat,  # type: ignore
                    extract_datetime_features=extract_dt,
                    force_numeric_coercion=coerce_num,
                )
                bundle = clean_and_prepare_data(df_raw, cfg)
                st.session_state["prepared_bundle"] = bundle
                st.session_state["last_result"] = None
                st.success("Préparation terminée. Les données sont prêtes pour la modélisation.")
            except Exception as exc:
                st.error(f"Erreur durant le prétraitement : {exc}")

        if st.session_state["prepared_bundle"] is not None:
            b = st.session_state["prepared_bundle"]
            st.divider()
            c_log, c_df = st.columns([1, 1.5])
            with c_log:
                st.markdown("**Journal des transformations**")
                if b["logs"]:
                    for item in b["logs"]:
                        st.markdown(f"- {clean_text(item)}")
                else:
                    st.info("Aucune modification nécessaire : les données étaient déjà propres.")
                st.caption(f"Dimensions : {b['initial_shape']} → {b['final_shape']}")
            with c_df:
                st.markdown("**Données transformées**")
                st.dataframe(b["df_clean"].head(15), **FULL_WIDTH)


# ===========================================================================
# ONGLET 4 : ENTRAÎNEMENT & ÉVALUATION DES MODÈLES ML
# ===========================================================================
with tab_ml:
    st.subheader("Entraînement et évaluation")

    if st.session_state["raw_df"] is None:
        st.info("Chargez d'abord un jeu de données dans l'onglet **Données**.")
    else:
        # Auto-préparation par défaut si l'utilisateur va directement sur l'onglet ML
        if st.session_state["prepared_bundle"] is None:
            try:
                st.session_state["prepared_bundle"] = clean_and_prepare_data(
                    st.session_state["raw_df"],
                    PreprocessingConfig(target_col=st.session_state["raw_df"].columns[-1]),
                )
                st.session_state["auto_prepared"] = st.session_state["prepared_bundle"]
            except Exception as exc:
                st.error(f"La préparation automatique a échoué : {exc}. Configurez-la dans l'onglet **Préparation**.")

    bundle = st.session_state["prepared_bundle"]
    if bundle is not None:
        if bundle is st.session_state.get("auto_prepared"):
            st.info(
                f"Préparation automatique appliquée (cible : **{st.session_state['raw_df'].columns[-1]}**). "
                "Elle se personnalise dans l'onglet **Préparation**."
            )
        X_ready: pd.DataFrame = bundle["X"]
        y_ready: pd.Series | None = bundle["y"]

        # Détection intelligente du type de problème recommandé
        if y_ready is None:
            recommended_task = "clustering"
        elif bundle["target_classes"] is not None or y_ready.nunique() <= 15:
            recommended_task = "classification"
        else:
            recommended_task = "regression"

        col_m1, col_m2 = st.columns([1.1, 1.4])
        with col_m1:
            task_filter = st.selectbox(
                "Famille d'apprentissage",
                ["classification", "regression", "clustering"],
                index=["classification", "regression", "clustering"].index(recommended_task),
                format_func=TASK_LABELS.get,
            )

        available_models = [k for k, spec in MODEL_CATALOG.items() if spec.task_type == task_filter]
        with col_m2:
            selected_model_key = st.selectbox(
                "Algorithme",
                available_models,
                format_func=lambda k: clean_text(MODEL_CATALOG[k].display_name),
            )

        spec = MODEL_CATALOG[selected_model_key]
        model_label = clean_text(spec.display_name)

        st.caption(clean_text(spec.description))

        # Hyperparamètres dynamiques
        st.markdown("#### Hyperparamètres et validation")
        hp_values: dict[str, Any] = {}
        hp_cols = st.columns(max(1, len(spec.hyperparams_schema)))
        for idx, (hp_name, hp_cfg) in enumerate(spec.hyperparams_schema.items()):
            with hp_cols[idx % len(hp_cols)]:
                if hp_cfg["type"] == "bool":
                    hp_values[hp_name] = st.checkbox(clean_text(hp_cfg["label"]), value=hp_cfg["default"], key=f"hp_{selected_model_key}_{hp_name}")
                elif hp_cfg["type"] == "int":
                    hp_values[hp_name] = st.slider(
                        clean_text(hp_cfg["label"]),
                        min_value=int(hp_cfg["min"]),
                        max_value=int(hp_cfg["max"]),
                        value=int(hp_cfg["default"]),
                        key=f"hp_{selected_model_key}_{hp_name}",
                    )
                elif hp_cfg["type"] == "float":
                    hp_values[hp_name] = st.number_input(
                        clean_text(hp_cfg["label"]),
                        min_value=float(hp_cfg["min"]),
                        max_value=float(hp_cfg["max"]),
                        value=float(hp_cfg["default"]),
                        format="%.4f",
                        key=f"hp_{selected_model_key}_{hp_name}",
                    )
                elif hp_cfg["type"] == "select":
                    opts = hp_cfg["options"]
                    hp_values[hp_name] = st.selectbox(
                        clean_text(hp_cfg["label"]),
                        opts,
                        index=opts.index(hp_cfg["default"]),
                        key=f"hp_{selected_model_key}_{hp_name}",
                    )

        val_c1, val_c2, val_c3 = st.columns(3)
        test_ratio = val_c1.slider("Taille du jeu de test (%)", 10, 40, 20, step=5) / 100.0
        cv_k = val_c2.selectbox("Validation croisée (K-Fold)", [0, 3, 5, 10], format_func=lambda k: "Désactivée" if k == 0 else f"{k}-Fold Cross-Validation")
        seed = val_c3.number_input("Graine aléatoire (Random State)", min_value=0, max_value=9999, value=42)

        if st.button(f"Entraîner et évaluer : {model_label}", type="primary", **FULL_WIDTH):
            try:
                with st.spinner("Entraînement en cours..."):
                    run_res = execute_model(
                        model_key=selected_model_key,
                        X=X_ready,
                        y=y_ready,
                        params=hp_values,
                        test_size=test_ratio,
                        cv_folds=int(cv_k),
                        random_state=int(seed),
                        target_classes=bundle["target_classes"],
                    )
                st.session_state["last_result"] = run_res
                st.session_state["run_history"].append(run_res)
                st.session_state["export_zip"] = None
                st.success("Entraînement terminé.")
            except Exception as exc:
                st.error(f"Impossible d'exécuter ce modèle sur la configuration actuelle : {exc}")

        # Affichage des résultats du dernier modèle exécuté
        last_res: UnifiedRunResult | None = st.session_state["last_result"]
        if last_res is not None:
            st.divider()
            st.markdown(f"### Résultats : {clean_text(last_res.model_name)}")

            metrics_dict = last_res.evaluation.metrics
            if metrics_dict:
                m_cols = st.columns(min(4, len(metrics_dict)))
                for idx, (m_name, m_val) in enumerate(metrics_dict.items()):
                    value = f"{m_val:.4f}" if isinstance(m_val, (int, float, np.number)) else str(m_val)
                    m_cols[idx % len(m_cols)].metric(clean_text(m_name).upper(), value)

            if last_res.cv_scores:
                st.info(
                    f"**Validation croisée ({len(last_res.cv_scores)}-Fold) :** "
                    f"moyenne `{np.mean(last_res.cv_scores):.4f}` (± `{np.std(last_res.cv_scores):.4f}`). "
                    f"Scores : {', '.join(f'{v:.4f}' for v in last_res.cv_scores)}"
                )

            if last_res.figures:
                fig_cols = st.columns(min(2, len(last_res.figures)))
                for idx, fig_obj in enumerate(last_res.figures.values()):
                    with fig_cols[idx % len(fig_cols)]:
                        st.pyplot(fig_obj)

            for tbl_title, tbl_df in last_res.extra_tables.items():
                st.markdown(f"**{clean_text(tbl_title)}**")
                st.dataframe(tbl_df, **FULL_WIDTH)

            st.markdown("**Aperçu des prédictions**")
            st.dataframe(last_res.predictions_df.head(20), **FULL_WIDTH)


# ===========================================================================
# ONGLET 5 : COMPARATEUR MULTI-MODÈLES & EXPORTATION
# ===========================================================================
with tab_compare:
    st.subheader("Comparaison des performances")
    history: list[UnifiedRunResult] = st.session_state["run_history"]

    if not history:
        st.info("Entraînez au moins un modèle dans l'onglet **Modélisation** pour comparer et exporter.")
    else:
        comp_rows = []
        for idx, item in enumerate(history, start=1):
            comp_rows.append({
                "Exécution": idx,
                "Modèle": clean_text(item.model_name),
                "Tâche": TASK_LABELS.get(item.task_type, item.task_type),
                **{
                    k: round(v, 4) if isinstance(v, (int, float, np.number)) else v
                    for k, v in item.evaluation.metrics.items()
                },
            })
        df_comp = pd.DataFrame(comp_rows)
        st.dataframe(df_comp, hide_index=True, **FULL_WIDTH)

        if st.button("Réinitialiser l'historique"):
            _reset_results()
            st.rerun()

        st.divider()
        st.markdown("### Export")
        sel_idx = st.selectbox(
            "Exécution à exporter",
            range(len(history)),
            index=len(history) - 1,
            format_func=lambda i: f"Exécution {i + 1} : {clean_text(history[i].model_name)}",
        )
        chosen_run = history[sel_idx]

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            if st.button("Enregistrer dans le dossier local outputs/", **FULL_WIDTH):
                try:
                    run_dir = create_run_folder(base_dir="outputs", prefix=chosen_run.model_key)
                    export_evaluation_report(chosen_run.evaluation, run_dir, filename_stem=f"{chosen_run.model_key}_metrics")
                    export_predictions_table(chosen_run.predictions_df, run_dir, filename_stem=f"{chosen_run.model_key}_predictions")
                    export_model(chosen_run.pipeline, run_dir, filename_stem=f"{chosen_run.model_key}_pipeline")
                    export_figures(chosen_run.figures, run_dir, close_after=False)
                    st.success(f"Fichiers exportés dans : `{run_dir}`")
                except Exception as exc:
                    st.error(f"Échec de l'export : {exc}")

        with c_exp2:
            # L'archive est générée à la demande, dans un dossier temporaire propre à chaque export.
            if st.button("Préparer l'archive ZIP", type="primary", **FULL_WIDTH):
                try:
                    zip_buf = io.BytesIO()
                    with tempfile.TemporaryDirectory() as tmp:
                        tmp_dir = Path(tmp)
                        rep_paths = export_evaluation_report(chosen_run.evaluation, tmp_dir, filename_stem="metrics")
                        pred_paths = export_predictions_table(chosen_run.predictions_df, tmp_dir, filename_stem="predictions", export_excel=True)
                        mod_path = export_model(chosen_run.pipeline, tmp_dir, filename_stem="model_pipeline")
                        fig_paths = export_figures(chosen_run.figures, tmp_dir, close_after=False)
                        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                            for p in [*rep_paths.values(), *pred_paths.values(), mod_path, *fig_paths.values()]:
                                zf.write(p, arcname=p.name)
                    st.session_state["export_zip"] = (sel_idx, zip_buf.getvalue())
                except Exception as exc:
                    st.error(f"Échec de la génération de l'archive : {exc}")

            archive = st.session_state["export_zip"]
            if archive is not None and archive[0] == sel_idx:
                st.download_button(
                    label="Télécharger l'archive ZIP",
                    data=archive[1],
                    file_name=f"export_{chosen_run.model_key}.zip",
                    mime="application/zip",
                    **FULL_WIDTH,
                )


# ===========================================================================
# ONGLET 6 : DOCUMENTATION
# ===========================================================================
with tab_docs:
    st.subheader("Guide d'utilisation")
    st.markdown(
        """
        1. **Données :** importez un fichier (`CSV`, `Excel`, `JSON`, `Parquet`), saisissez un tableau, extrayez depuis une URL ou chargez un jeu de démonstration. L'audit détecte les valeurs manquantes, doublons, colonnes constantes et valeurs aberrantes.
        2. **Exploration :** inspectez les distributions, corrélations et relations entre variables.
        3. **Préparation :** choisissez la variable cible `y` (ou *Aucune* pour le clustering), puis configurez l'imputation, les valeurs aberrantes, l'encodage et la normalisation.
        4. **Modélisation :** sélectionnez un algorithme, ajustez les hyperparamètres, activez la validation croisée et analysez les résultats.
        5. **Comparaison & export :** comparez les exécutions et exportez le modèle (`.joblib`), les prédictions (`.csv`/`.xlsx`), les métriques (`.json`) et les graphiques (`.png`).
        """
    )
    st.divider()
    st.markdown(f"### Fiches des algorithmes ({len(MODEL_CATALOG)})")
    for spec in MODEL_CATALOG.values():
        with st.expander(clean_text(spec.display_name)):
            st.markdown(clean_text(spec.tutorial))


# ===========================================================================
# EN-TÊTE & BARRE LATÉRALE (rendus après les actions de la page)
# ===========================================================================
raw_df = st.session_state["raw_df"]
prep = st.session_state["prepared_bundle"]
runs = len(st.session_state["run_history"])
dims = f"{raw_df.shape[0]:,} × {raw_df.shape[1]}".replace(",", " ") if raw_df is not None else "-"

header_slot.markdown(
    f"""
    <div class="app-header">
        <div>
            <h1>IDIA ML Studio</h1>
            <p>Plateforme d'analyse de données et de machine learning</p>
        </div>
        <div class="chips">
            <div class="chip"><span>Dimensions</span><b>{dims}</b></div>
            <div class="chip"><span>Préparation</span><b>{"Terminée" if prep is not None else "En attente"}</b></div>
            <div class="chip"><span>Exécutions</span><b>{runs}</b></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _step(number: int, title: str, detail: str, done: bool) -> str:
    state = "step done" if done else "step"
    return f'<div class="{state}"><i>{number}</i><div><b>{title}</b><small>{html.escape(detail)}</small></div></div>'


with st.sidebar:
    steps = [
        _step(1, "Données", st.session_state["dataset_name"], raw_df is not None),
        _step(2, "Préparation", f"{prep['final_shape'][0]} × {prep['final_shape'][1]}" if prep is not None else "En attente", prep is not None),
        _step(3, "Modélisation", f"{runs} exécution(s)" if runs else "Aucun modèle entraîné", runs > 0),
    ]
    st.markdown(
        '<div class="brand">IDIA ML Studio</div><div class="brand-sub">Data Science Workspace</div>'
        '<div class="side-title">Progression</div>' + "".join(steps),
        unsafe_allow_html=True,
    )
