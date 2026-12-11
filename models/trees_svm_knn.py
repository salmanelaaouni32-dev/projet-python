from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from evaluation.metrics_plots import (
    EvaluationResult,
    evaluate_classification,
    plot_confusion_matrix_fig,
)

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelRunOutput:
    pipeline: Any
    evaluation: EvaluationResult
    figures: dict[str, plt.Figure]
    y_test: np.ndarray
    y_pred: np.ndarray


class DecisionTreeModel:
    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int = 6,
        min_samples_split: int = 2,
        random_state: int = 42,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        test_size: float = 0.2,
    ) -> ModelRunOutput:

        # 1. Séparation des données
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # 2. Création du modèle
        model = DecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )

        # 3. Entraînement
        model.fit(X_train, y_train)

        # 4. Prédiction
        y_pred = model.predict(X_test)

        # 5. Évaluation
        evaluation = evaluate_classification(
            y_true=y_test,
            y_pred=y_pred,
            model_name="Arbre de Décision",
        )

        # 6. Graphiques
        figures = {}

        figures["confusion_matrix"] = plot_confusion_matrix_fig(
            y_true=y_test,
            y_pred=y_pred,
            title="Arbre de Décision — Matrice de confusion",
        )

        # 7. Visualisation de l'arbre
        fig_tree, ax = plt.subplots(figsize=(18, 10))

        plot_tree(
            model,
            feature_names=X.columns,
            class_names=[str(c) for c in model.classes_],
            filled=True,
            rounded=True,
            ax=ax,
        )

        ax.set_title("Arbre de Décision")
        fig_tree.tight_layout()

        figures["decision_tree"] = fig_tree

        # 8. Retour des résultats
        return ModelRunOutput(
            pipeline=model,
            evaluation=evaluation,
            figures=figures,
            y_test=np.asarray(y_test),
            y_pred=np.asarray(y_pred),
        )



class RandomForestModel:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        test_size: float = 0.2,
    ) -> ModelRunOutput:

        # 1. Séparation des données
        stratify_option = y if len(np.unique(y)) >= 2 and np.unique(y, return_counts=True)[1].min() >= 2 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_option,
        )

        # 2. Création du modèle
        model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )

        # 3. Entraînement
        model.fit(X_train, y_train)

        # 4. Prédiction
        y_pred = model.predict(X_test)

        # 5. Évaluation
        evaluation = evaluate_classification(
            y_true=y_test,
            y_pred=y_pred,
            model_name="Random Forest",
        )

        # 6. Graphiques
        figures = {}

        figures["confusion_matrix"] = plot_confusion_matrix_fig(
            y_true=y_test,
            y_pred=y_pred,
            title="Random Forest — Matrice de confusion",
        )

        # 7. Importance des variables
        importances = pd.Series(
            model.feature_importances_,
            index=X.columns,
        ).sort_values(ascending=True)

        fig_importance, ax = plt.subplots(figsize=(10, 6))

        importances.plot(kind="barh", ax=ax)

        ax.set_title("Random Forest — Importance des variables")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Variables")

        fig_importance.tight_layout()

        figures["feature_importance"] = fig_importance

        # 8. Retour des résultats
        return ModelRunOutput(
            pipeline=model,
            evaluation=evaluation,
            figures=figures,
            y_test=np.asarray(y_test),
            y_pred=np.asarray(y_pred),
        )



class SVMModel:
    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        random_state: int = 42,
    ):
        self.kernel = kernel
        self.C = C
        self.random_state = random_state

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        test_size: float = 0.2,
    ) -> ModelRunOutput:

        # 1. Séparation des données
        class_counts = np.unique(y, return_counts=True)[1]

        stratify_option = (
            y if len(class_counts) >= 2 and class_counts.min() >= 2
            else None
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_option,
        )

        # 2. Création du pipeline
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel=self.kernel,
                C=self.C,
                probability=True,
                random_state=self.random_state,
            )),
        ])

        # 3. Entraînement
        model.fit(X_train, y_train)

        # 4. Prédiction
        y_pred = model.predict(X_test)

        # 5. Évaluation
        evaluation = evaluate_classification(
            y_true=y_test,
            y_pred=y_pred,
            model_name="SVM",
        )

        # 6. Graphiques
        figures = {}

        figures["confusion_matrix"] = plot_confusion_matrix_fig(
            y_true=y_test,
            y_pred=y_pred,
            title="SVM — Matrice de confusion",
        )

        # 7. Retour des résultats
        return ModelRunOutput(
            pipeline=model,
            evaluation=evaluation,
            figures=figures,
            y_test=np.asarray(y_test),
            y_pred=np.asarray(y_pred),
        )
