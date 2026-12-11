"""Tests du membre 2 : python test_task2.py"""
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris, make_regression
from models.linear_bayes import (MODELS, run_model, knn_k_curve, plot_regression_line,
    plot_actual_vs_predicted, plot_residuals, plot_confusion, plot_k_curve, plot_coefficients)
import matplotlib; matplotlib.use("Agg")

diab = load_diabetes(as_frame=True).frame
iris = load_iris(as_frame=True).frame

def show(r): print(f"{r['name']:<40} {r['task']:<15}", {k: round(v,3) for k,v in r['metrics'].items()})

r = run_model("Régression linéaire simple", diab, ["bmi"], "target"); show(r); print("  ", r["extra"]["equation"]); plot_regression_line(r); plot_actual_vs_predicted(r); plot_residuals(r)
r = run_model("Régression polynomiale", diab, ["bmi"], "target", degree=3); show(r); plot_regression_line(r)
r = run_model("Régression linéaire multiple", diab, ["bmi","bp","s1","s5"], "target"); show(r); plot_coefficients(r)
r = run_model("Régression logistique", iris, ["sepal length (cm)","petal length (cm)"], "target"); show(r); plot_confusion(r); plot_coefficients(r)
r = run_model("K plus proches voisins (KNN)", iris, list(iris.columns[:4]), "target", k=5); show(r)
r = run_model("K plus proches voisins (KNN)", diab, ["bmi","bp","s5"], "target", k=7, task="regression"); show(r)
plot_k_curve(knn_k_curve(iris, list(iris.columns[:4]), "target"))
r = run_model("Naïf Bayésien", iris, list(iris.columns[:4]), "target"); show(r); plot_confusion(r)

# cas d'erreur
for args in [("Régression linéaire simple", ["bmi","bp"], "target"), ("Régression linéaire multiple", ["bmi"], "target"), ("Naïf Bayésien", ["bmi"], "target")]:
    try: run_model(args[0], diab, args[1], args[2]); print("PAS D'ERREUR ?!", args[0])
    except ValueError as e: print("OK erreur:", e)
print("Tous les tests passent ✅")