import matplotlib; matplotlib.use("Agg")
from sklearn.datasets import load_diabetes, load_iris
from models.registry import execute_model, get_implementation_status

for k, v in get_implementation_status().items():
    print(k, "->", v["source_label"])

diab = load_diabetes(as_frame=True).frame
iris = load_iris(as_frame=True).frame

r = execute_model("linear_regression", diab[["bmi"]], diab["target"])
print(r.source_backend, r.evaluation)
r = execute_model("linear_regression", diab[["bmi", "bp", "s5"]], diab["target"])
r = execute_model("polynomial_regression", diab[["bmi"]], diab["target"], params={"degree": 3})
r = execute_model("logistic_regression", iris.iloc[:, :4], iris["target"])
r = execute_model("naive_bayes", iris.iloc[:, :4], iris["target"])
print("Registre OK ✅")