import sys
import pandas
import numpy
import sklearn
import xgboost
import matplotlib
import seaborn
import mlflow

print("DEMANDIQ ENVIRONMENT CHECK")
print("=" * 40)

print("Python:", sys.executable)
print("Pandas:", pandas.__version__)
print("NumPy:", numpy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", seaborn.__version__)
print("MLflow:", mlflow.__version__)

print("\nALL SYSTEMS READY!")