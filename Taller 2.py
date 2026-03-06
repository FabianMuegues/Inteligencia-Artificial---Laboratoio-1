import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Leer archivo
df = pd.read_csv(
    "Tasa de cambio del peso colombiano.csv",
    index_col=0
)

# Convertir índice a fecha
df.index = pd.to_datetime(df.index)

# Renombrar columna
df.columns = ["TRM"]

# Ordenar por fecha (índice)
df = df.sort_index()

# Crear variable temporal
df["t"] = np.arange(1, len(df)+1)

print(df.head())
print(df.info())

# Estadísticos
media = df["TRM"].mean()
varianza = df["TRM"].var()
desviacion = df["TRM"].std()

print("Media:", media)
print("Varianza:", varianza)
print("Desviación estándar:", desviacion)

# Gráfica (usar índice como eje X)
plt.figure(figsize=(10,5))
plt.plot(df.index, df["TRM"])
plt.title("Serie Temporal TRM")
plt.xlabel("Fecha")
plt.ylabel("Valor TRM")
plt.grid()
plt.show()

# División 80-20
train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

X_train = train["t"].values
y_train = train["TRM"].values

X_test = test["t"].values
y_test = test["TRM"].values
plt.figure(figsize=(10,5))
plt.plot(df.index, df["TRM"])
plt.title("Serie Temporal TRM")
plt.xlabel("Fecha")
plt.ylabel("Valor TRM")
plt.grid()
plt.savefig("serie_trm.png")

# ===== REGRESIÓN LINEAL ANALÍTICA =====

x_mean = X_train.mean()
y_mean = y_train.mean()

beta1 = ((X_train - x_mean) @ (y_train - y_mean)) / ((X_train - x_mean) @ (X_train - x_mean))
beta0 = y_mean - beta1 * x_mean

print("beta0:", beta0)
print("beta1:", beta1)

# Predicciones
y_pred_train = beta0 + beta1 * X_train
y_pred_test = beta0 + beta1 * X_test

# MSE
mse_train = np.mean((y_train - y_pred_train)**2)
mse_test = np.mean((y_test - y_pred_test)**2)

print("MSE train:", mse_train)
print("MSE test:", mse_test)
# Escalar X_train
X_train_scaled = (X_train - X_train.mean()) / X_train.std()
# ===== GRADIENTE DESCENDENTE CORREGIDO =====

beta0_gd = 0
beta1_gd = 0

alpha = 0.01
epochs = 1000

n = len(X_train_scaled)
errors = []

for _ in range(epochs):
    
    y_pred = beta0_gd + beta1_gd * X_train_scaled
    
    d_beta0 = (-2/n) * np.sum(y_train - y_pred)
    d_beta1 = (-2/n) * np.sum((y_train - y_pred) * X_train_scaled)
    
    beta0_gd -= alpha * d_beta0
    beta1_gd -= alpha * d_beta1
    
    mse = np.mean((y_train - y_pred)**2)
    errors.append(mse)

print("Beta0 GD:", beta0_gd)
print("Beta1 GD:", beta1_gd)
# MSE final GD
y_pred_gd = beta0_gd + beta1_gd * X_train_scaled
mse_gd = np.mean((y_train - y_pred_gd)**2)

print("MSE GD:", mse_gd)
print("MSE Analítico:", mse_train)
def polynomial_features(X, degree):
    X_poly = np.ones((len(X), 1))
    for d in range(1, degree + 1):
        X_poly = np.hstack((X_poly, X.reshape(-1,1)**d))
    return X_poly
def fit_normal_equation(X, y):
    return np.linalg.inv(X.T @ X) @ X.T @ y
degree_5 = 5

X_train_5 = polynomial_features(X_train, degree_5)
X_test_5 = polynomial_features(X_test, degree_5)

beta_5 = fit_normal_equation(X_train_5, y_train)

y_train_pred_5 = X_train_5 @ beta_5
y_test_pred_5 = X_test_5 @ beta_5

mse_train_5 = np.mean((y_train - y_train_pred_5)**2)
mse_test_5 = np.mean((y_test - y_test_pred_5)**2)

print("Grado 5 - MSE train:", mse_train_5)
print("Grado 5 - MSE test:", mse_test_5)
degree_15 = 15

X_train_15 = polynomial_features(X_train, degree_15)
X_test_15 = polynomial_features(X_test, degree_15)

beta_15 = fit_normal_equation(X_train_15, y_train)

y_train_pred_15 = X_train_15 @ beta_15
y_test_pred_15 = X_test_15 @ beta_15

mse_train_15 = np.mean((y_train - y_train_pred_15)**2)
mse_test_15 = np.mean((y_test - y_test_pred_15)**2)

print("Grado 15 - MSE train:", mse_train_15)
print("Grado 15 - MSE test:", mse_test_15)
def fit_ridge(X, y, lamb):
    n_features = X.shape[1]
    I = np.eye(n_features)
    return np.linalg.inv(X.T @ X + lamb * I) @ X.T @ y
lambda_val = 1e5  # puedes probar 1e3, 1e4, 1e5

beta_ridge = fit_ridge(X_train_15, y_train, lambda_val)

y_train_ridge = X_train_15 @ beta_ridge
y_test_ridge = X_test_15 @ beta_ridge

mse_train_ridge = np.mean((y_train - y_train_ridge)**2)
mse_test_ridge = np.mean((y_test - y_test_ridge)**2)

print("Ridge grado 15")
print("MSE train:", mse_train_ridge)
print("MSE test:", mse_test_ridge)