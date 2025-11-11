import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from google.colab import drive
import os, math

if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

file_path = '/content/drive/MyDrive/Ensemble Model/DailyDelhiClimate.csv'
assert os.path.exists(file_path), "File not found"

df = pd.read_csv(file_path)
if "date" in df.columns: df = df.drop("date", axis=1)
X = df.drop("meantemp", axis=1)
y = df["meantemp"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

class SimpleELM:
    def __init__(self, n_hidden=94, activation="sigmoid", random_state=42):
        self.n_hidden, self.activation, self.random_state = n_hidden, activation, random_state
    def _act(self, x):
        if self.activation == "sigmoid": return 1/(1+np.exp(-x))
        if self.activation == "tanh": return np.tanh(x)
        return np.maximum(0, x)
    def fit(self, X, y):
        rs = np.random.RandomState(self.random_state)
        self.W, self.b = rs.normal(size=(X.shape[1], self.n_hidden)), rs.normal(size=(self.n_hidden,))
        H = self._act(X @ self.W + self.b)
        self.beta = np.linalg.pinv(H) @ y.reshape(-1, 1)
        return self
    def predict(self, X):
        H = self._act(X @ self.W + self.b)
        return (H @ self.beta).ravel()

def make_rbf_model():
    return make_pipeline(RBFSampler(gamma=1.0, n_components=300, random_state=42), Ridge())

def train_base_models(X_tr, y_tr):
    elm = SimpleELM(n_hidden=94, activation="sigmoid", random_state=42).fit(X_tr, y_tr)
    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42, verbosity=0).fit(X_tr, y_tr)
    mlp = MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000, random_state=42).fit(X_tr, y_tr)
    rbf = make_rbf_model().fit(X_tr, y_tr)
    return {"ELM": elm, "XGB": xgb, "MLP": mlp, "RBF": rbf}

def preds_dict(models, X):
    return {name: m.predict(X) for name, m in models.items()}

X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=1)
base_models = train_base_models(X_tr_sub, y_tr_sub)
val_preds = preds_dict(base_models, X_val)
val_rmse = {k: np.sqrt(mean_squared_error(y_val, v)) for k, v in val_preds.items()}
weights_inv = {k: 1 / (v + 1e-12) for k, v in val_rmse.items()}
sum_inv = sum(weights_inv.values())
weights = {k: w / sum_inv for k, w in weights_inv.items()}

base_models_full = train_base_models(X_train, y_train)
test_preds = preds_dict(base_models_full, X_test)
avg_pred = np.mean(np.column_stack(list(test_preds.values())), axis=1)
wavg_pred = np.sum(np.column_stack([test_preds[k] * weights[k] for k in test_preds]), axis=1)

def report(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:<30} | RMSE: {rmse:8.4f} | R²: {r2:6.4f}")
    return {"name": name, "rmse": rmse, "r2": r2}

print("\n──────────────────────────────────────────────")
print("Ensemble & Base Model Performance")
print("──────────────────────────────────────────────")

results = []
results.append(report(y_test, avg_pred, "Simple Average Ensemble"))
results.append(report(y_test, wavg_pred, "Weighted Average Ensemble"))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
model_names = sorted(base_models_full.keys())
meta_train = np.zeros((X_train.shape[0], len(model_names)))
meta_test = np.zeros((X_test.shape[0], len(model_names)))

for i, name in enumerate(model_names):
    meta_test_fold = np.zeros((X_test.shape[0], kf.get_n_splits()))
    oof = np.zeros((X_train.shape[0],))
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr_f, X_val_f = X_train[tr_idx], X_train[val_idx]
        y_tr_f, y_val_f = y_train[tr_idx], y_train[val_idx]
        if name == "ELM": m = SimpleELM(n_hidden=94, activation="sigmoid", random_state=42 + fold_idx)
        elif name == "XGB": m = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42, verbosity=0)
        elif name == "MLP": m = MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000, random_state=42 + fold_idx)
        else: m = make_rbf_model()
        m.fit(X_tr_f, y_tr_f)
        oof[val_idx] = m.predict(X_val_f)
        meta_test_fold[:, fold_idx] = m.predict(X_test)
    meta_train[:, i] = oof
    meta_test[:, i] = meta_test_fold.mean(axis=1)

meta_model = Ridge().fit(meta_train, y_train)
stack_pred = meta_model.predict(meta_test)
results.append(report(y_test, stack_pred, "Stacked Ensemble (Ridge meta)"))
for k in test_preds: results.append(report(y_test, test_preds[k], f"Base Model: {k}"))

res_df = pd.DataFrame(results)
best_r2 = res_df.loc[res_df['r2'].idxmax()]
best_rmse = res_df.loc[res_df['rmse'].idxmin()]
print("\n──────────────────────────────────────────────")
print("Summary")
print("──────────────────────────────────────────────")
print(f"Best R²   : {best_r2['name']}  →  {best_r2['r2']:.4f}")
print(f"Lowest RMSE: {best_rmse['name']}  →  {best_rmse['rmse']:.4f}")

max_points = 25
idx = np.linspace(0, len(y_test) - 1, max_points, dtype=int)
x_idx = np.arange(len(idx))
y_plot, avg_plot, wavg_plot, stack_plot = y_test[idx], avg_pred[idx], wavg_pred[idx], stack_pred[idx]
palette = plt.cm.Set2(np.linspace(0, 1, 3))

plt.figure(figsize=(12,6))
plt.plot(x_idx, y_plot, color="black", linewidth=2.0, marker='o', markersize=6, label="Actual", alpha=0.9)
plt.plot(x_idx, avg_plot, color=palette[0], linewidth=1.8, marker='o', markersize=6, label="Simple Avg", alpha=0.9)
plt.plot(x_idx, wavg_plot, color=palette[1], linewidth=1.8, marker='o', markersize=6, label="Weighted Avg", alpha=0.9)
plt.plot(x_idx, stack_plot, color=palette[2], linewidth=1.8, marker='o', markersize=6, label="Stacked Ensemble", alpha=0.9)
plt.title("Actual vs Predicted Temperatures (downsampled)", fontsize=14)
plt.xlabel("Sample Index", fontsize=12)
plt.ylabel("Mean Temperature (°C)", fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.25, linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.show()

all_preds = dict(test_preds)
all_preds["Simple Avg"], all_preds["Weighted Avg"], all_preds["Stacked"] = avg_pred, wavg_pred, stack_pred
metrics = {name: {"rmse": np.sqrt(mean_squared_error(y_test, pred)), "r2": r2_score(y_test, pred)} for name, pred in all_preds.items()}

idx = np.linspace(0, len(y_test) - 1, 25, dtype=int)
y_plot = y_test[idx]
preds_plot = {k: v[idx] for k, v in all_preds.items()}
n_plots = len(preds_plot)
cols, rows = 3, math.ceil((n_plots + 1) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.5))
axes = axes.flatten()
palette = plt.cm.Set2(np.linspace(0, 1, len(preds_plot)))

for i, (name, pred) in enumerate(preds_plot.items()):
    ax = axes[i]
    ax.plot(y_plot, color="black", linewidth=1.8, marker='o', markersize=5, label="Actual", alpha=0.9)
    ax.plot(pred, color=palette[i], linewidth=1.8, marker='o', markersize=5, label="Predicted", alpha=0.9)
    ax.set_title(f"{name}\nRMSE: {metrics[name]['rmse']:.3f}  R²: {metrics[name]['r2']:.3f}", fontsize=10, pad=8)
    ax.set_xlabel("Sample index", fontsize=8)
    ax.set_ylabel("Mean Temp (°C)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)

ax_rmse = axes[len(preds_plot)]
names = list(metrics.keys())
rmses = [metrics[n]["rmse"] for n in names]
bar_colors = plt.cm.Pastel1(np.linspace(0, 1, len(names)))
ax_rmse.barh(names, rmses, color=bar_colors, edgecolor="gray", alpha=0.9)
ax_rmse.set_xlabel("RMSE", fontsize=9)
ax_rmse.set_title("RMSE Comparison", fontsize=10)
for j, v in enumerate(rmses):
    ax_rmse.text(v + 0.05, j, f"{v:.2f}", va="center", fontsize=8)
ax_rmse.grid(alpha=0.25, linestyle='--', linewidth=0.5)

for j in range(len(preds_plot) + 1, len(axes)): fig.delaxes(axes[j])
plt.tight_layout(pad=2.0)
plt.show()
fig.savefig("ensemble_model_comparison_25points.png", dpi=250, bbox_inches="tight")
