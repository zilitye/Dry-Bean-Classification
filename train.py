"""Train and evaluate MLP configurations on the Dry Bean dataset.

Usage:
    python train.py path/to/Dry_Bean_Dataset.xlsx   (or .csv)

Outputs (in ./outputs and ./model):
    outputs/results.md, results.json, class_distribution.png, correlation.png,
    loss_curves.png, cm_<config>.png
    model/mlp_model.pkl, scaler.pkl, label_encoder.pkl, feature_ranges.json
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

SEED = 42
OUT, MODEL = Path("outputs"), Path("model")
OUT.mkdir(exist_ok=True)
MODEL.mkdir(exist_ok=True)

# ---------- 1. Load ----------
path = sys.argv[1]
df = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
print("Shape:", df.shape)
info = {"rows_raw": len(df), "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum())}
df = df.drop_duplicates().reset_index(drop=True)
info["rows_clean"] = len(df)
print(info)

target = "Class"
features = [c for c in df.columns if c != target]
X, y_raw = df[features], df[target]

# ---------- 2. EDA figures ----------
plt.figure(figsize=(7, 4))
y_raw.value_counts().plot(kind="bar", color="steelblue")
plt.title("Class distribution"); plt.ylabel("Count"); plt.tight_layout()
plt.savefig(OUT / "class_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(11, 9))
sns.heatmap(X.corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Feature correlation"); plt.tight_layout()
plt.savefig(OUT / "correlation.png", dpi=150); plt.close()
X.describe().T.round(3).to_csv(OUT / "feature_summary.csv")

# ---------- 3. Preprocess ----------
le = LabelEncoder()
y = le.fit_transform(y_raw)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
scaler = StandardScaler().fit(X_tr)            # fit on train only
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
info.update(train=len(X_tr), test=len(X_te))

# ---------- 4. Configurations ----------
configs = {
    "A": dict(hidden_layer_sizes=(16,), activation="relu", learning_rate_init=0.001,
              max_iter=300),
    "B": dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=0.001,
              max_iter=500, early_stopping=True, n_iter_no_change=15),
    "C": dict(hidden_layer_sizes=(128, 64, 32), activation="tanh",
              learning_rate_init=0.0005, max_iter=800),
}
results, models = {}, {}
plt.figure(figsize=(8, 5))
for name, p in configs.items():
    clf = MLPClassifier(solver="adam", random_state=SEED, **p).fit(X_tr_s, y_tr)
    models[name] = clf
    pred = clf.predict(X_te_s)
    pm, rm, fm, _ = precision_recall_fscore_support(y_te, pred, average="macro")
    pw, rw, fw, _ = precision_recall_fscore_support(y_te, pred, average="weighted")
    results[name] = dict(
        params={k: str(v) for k, v in p.items()},
        iterations=int(clf.n_iter_),
        train_acc=float(accuracy_score(y_tr, clf.predict(X_tr_s))),
        test_acc=float(accuracy_score(y_te, pred)),
        precision_macro=float(pm), recall_macro=float(rm), f1_macro=float(fm),
        precision_weighted=float(pw), recall_weighted=float(rw), f1_weighted=float(fw),
        report=classification_report(y_te, pred, target_names=le.classes_, output_dict=True),
    )
    cm = confusion_matrix(y_te, pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Config {name} confusion matrix")
    plt.tight_layout(); plt.savefig(OUT / f"cm_{name}.png", dpi=150); plt.close()
    plt.figure(1)
    plt.plot(clf.loss_curve_, label=f"Config {name}")

plt.figure(1)
plt.xlabel("Iteration"); plt.ylabel("Training loss"); plt.title("Loss curves")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "loss_curves.png", dpi=150); plt.close()

# ---------- 5. Select and save final model ----------
best = max(results, key=lambda k: results[k]["f1_macro"])
print("Best configuration (macro-F1):", best)
joblib.dump(models[best], MODEL / "mlp_model.pkl")
joblib.dump(scaler, MODEL / "scaler.pkl")
joblib.dump(le, MODEL / "label_encoder.pkl")
ranges = {c: {"min": float(X[c].min()), "max": float(X[c].max()),
              "mean": float(X[c].mean())} for c in features}
json.dump({"features": features, "ranges": ranges}, open(MODEL / "feature_ranges.json", "w"), indent=2)

# demo samples: the most typical bean of each class (closest to the class median).
# The first row per class is not usable: it is one of the smallest beans in its class.
samples = {}
for name, group in df.groupby(target):
    z = (group[features] - group[features].median()) / df[features].std()
    row = group.loc[(z ** 2).sum(axis=1).idxmin()]
    samples[name.title()] = {**row[features].to_dict(), "Class": name}

# borderline samples: a test bean the model splits almost evenly between two varieties
proba = models[best].predict_proba(X_te_s)
order = proba.argsort(axis=1)[:, ::-1]
for pair in (("SIRA", "DERMASON"), ("BARBUNYA", "CALI")):
    matches = [i for i in range(len(X_te))
               if set(le.classes_[order[i, :2]]) == set(pair) and order[i, 0] == y_te[i]]
    if matches:
        i = min(matches, key=lambda i: abs(proba[i].max() - 0.52))
        key = f"Borderline: {pair[0].title()} or {pair[1].title()}"
        samples[key] = {**X_te.iloc[i].to_dict(), "Class": le.classes_[y_te[i]]}
json.dump(samples, open(MODEL / "samples.json", "w"), indent=2)

json.dump({"info": info, "best": best, "results": results},
          open(OUT / "results.json", "w"), indent=2)

# ---------- 6. Markdown summary to paste into the report ----------
lines = ["| Config | Hidden layers | Activation | LR | Iter used | Train acc | Test acc | Precision (macro) | Recall (macro) | F1 (macro) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for k, r in results.items():
    p = r["params"]
    lines.append(f"| {k} | {p['hidden_layer_sizes']} | {p['activation']} | {p['learning_rate_init']} | "
                 f"{r['iterations']} | {r['train_acc']:.4f} | {r['test_acc']:.4f} | "
                 f"{r['precision_macro']:.4f} | {r['recall_macro']:.4f} | {r['f1_macro']:.4f} |")
lines.append(f"\nData: {info}\nBest: Config {best}\n")
for k, r in results.items():
    lines.append(f"\n### Config {k} per-class\n| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|")
    for c in le.classes_:
        d = r["report"][c]
        lines.append(f"| {c} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1-score']:.3f} | {int(d['support'])} |")
(OUT / "results.md").write_text("\n".join(lines))
print("\n".join(lines))
