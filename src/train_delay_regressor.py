import os
import json
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

from xgboost import XGBRegressor

# =========================
# CONFIG
# =========================
DATA_PATH = "data/dataset_fusionne.csv"
EMB_PATH = "data/embeddings.npy"
EMB_META_PATH = "data/embeddings_meta.json"

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

print("Dataset :", df.shape)

# =========================
# 2. DATES + TARGET
# =========================
df["DATERECEPTION"] = pd.to_datetime(df["DATERECEPTION"], errors="coerce")
df["DATEATTERRISSAGE"] = pd.to_datetime(df["DATEATTERRISSAGE"], errors="coerce")

df["delai_total_j"] = (
    (df["DATEATTERRISSAGE"] - df["DATERECEPTION"]).dt.total_seconds() / 86400
)

# nettoyage
df = df[df["delai_total_j"].notna()]
df = df[df["delai_total_j"] >= 0]
df = df[df["delai_total_j"] < 30]

# délai ouvré
df["delai_total_j_corrige"] = df["delai_total_j"] * (9 / 24)

# =========================
# 3. FEATURES TEMPS
# =========================
df["heure_reception"] = df["DATERECEPTION"].dt.hour
df["jour_semaine"] = df["DATERECEPTION"].dt.dayofweek
df["jour_mois"] = df["DATERECEPTION"].dt.day
df["mois"] = df["DATERECEPTION"].dt.month
df["is_weekend"] = (df["jour_semaine"] >= 5).astype(int)

# =========================
# 4. TEXTE
# =========================
df["A_SUJET"] = df["A_SUJET"].fillna("").replace("Manquant", "")
df["DESCRIPTION"] = df["DESCRIPTION"].fillna("").replace("Manquant", "")

df["texte"] = (df["A_SUJET"] + " " + df["DESCRIPTION"]).str.lower().str.strip()
df["longueur_texte"] = df["texte"].str.len()

# =========================
# 5. EMBEDDINGS (cache)
# =========================
print("\nChargement embeddings...")

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

cache_ok = False
embeddings = None
current_meta = {
    "n_rows": int(len(df)),
    "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
}

if os.path.exists(EMB_PATH) and os.path.exists(EMB_META_PATH):
    try:
        old_meta = json.load(open(EMB_META_PATH, "r", encoding="utf-8"))
        embeddings = np.load(EMB_PATH)
        cache_ok = (
            embeddings.ndim == 2
            and embeddings.shape[0] == len(df)
            and old_meta.get("n_rows") == current_meta["n_rows"]
            and old_meta.get("model_name") == current_meta["model_name"]
        )
    except Exception:
        cache_ok = False

if cache_ok:
    print("Embeddings chargés depuis cache")
else:
    embeddings = model.encode(
        df["texte"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    np.save(EMB_PATH, embeddings)
    with open(EMB_META_PATH, "w", encoding="utf-8") as f:
        json.dump(current_meta, f, ensure_ascii=False, indent=2)
    print("Embeddings sauvegardés")

# sécurité
if embeddings.shape[0] != len(df):
    raise ValueError("Mismatch embeddings/dataset → supprime le cache")

# =========================
# 6. FEATURES STRUCTURÉES
# =========================
features_cat = ["APPLICATION_ID", "PROJET_ID", "DIRECTION_ID", "ETATANOMALIE_ID", "CLUSTER"]
features_num = [
    "heure_reception",
    "jour_semaine",
    "jour_mois",
    "mois",
    "is_weekend",
    "longueur_texte",
    "MAX_SIMILARITY",
    "IS_SIMILAR",
]

features_cat = [c for c in features_cat if c in df.columns]
features_num = [c for c in features_num if c in df.columns]

# Cat → string + clean
df_cat = df[features_cat].fillna("unknown").astype(str)

encoder = OneHotEncoder(handle_unknown="ignore")
X_cat = encoder.fit_transform(df_cat).toarray()

# Num
df_num = df[features_num].fillna(0)
# sécurité sur types numériques (notamment IS_SIMILAR bool/string)
for col in features_num:
    df_num[col] = pd.to_numeric(df_num[col], errors="coerce").fillna(0)
scaler = StandardScaler()
X_num = scaler.fit_transform(df_num)

# =========================
# 7. CONCAT FEATURES
# =========================
X = np.hstack([embeddings, X_cat, X_num])

# Target (log transform )
y = np.log1p(df["delai_total_j_corrige"].values)

# =========================
# 8. SPLIT
# =========================
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

# =========================
# 9. MODEL XGBOOST
# =========================
model = XGBRegressor(
    n_estimators=700,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.5,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=False
)

# =========================
# 10. PREDICTION
# =========================
y_pred_log = model.predict(X_test)

y_pred = np.expm1(y_pred_log)
y_true = np.expm1(y_test)
y_pred = np.clip(y_pred, 0, None)

# =========================
# 11. METRICS
# =========================
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)
medae = median_absolute_error(y_true, y_pred)

print("\n=== RESULTATS XGBOOST ===")
print(f"MAE  = {mae:.4f} jours")
print(f"RMSE = {rmse:.4f} jours")
print(f"R2   = {r2:.4f}")
print(f"MedAE= {medae:.4f} jours")

print("\n=== INTERPRETATION ===")
print(f"Erreur moyenne ≈ {mae*24:.2f} heures")
print(f"Erreur forte ≈ {rmse*24:.2f} heures")
print(f"Erreur médiane ≈ {medae*24:.2f} heures")

