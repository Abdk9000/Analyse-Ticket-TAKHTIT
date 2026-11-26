import os
import json
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer

# =========================
# PATHS
# =========================
DATA_PATH = "data/dataset_fusionne.csv"
EMB_PATH = "data/embeddings_minilm.npy"
EMB_META_PATH = "data/embeddings_minilm_meta.json"
MODEL_PATH = "models/urgent_model.pkl"

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

print("Dataset chargé :", df.shape)

# =========================
# 2. DATES + FEATURES TEMPS
# =========================
date_cols = ["DATERECEPTION", "DATEATTERRISSAGE"]

for c in date_cols:
    df[c] = pd.to_datetime(df[c], errors="coerce")

df["delai_total_j"] = (df["DATEATTERRISSAGE"] - df["DATERECEPTION"]).dt.total_seconds() / 86400

df = df[df["delai_total_j"].notna()]
df = df[df["delai_total_j"] >= 0]

df["heure_reception"] = df["DATERECEPTION"].dt.hour.fillna(0)

# =========================
# 3. TARGET URGENT
# =========================
df["delai_total_j_corrige"] = df["delai_total_j"] * (9 / 24)

SEUIL_JOUR = 1 / 9
df["urgent"] = (df["delai_total_j_corrige"] > SEUIL_JOUR).astype(int)

print("\nRépartition urgent :")
print(df["urgent"].value_counts())

# =========================
# 4. TEXTE
# =========================
df["texte"] = (
    df["A_SUJET"].fillna("") + " " +
    df["DESCRIPTION"].fillna("")
).astype(str)

# =========================
# 5. EMBEDDINGS (CACHE)
# =========================
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

embeddings = None
recompute = True
current_meta = {
    "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
    "n_rows": int(len(df)),
}

if os.path.exists(EMB_PATH) and os.path.exists(EMB_META_PATH):
    try:
        old_meta = json.load(open(EMB_META_PATH, "r", encoding="utf-8"))
        cached = np.load(EMB_PATH)
        cache_ok = (
            cached.ndim == 2
            and cached.shape[0] == len(df)
            and old_meta.get("model_name") == current_meta["model_name"]
            and old_meta.get("n_rows") == current_meta["n_rows"]
        )
        if cache_ok:
            embeddings = cached
            recompute = False
            print("Embeddings chargés depuis cache")
        else:
            print("Cache embeddings invalide -> régénération")
    except Exception as e:
        print(f"Impossible de charger le cache ({e}) -> régénération")

if recompute:
    embeddings = model.encode(
        df["texte"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    np.save(EMB_PATH, embeddings)
    with open(EMB_META_PATH, "w", encoding="utf-8") as f:
        json.dump(current_meta, f, ensure_ascii=False, indent=2)
    print("Embeddings sauvegardés")

# sécurité
if len(embeddings) != len(df):
    raise ValueError("Embeddings incohérents après régénération")

# =========================
# 6. CLUSTERING ( FEATURE BONUS)
# =========================
print("\nClustering...")
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(embeddings)

# =========================
# 7. FEATURES TABULAIRES
# =========================
features_cat = ["APPLICATION_ID", "ETATANOMALIE_ID", "cluster"]
features_num = ["heure_reception"]

# CORRECTION ICI
df_cat = df[features_cat].copy()
df_cat = df_cat.fillna("unknown")
df_cat = df_cat.astype(str)

# encoding
encoder = OneHotEncoder(handle_unknown="ignore")
df_cat_enc = encoder.fit_transform(df_cat).toarray()

# numérique
df_num = df[features_num]

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

imputer = SimpleImputer(strategy="mean")
scaler = StandardScaler()

df_num = imputer.fit_transform(df_num)
df_num = scaler.fit_transform(df_num)

# =========================
# 8. CONCAT FEATURES
# =========================
X = np.hstack([
    embeddings,
    df_cat_enc,
    df_num
])

y = df["urgent"].values

# =========================
# 9. SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 10. MODEL
# =========================
model_clf = LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
)

model_clf.fit(X_train, y_train)

# =========================
# 11. PREDICTION + SEUIL
# =========================
scores = model_clf.decision_function(X_test)

# sigmoid
proba = 1 / (1 + np.exp(-scores))

SEUIL = 0.3   # 🔥 ajustable
y_pred = (proba >= SEUIL).astype(int)

# =========================
# 12. EVALUATION
# =========================
print("\n=== RESULTATS ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3))

# =========================
# 13. SAVE MODEL
# =========================
import joblib
os.makedirs("models", exist_ok=True)

joblib.dump({
    "model": model_clf,
    "encoder": encoder,
    "scaler": scaler,
    "kmeans": kmeans
}, MODEL_PATH)

print("\nModèle sauvegardé :", MODEL_PATH)