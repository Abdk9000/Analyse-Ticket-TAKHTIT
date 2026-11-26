import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

# -----------------------------
# 1) Charger
# -----------------------------
DATA_PATH = "data/dataset_fusionne.csv"
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

# -----------------------------
# 2) Dates
# -----------------------------
date_cols = ["DATERECEPTION", "DATEAFFECTATION", "DATEATTERRISSAGE", "DATEMAJ"]
for c in date_cols:
    if c in df.columns:
        try:
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
        except TypeError:
            df[c] = pd.to_datetime(df[c], errors="coerce")

# délai total (jours calendrier)
df["delai_total_j"] = (df["DATEATTERRISSAGE"] - df["DATERECEPTION"]).dt.total_seconds() / 86400

# nettoyage
df = df[df["APPLICATION_ID"].notna()].copy()
df = df[df["delai_total_j"].notna()].copy()
df = df[df["delai_total_j"] >= 0].copy()
df = df[df["delai_total_j"] < 30].copy()

# délai ouvré
df["delai_total_j_corrige"] = df["delai_total_j"] * (9/24)

# -----------------------------
# 3) Créer la cible "classe_duree"
# -----------------------------
# Cible binaire : court vs long
LONG_QUANTILE = 0.80
q_long = df["delai_total_j_corrige"].quantile(LONG_QUANTILE)

def classer_duree_quantile(x):
    return "long" if x > q_long else "court"

df["classe_duree"] = df["delai_total_j_corrige"].apply(classer_duree_quantile)

print(f"Seuil (jours ouvrés) q{int(LONG_QUANTILE*100)} =", q_long)
print(f"Seuil (heures ouvrées) q{int(LONG_QUANTILE*100)} =", q_long * 24, "h")
print("Répartition des classes (%):")
print(df["classe_duree"].value_counts(normalize=True) * 100)

# -----------------------------
# 4) Features (texte + contexte)
# -----------------------------
df["heure_reception"] = df["DATERECEPTION"].dt.hour
df["jour_mois"] = df["DATERECEPTION"].dt.day
df["jour_semaine"] = df["DATERECEPTION"].dt.dayofweek
df["is_weekend"] = (df["jour_semaine"] >= 5).astype(int)

def periode_mois(j):
    if pd.isna(j):
        return "inconnu"
    if 1 <= j <= 5:
        return "debut_mois"
    if 25 <= j <= 31:
        return "fin_mois"
    return "milieu_mois"

df["periode_mois"] = df["jour_mois"].apply(periode_mois)

sujet = df["A_SUJET"].fillna("") if "A_SUJET" in df.columns else ""
desc = df["DESCRIPTION"].fillna("") if "DESCRIPTION" in df.columns else ""
df["texte"] = (sujet + " " + desc).astype(str).str.lower()
df["longueur_texte"] = df["texte"].str.len()

features_cat = ["APPLICATION_ID", "PROJET_ID", "DIRECTION_ID", "ETATANOMALIE_ID", "periode_mois"]
features_num = ["heure_reception", "jour_semaine", "is_weekend", "longueur_texte"]
feature_text = "texte"

features_cat = [c for c in features_cat if c in df.columns]
features_num = [c for c in features_num if c in df.columns]

X = df[features_cat + features_num + [feature_text]].copy()
y = df["classe_duree"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat),
        ("num", Pipeline(steps=[("scaler", StandardScaler())]), features_num),
        (
            "txt",
            TfidfVectorizer(
                max_features=8000,
                ngram_range=(1, 3),
                min_df=2,
                sublinear_tf=True
            ),
            feature_text
        ),
    ],
    remainder="drop"
)

classes = np.array(sorted(y_train.unique()))
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight = {c: w for c, w in zip(classes, weights)}
if "long" in class_weight:
    class_weight["long"] *= 1.2

model = LogisticRegression(
    max_iter=5000,
    class_weight=class_weight,
    C=2.0
)

clf = Pipeline(steps=[
    ("prep", preprocess),
    ("model", model)
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["court", "long"]))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3, zero_division=0))

macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")
print(f"\nMacro F1    : {macro_f1:.3f}")
print(f"Weighted F1 : {weighted_f1:.3f}")