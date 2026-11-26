import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

# =========================================
# 1. LOAD DATA
# =========================================
df = pd.read_csv("data/dataset_fusionne.csv")

print("Dataset chargé :", df.shape)

# =========================================
# 2. TEXT FUSION
# =========================================
df["TEXT"] = (
    df["A_SUJET"].fillna("") + " . " +
    df["DESCRIPTION"].fillna("") + " . " +
    df["A_CORPS"].fillna("")
)

# =========================================
# 3. CLEAN TEXT (VERSION PROPRE)
# =========================================
def clean_text(text):
    text = str(text).lower()

    patterns = [
        "bonjour", "cordialement", "merci", "objet", "envoyé",
        "fiche", "demande", "corrective", "anomalie", "incident",
        "tr", "re", "fw",
        "maintenance", "tache", "taches",
        "docx", "pdf"
    ]

    for p in patterns:
        text = text.replace(p, " ")

    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"vml|behavior|url|default|shape", " ", text)
    text = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["TEXT"] = df["TEXT"].apply(clean_text)

# enlever textes trop courts (très important)
df = df[df["TEXT"].str.len() > 20]

print("Après nettoyage :", df.shape)

# =========================================
# 4. EMBEDDINGS
# =========================================
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

print("Création des embeddings...")
embeddings = model.encode(
    df["TEXT"].tolist(),
    show_progress_bar=True,
    normalize_embeddings=True
)

# =========================================
# 5. CLUSTERING
# =========================================
k = 10

kmeans = KMeans(n_clusters=k, random_state=42)
df["CLUSTER"] = kmeans.fit_predict(embeddings)

print("Clustering terminé")

# =========================================
# 6. AFFICHAGE RESULTATS PROPRE
# =========================================
print("\n=== Répartition des clusters ===")
print(df["CLUSTER"].value_counts())

for i in range(k):
    print(f"\n===== CLUSTER {i} =====")
    
    sample = df[df["CLUSTER"] == i][["A_SUJET", "DESCRIPTION"]].head(5)
    
    for _, row in sample.iterrows():
        sujet = row["A_SUJET"]
        desc = row["DESCRIPTION"]
        
        print(f"- SUJET : {sujet}")
        print(f"  DESC  : {desc}")
        print("")

# =========================================
# 7. SAVE
# =========================================
df.to_csv("data/dataset_embeddings_clusters.csv", index=False)

print("\n Fichier sauvegardé : data/dataset_embeddings_clusters.csv")