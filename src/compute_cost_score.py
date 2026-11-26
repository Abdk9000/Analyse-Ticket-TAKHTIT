import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/dataset_fusionne.csv"
CLUSTER_PATH = "data/dataset_embeddings_clusters.csv"  # ton fichier clustering
OUT_DIR = "data/outputs"

# coût confirmé
COUT_HORAIRE = 120

# similarité
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMB_PATH = "data/embeddings_minilm.npy"
SIM_MIN = 0.45  # si similarité < 0.45 => pas fiable

def build_text(df):
    # texte comme ton script clustering (sujet + description + corps)
    df["TEXT"] = (
        df.get("A_SUJET", "").fillna("").astype(str) + " . " +
        df.get("DESCRIPTION", "").fillna("").astype(str) + " . " +
        df.get("A_CORPS", "").fillna("").astype(str)
    )
    return df

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    # 1) merge CLUSTER si fichier clustering existe
    if os.path.exists(CLUSTER_PATH):
        cl = pd.read_csv(CLUSTER_PATH)
        cl.columns = [c.strip() for c in cl.columns]
        if "CLUSTER" in cl.columns and "ID" in cl.columns and "ID" in df.columns:
            df = df.merge(cl[["ID", "CLUSTER"]], on="ID", how="left")

    # 2) dates
    for c in ["DATERECEPTION", "DATEATTERRISSAGE"]:
        if c not in df.columns:
            raise ValueError("DATERECEPTION et DATEATTERRISSAGE sont obligatoires.")
    df["DATERECEPTION"] = pd.to_datetime(df["DATERECEPTION"], errors="coerce")
    df["DATEATTERRISSAGE"] = pd.to_datetime(df["DATEATTERRISSAGE"], errors="coerce")

    # 3) delai calendrier + temps ouvré (approx simple comme ton script actuel)
    df["delai_total_j"] = (df["DATEATTERRISSAGE"] - df["DATERECEPTION"]).dt.total_seconds() / 86400
    df.loc[df["delai_total_j"] < 0, "delai_total_j"] = np.nan

    df["temps_ouvre_h"] = df["delai_total_j"] * 9  # 9h/jour calendrier
    df["cout_horaire_mad_h"] = COUT_HORAIRE

    # 4) coût calculé (tickets clôturés)
    df["cout_calcule"] = df["DATEATTERRISSAGE"].notna() & df["DATERECEPTION"].notna() & df["delai_total_j"].notna()
    df["cout_estime_mad"] = np.nan
    df.loc[df["cout_calcule"], "cout_estime_mad"] = df.loc[df["cout_calcule"], "temps_ouvre_h"] * COUT_HORAIRE

    # 5) Estimation par cluster (si CLUSTER existe)
    df["cout_estime_cluster_mad"] = np.nan
    if "CLUSTER" in df.columns:
        mean_cluster = df[df["cout_calcule"]].groupby("CLUSTER")["cout_estime_mad"].mean()
        df.loc[~df["cout_calcule"], "cout_estime_cluster_mad"] = df.loc[~df["cout_calcule"], "CLUSTER"].map(mean_cluster)

    # 6) Estimation par similarité (plus proche ticket clôturé)
    df = build_text(df)
    model = SentenceTransformer(MODEL_NAME)

    # embeddings cache
    if os.path.exists(EMB_PATH):
        emb = np.load(EMB_PATH).astype(np.float32)
        if emb.shape[0] != len(df):
            emb = None
    else:
        emb = None

    if emb is None:
        emb = model.encode(df["TEXT"].fillna("").astype(str).tolist(),
                           batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        emb = np.asarray(emb, dtype=np.float32)
        np.save(EMB_PATH, emb)

    idx_closed = df.index[df["cout_calcule"]].to_numpy()
    idx_open = df.index[~df["cout_calcule"]].to_numpy()

    df["cout_estime_similaire_mad"] = np.nan
    df["sim_max"] = np.nan

    if len(idx_closed) > 0:
        for i in idx_open:
            sims = emb[idx_closed] @ emb[i]
            best_pos = int(np.argmax(sims))
            best_idx = idx_closed[best_pos]
            best_sim = float(np.max(sims))
            df.at[i, "sim_max"] = best_sim
            if best_sim >= SIM_MIN:
                df.at[i, "cout_estime_similaire_mad"] = float(df.at[best_idx, "cout_estime_mad"])

    # 7) coût final (mix)
    global_mean = float(df.loc[df["cout_calcule"], "cout_estime_mad"].mean()) if df["cout_calcule"].any() else np.nan

    df["cout_estime_final_mad"] = df["cout_estime_mad"]  # clôturés
    open_mask = ~df["cout_calcule"]

    # priorité : similarité > cluster > global
    df.loc[open_mask, "cout_estime_final_mad"] = df.loc[open_mask, "cout_estime_similaire_mad"]
    need = open_mask & df["cout_estime_final_mad"].isna()
    df.loc[need, "cout_estime_final_mad"] = df.loc[need, "cout_estime_cluster_mad"]
    need2 = open_mask & df["cout_estime_final_mad"].isna()
    df.loc[need2, "cout_estime_final_mad"] = global_mean

    # 8) score 0-100 (log)
    valid = df["cout_estime_final_mad"].notna() & (df["cout_estime_final_mad"] > 0)
    max_cost = float(df.loc[valid, "cout_estime_final_mad"].max()) if valid.any() else np.nan
    df["score_cout_log_0_100"] = np.nan
    if np.isfinite(max_cost) and max_cost > 0:
        df.loc[valid, "score_cout_log_0_100"] = 100 * (np.log1p(df.loc[valid, "cout_estime_final_mad"]) / np.log1p(max_cost))

    # 9) exports
    df.sort_values("cout_estime_final_mad", ascending=False, na_position="last") \
      .to_csv(os.path.join(OUT_DIR, "tickets_cout_scores.csv"), index=False)

    if "APPLICATION_ID" in df.columns:
        df.groupby("APPLICATION_ID").agg(
            nb_tickets=("ID","count"),
            cout_total_mad=("cout_estime_final_mad","sum"),
            cout_moyen_mad=("cout_estime_final_mad","mean"),
        ).sort_values("cout_total_mad", ascending=False) \
         .to_csv(os.path.join(OUT_DIR, "cout_par_application.csv"))

    if "CLUSTER" in df.columns:
        df.groupby("CLUSTER").agg(
            nb_tickets=("ID","count"),
            cout_total_mad=("cout_estime_final_mad","sum"),
            cout_moyen_mad=("cout_estime_final_mad","mean"),
        ).sort_values("cout_total_mad", ascending=False) \
         .to_csv(os.path.join(OUT_DIR, "cout_par_cluster.csv"))

    print(" OK : coût fixe 120 + cluster + similarité")
    print("Fichiers :", OUT_DIR)

if __name__ == "__main__":
    main()