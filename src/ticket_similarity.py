import os
import re
import json
import argparse
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================
# CONFIG
# ==============================
DATA_PATH = "data/dataset_fusionne.csv"
EMB_PATH = "data/embeddings_minilm.npy"
META_PATH = "data/embeddings_minilm_meta.json"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

TOP_K = 10
SEUIL_SIMILARITE = 0.70
MIN_TEXT_LEN = 20


# ==============================
# 1. LOAD DATA
# ==============================
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    print("Dataset chargé :", df.shape)
    return df


# ==============================
# 2. CLEAN TEXT
# ==============================
def clean_text(text):
    text = str(text).lower()

    # On supprime d'abord les URLs (avant de tronquer les caractères non-alpha)
    text = re.sub(r"http\S+", " ", text)

    # Mots parasites supprimés UNIQUEMENT en tant que mots entiers (\b)
    # -> évite que "tr" détruise "contrat", "re" détruise "centre", etc.
    patterns = [
        "bonjour", "cordialement", "merci", "objet", "envoye", "envoyé",
        "fiche", "demande", "corrective", "anomalie", "incident",
        "tr", "re", "fw",
        "maintenance", "tache", "taches",
        "docx", "pdf",
        "vml", "behavior", "url", "default", "shape",
    ]
    pattern_words = r"\b(" + "|".join(patterns) + r")\b"
    text = re.sub(pattern_words, " ", text)

    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==============================
# 3. BUILD TEXT
# ==============================
def build_text_column(df: pd.DataFrame) -> pd.DataFrame:
    sujet = df["A_SUJET"].fillna("") if "A_SUJET" in df.columns else pd.Series([""] * len(df))
    desc = df["DESCRIPTION"].fillna("") if "DESCRIPTION" in df.columns else pd.Series([""] * len(df))

    sujet = sujet.replace("Manquant", "", regex=False)
    desc = desc.replace("Manquant", "", regex=False)

    df["texte"] = (sujet.astype(str) + " " + desc.astype(str)).str.strip()
    df["texte"] = df["texte"].apply(clean_text)

    df = df[df["texte"].str.len() > MIN_TEXT_LEN].copy()

    # Dédoublonnage sur le texte nettoyé pour éviter que les paires globales
    # soient saturées par des tickets strictement identiques (score = 1.0)
    n_before = len(df)
    df = df.drop_duplicates(subset=["texte"]).reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"Doublons exacts supprimés : {n_before - n_after}")

    print("Après nettoyage :", df.shape)
    return df


# ==============================
# 4. CACHE METADATA
# ==============================
def load_cache_meta(meta_path: str):
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_cache_meta(meta_path: str, meta: dict):
    meta_dir = os.path.dirname(meta_path)
    if meta_dir:
        os.makedirs(meta_dir, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


# ==============================
# 5. EMBEDDINGS (CACHE ROBUSTE)
# ==============================
def get_embeddings(df: pd.DataFrame, emb_path: str, meta_path: str, model_name: str):
    model = SentenceTransformer(model_name)
    texts = df["texte"].tolist()

    current_meta = {
        "model_name": model_name,
        "n_rows": len(df)
    }

    recompute = True
    embeddings = None

    if os.path.exists(emb_path):
        try:
            embeddings = np.load(emb_path).astype(np.float32)
            old_meta = load_cache_meta(meta_path)

            cache_ok = (
                embeddings is not None
                and embeddings.ndim == 2
                and embeddings.shape[0] == len(df)
                and old_meta is not None
                and old_meta.get("model_name") == current_meta["model_name"]
                and old_meta.get("n_rows") == current_meta["n_rows"]
            )

            if cache_ok:
                print(" Embeddings chargés depuis :", emb_path)
                recompute = False
            else:
                print("⚠ Cache embeddings invalide ou incohérent -> régénération")
        except Exception as e:
            print(f"⚠ Impossible de charger le cache ({e}) -> régénération")

    if recompute:
        print("Création des embeddings...")
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        emb_dir = os.path.dirname(emb_path)
        if emb_dir:
            os.makedirs(emb_dir, exist_ok=True)
        np.save(emb_path, embeddings)
        save_cache_meta(meta_path, current_meta)

        print(" Embeddings sauvegardés :", emb_path)
        print(" Métadonnées sauvegardées :", meta_path)

    if embeddings.shape[0] != len(df):
        raise ValueError(
            f"Embeddings incohérents après vérification : "
            f"{embeddings.shape[0]} embeddings pour {len(df)} lignes"
        )

    return embeddings


# ==============================
# 6. SIMILARITY MATRIX
# ==============================
def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    print("Calcul similarité...")
    sim_matrix = embeddings @ embeddings.T

    # On exclut l'auto-similarité
    np.fill_diagonal(sim_matrix, -1.0)

    return sim_matrix


# ==============================
# 7. TOP SIMILAIRES
# ==============================
def top_similaires(df: pd.DataFrame, sim_matrix: np.ndarray, ticket_index: int, top_k: int = 10):
    if ticket_index < 0 or ticket_index >= len(df):
        raise IndexError(f"ticket_index invalide : {ticket_index}")

    scores = sim_matrix[ticket_index].copy()
    top_idx = np.argsort(scores)[::-1][:top_k]

    result = pd.DataFrame({
        "ID": df.iloc[top_idx]["ID"].values if "ID" in df.columns else top_idx,
        "score": scores[top_idx],
        "SUJET": df.iloc[top_idx]["A_SUJET"].values if "A_SUJET" in df.columns else "",
        "DESCRIPTION": df.iloc[top_idx]["DESCRIPTION"].values if "DESCRIPTION" in df.columns else ""
    })

    return result, scores


# ==============================
# 8. TICKETS SIMILAIRES PAR TICKET
# ==============================
def similaires_ticket(df: pd.DataFrame, ticket_index: int, scores: np.ndarray, seuil: float = SEUIL_SIMILARITE):
    idx = np.where(scores >= seuil)[0]
    idx = idx[idx != ticket_index]

    print("\n=== TICKETS SIMILAIRES (SEUIL) ===")
    if len(idx) == 0:
        print("Aucun ticket similaire au seuil choisi")
        return

    for i in idx:
        ticket_id = df.iloc[i]["ID"] if "ID" in df.columns else i
        print(f"ID={ticket_id} | score={scores[i]:.3f}")


# ==============================
# 9. FEATURES ML
# ==============================
def add_similarity_features(df: pd.DataFrame, sim_matrix: np.ndarray, seuil: float):
    df = df.copy()

    # max similarité réelle avec un autre ticket
    df["MAX_SIMILARITY"] = np.max(sim_matrix, axis=1)

    # flag similarité forte (pas forcément doublon)
    df["IS_SIMILAR"] = df["MAX_SIMILARITY"] >= seuil

    return df


# ==============================
# 10. RESOLUTION TICKET CIBLE
# ==============================
def resolve_ticket_index(df: pd.DataFrame, sim_matrix: np.ndarray,
                        ticket_id=None, ticket_index=None) -> int:
    """
    Retourne l'index (positionnel) du ticket à analyser.
    Priorité :
      1. --id (ID métier dans la colonne 'ID')
      2. --index (position dans le df)
      3. auto : ticket avec la plus grande similarité avec un autre ticket
    """
    if ticket_id is not None:
        if "ID" not in df.columns:
            raise ValueError("Colonne 'ID' absente du dataset : impossible d'utiliser --id")
        # Comparaison robuste (l'ID peut être int ou str selon le CSV)
        matches = df.index[df["ID"].astype(str) == str(ticket_id)].tolist()
        if not matches:
            raise ValueError(
                f"Aucun ticket trouvé avec ID={ticket_id} "
                f"(peut-être supprimé par le nettoyage / déduplication)"
            )
        return matches[0]

    if ticket_index is not None:
        if ticket_index < 0 or ticket_index >= len(df):
            raise IndexError(f"--index {ticket_index} hors borne (0..{len(df)-1})")
        return ticket_index

    # auto : on prend le ticket dont la similarité max est la plus forte
    max_per_row = sim_matrix.max(axis=1)
    idx = int(np.argmax(max_per_row))
    print(f"[auto] Ticket choisi : index={idx}, max_sim={max_per_row[idx]:.3f}")
    return idx


# ==============================
# 11. MAIN
# ==============================
def main():
    parser = argparse.ArgumentParser(
        description="Analyse de similarité de tickets via embeddings MiniLM."
    )
    parser.add_argument("--id", dest="ticket_id", default=None,
                        help="ID métier du ticket à analyser (colonne 'ID').")
    parser.add_argument("--index", dest="ticket_index", type=int, default=None,
                        help="Position du ticket dans le DataFrame nettoyé.")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"Nombre de tickets similaires à afficher (def {TOP_K}).")
    parser.add_argument("--seuil", type=float, default=SEUIL_SIMILARITE,
                        help=f"Seuil de similarité (def {SEUIL_SIMILARITE}).")
    args = parser.parse_args()

    df = load_dataset(DATA_PATH)
    df = build_text_column(df)

    embeddings = get_embeddings(df, EMB_PATH, META_PATH, MODEL_NAME)
    sim_matrix = compute_similarity_matrix(embeddings)

    df = add_similarity_features(df, sim_matrix, args.seuil)

    ticket_index = resolve_ticket_index(
        df, sim_matrix,
        ticket_id=args.ticket_id,
        ticket_index=args.ticket_index,
    )

    print("\n=== TICKET SOURCE ===")
    cols_to_show = [c for c in ["ID", "A_SUJET", "DESCRIPTION"] if c in df.columns]
    print(df.iloc[ticket_index][cols_to_show])

    top_df, scores = top_similaires(df, sim_matrix, ticket_index, args.top_k)

    print("\n=== TOP SIMILAIRES ===")
    print(top_df)

    similaires_ticket(df, ticket_index, scores, args.seuil)

    # sauvegardes
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/dataset_ml_ready.csv", index=False, encoding="utf-8-sig")

    source_id = df.iloc[ticket_index]["ID"] if "ID" in df.columns else ticket_index
    top_export = top_df.copy()
    top_export.insert(0, "ID_SOURCE", source_id)
    top_export.to_csv("data/similaires_du_ticket.csv", index=False, encoding="utf-8-sig")

    print("\n Dataset ML ready sauvegardé : data/dataset_ml_ready.csv")
    print(f" Similaires du ticket {source_id} : data/similaires_du_ticket.csv")


if __name__ == "__main__":
    main()