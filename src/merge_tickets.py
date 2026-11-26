import json
import re
from pathlib import Path

import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

MAIN_FILE = DATA_DIR / "anomalies_complet.csv"
NEW_FILE = DATA_DIR / "tickets_synthetiques.csv"

OUTPUT_MERGED = DATA_DIR / "dataset_fusionne.csv"
OUTPUT_REPORT_JSON = DATA_DIR / "rapport_qualite_fusion.json"
OUTPUT_REPORT_CSV = DATA_DIR / "rapport_lignes_invalides.csv"

ADD_SOURCE_COLUMN = True
DROP_EXACT_DUPLICATES = True
DROP_DUPLICATE_IDS = False
DROP_DUPLICATE_MAILID = False
STRICT_COLUMNS = True


# =========================================================
# SCHÉMA ATTENDU
# =========================================================
EXPECTED_COLUMNS = [
    "ID",
    "COMMENTAIRE",
    "A_CORPS",
    "DATEAFFECTATION",
    "DATEATTERRISSAGE",
    "DATEMAJ",
    "DATERECEPTION",
    "MAILID",
    "A_SUJET",
    "APPLICATION_ID",
    "DIRECTION_ID",
    "ETATANOMALIE_ID",
    "PROJET_ID",
    "RESSOURCE_ID",
    "BLOQUANT",
    "ANOMALIE_ID",
    "DESCRIPTION",
    "TRAITEMENT_EXIGE",
    "A_CAUSE",
    "A_SOLUTION",
    "IS_EXPLOITATION",
    "TYPEDEMANDE_ID",
    "A_FROM_ANONYM",
]

DATE_COLUMNS = [
    "DATEAFFECTATION",
    "DATEATTERRISSAGE",
    "DATEMAJ",
    "DATERECEPTION",
]

NUMERIC_LIKE_COLUMNS = [
    "ID",
    "APPLICATION_ID",
    "DIRECTION_ID",
    "ETATANOMALIE_ID",
    "PROJET_ID",
    "RESSOURCE_ID",
    "BLOQUANT",
    "ANOMALIE_ID",
    "IS_EXPLOITATION",
    "TYPEDEMANDE_ID",
]

NULL_TOKENS = {
    "",
    "nan",
    "none",
    "null",
    "<na>",
    "manquant",
    "nan ",
    " none",
}


# =========================================================
# OUTILS GÉNÉRAUX
# =========================================================
def is_null_like(value) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip().lower()
    return text in NULL_TOKENS


def clean_text_cell(value) -> str:
    if is_null_like(value):
        return ""
    return str(value).strip()


def normalize_numeric_like(value) -> str:
    """
    Normalise :
    - Manquant -> ""
    - 28207.0 -> 28207
    - 1.0 -> 1
    - garde les UUID / strings non numériques tels quels
    """
    if is_null_like(value):
        return ""

    text = str(value).strip()

    if re.fullmatch(r"-?\d+\.0+", text):
        return text.split(".")[0]

    if re.fullmatch(r"-?\d+", text):
        return text

    return text


def normalize_boolean_like(value) -> str:
    if is_null_like(value):
        return ""
    text = normalize_numeric_like(value)
    if text in {"0", "1"}:
        return text
    return text


def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return [make_json_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if pd.isna(obj):
        return None
    return obj


# =========================================================
# CHARGEMENT / SAUVEGARDE
# =========================================================
def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
        return df

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data, dtype=str).fillna("")
        df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
        return df

    raise ValueError(f"Format non supporté : {path.suffix}")


def save_dataset(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.to_csv(path, index=False, encoding="utf-8")


# =========================================================
# NORMALISATION
# =========================================================
def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in out.columns:
        out[col] = out[col].map(clean_text_cell)

    for col in EXPECTED_COLUMNS:
        if col not in out.columns:
            out[col] = ""

    out = out[EXPECTED_COLUMNS + [c for c in out.columns if c not in EXPECTED_COLUMNS]]

    for col in NUMERIC_LIKE_COLUMNS:
        if col in out.columns:
            out[col] = out[col].map(normalize_numeric_like)

    for col in ["BLOQUANT", "IS_EXPLOITATION"]:
        if col in out.columns:
            out[col] = out[col].map(normalize_boolean_like)

    return out


def check_columns(df: pd.DataFrame, name: str) -> dict:
    cols = list(df.columns)
    missing = [c for c in EXPECTED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in EXPECTED_COLUMNS]
    wrong_order = cols[: len(EXPECTED_COLUMNS)] != EXPECTED_COLUMNS if not missing and not extra else True
    return {
        "dataset": name,
        "missing_columns": missing,
        "extra_columns": extra,
        "wrong_order": wrong_order,
    }


# =========================================================
# PARSING DES DATES
# =========================================================
def parse_mixed_datetime(series: pd.Series) -> pd.Series:
    s = series.map(clean_text_cell).replace("", pd.NA)

    # Format dataset réel : 29/06/2022 14:38:38,533000
    dt = pd.to_datetime(
        s,
        errors="coerce",
        format="%d/%m/%Y %H:%M:%S,%f",
    )

    # Format synthétique : 2026-02-26 15:40:34
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(
            s.loc[mask],
            errors="coerce",
            format="%Y-%m-%d %H:%M:%S",
        )

    # Fallback souple
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(
            s.loc[mask],
            errors="coerce",
            dayfirst=True,
        )

    return dt


def parse_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = parse_mixed_datetime(out[col])
    return out


def format_dates_for_export(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].apply(
            lambda x: "" if pd.isna(x) else x.strftime("%Y-%m-%d %H:%M:%S")
        )
    return out


# =========================================================
# CONTRÔLES QUALITÉ
# =========================================================
def build_temporal_checks(df: pd.DataFrame) -> pd.DataFrame:
    d = parse_dates(df, DATE_COLUMNS)
    issues = []

    cond = d["DATERECEPTION"].isna()
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATERECEPTION manquante"))

    cond = d["DATEAFFECTATION"].notna() & d["DATERECEPTION"].notna() & (d["DATEAFFECTATION"] < d["DATERECEPTION"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEAFFECTATION < DATERECEPTION"))

    cond = d["DATEMAJ"].notna() & d["DATERECEPTION"].notna() & (d["DATEMAJ"] < d["DATERECEPTION"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEMAJ < DATERECEPTION"))

    cond = d["DATEATTERRISSAGE"].notna() & d["DATERECEPTION"].notna() & (d["DATEATTERRISSAGE"] < d["DATERECEPTION"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEATTERRISSAGE < DATERECEPTION"))

    cond = d["DATEAFFECTATION"].notna() & d["DATEMAJ"].notna() & (d["DATEMAJ"] < d["DATEAFFECTATION"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEMAJ < DATEAFFECTATION"))

    cond = d["DATEAFFECTATION"].notna() & d["DATEATTERRISSAGE"].notna() & (d["DATEAFFECTATION"] > d["DATEATTERRISSAGE"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEAFFECTATION > DATEATTERRISSAGE"))

    cond = d["DATEMAJ"].notna() & d["DATEATTERRISSAGE"].notna() & (d["DATEMAJ"] > d["DATEATTERRISSAGE"])
    if cond.any():
        issues.append(df.loc[cond].assign(QC_ERREUR="DATEMAJ > DATEATTERRISSAGE"))

    if issues:
        return pd.concat(issues, ignore_index=True)

    return pd.DataFrame(columns=list(df.columns) + ["QC_ERREUR"])


def duplicate_report(df: pd.DataFrame) -> dict:
    return {
        "duplicate_ID_count": int(df["ID"].duplicated().sum()) if "ID" in df.columns else 0,
        "duplicate_MAILID_count": int(df["MAILID"].duplicated().sum()) if "MAILID" in df.columns else 0,
        "duplicate_A_FROM_ANONYM_count": int(df["A_FROM_ANONYM"].duplicated().sum()) if "A_FROM_ANONYM" in df.columns else 0,
        "exact_duplicate_rows_count": int(df.duplicated().sum()),
    }


def text_similarity_candidates(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    for col in ["A_SUJET", "DESCRIPTION", "A_CORPS"]:
        tmp[col] = tmp[col].fillna("").astype(str).str.lower().str.strip()

    tmp["KEY_SIM"] = tmp["A_SUJET"].str[:80] + " || " + tmp["DESCRIPTION"].str[:120]
    dup = tmp[tmp["KEY_SIM"].duplicated(keep=False)].copy()

    if dup.empty:
        return pd.DataFrame(columns=["ID", "MAILID", "A_SUJET", "DESCRIPTION", "KEY_SIM"])

    return dup[["ID", "MAILID", "A_SUJET", "DESCRIPTION", "KEY_SIM"]].sort_values("KEY_SIM")


def null_rate_report(df: pd.DataFrame) -> dict:
    result = {}
    for col in df.columns:
        empty_count = int((df[col].map(clean_text_cell) == "").sum())
        result[col] = {
            "empty_count": empty_count,
            "empty_rate": round(empty_count / len(df), 4) if len(df) else 0.0,
        }
    return result


def value_distribution(df: pd.DataFrame, col: str) -> dict:
    vc = df[col].fillna("").replace("", "<VIDE>").value_counts(dropna=False)
    return {str(k): int(v) for k, v in vc.items()}


# =========================================================
# PIPELINE PRINCIPAL
# =========================================================
def main():
    df_main_raw = load_dataset(MAIN_FILE)
    df_new_raw = load_dataset(NEW_FILE)

    schema_main = check_columns(df_main_raw, "dataset_main")
    schema_new = check_columns(df_new_raw, "dataset_new")

    if STRICT_COLUMNS:
        for schema in [schema_main, schema_new]:
            if schema["missing_columns"] or schema["extra_columns"]:
                raise ValueError(
                    f"Colonnes invalides dans {schema['dataset']} | "
                    f"missing={schema['missing_columns']} | extra={schema['extra_columns']}"
                )

    df_main = normalize_dataset(df_main_raw)
    df_new = normalize_dataset(df_new_raw)

    if ADD_SOURCE_COLUMN:
        df_main["SOURCE_DATA"] = "reel"
        df_new["SOURCE_DATA"] = "synthetique"

    df_merged = pd.concat([df_main, df_new], ignore_index=True)
    before_cleanup = len(df_merged)

    if DROP_EXACT_DUPLICATES:
        df_merged = df_merged.drop_duplicates()

    if DROP_DUPLICATE_IDS:
        df_merged = df_merged.drop_duplicates(subset=["ID"], keep="first")

    if DROP_DUPLICATE_MAILID:
        df_merged = df_merged.drop_duplicates(subset=["MAILID"], keep="first")

    after_cleanup = len(df_merged)

    invalid_dates = build_temporal_checks(df_merged)
    dup_info = duplicate_report(df_merged)
    null_info = null_rate_report(df_merged)
    similar_candidates = text_similarity_candidates(df_merged)

    export_df = df_merged.copy()
    export_dt = parse_dates(export_df, DATE_COLUMNS)
    export_df = format_dates_for_export(export_dt, DATE_COLUMNS)

    save_dataset(export_df, OUTPUT_MERGED)

    report = {
        "files": {
            "main_file": str(MAIN_FILE),
            "new_file": str(NEW_FILE),
            "output_merged": str(OUTPUT_MERGED),
            "output_report_json": str(OUTPUT_REPORT_JSON),
            "output_report_csv": str(OUTPUT_REPORT_CSV),
        },
        "schema_check": {
            "main": schema_main,
            "new": schema_new,
        },
        "row_counts": {
            "main_rows": int(len(df_main)),
            "new_rows": int(len(df_new)),
            "merged_rows_before_cleanup": int(before_cleanup),
            "merged_rows_after_cleanup": int(after_cleanup),
        },
        "duplicates": dup_info,
        "invalid_temporal_rows_count": int(len(invalid_dates)),
        "similar_text_candidates_count": int(len(similar_candidates)),
        "null_rates": null_info,
        "distribution": {
            "APPLICATION_ID": value_distribution(df_merged, "APPLICATION_ID"),
            "PROJET_ID": value_distribution(df_merged, "PROJET_ID"),
            "ETATANOMALIE_ID": value_distribution(df_merged, "ETATANOMALIE_ID"),
            "BLOQUANT": value_distribution(df_merged, "BLOQUANT"),
            "IS_EXPLOITATION": value_distribution(df_merged, "IS_EXPLOITATION"),
            "SOURCE_DATA": value_distribution(df_merged, "SOURCE_DATA"),
        },
    }

    with open(OUTPUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(report), f, ensure_ascii=False, indent=2)

    invalid_export = invalid_dates.copy()
    if not similar_candidates.empty:
        sim = similar_candidates.copy()
        sim["QC_ERREUR"] = "Texte proche / possible quasi-doublon"
        invalid_export = pd.concat([invalid_export, sim], ignore_index=True, sort=False)

    if invalid_export.empty:
        pd.DataFrame([{"INFO": "Aucune anomalie détectée"}]).to_csv(
            OUTPUT_REPORT_CSV, index=False, encoding="utf-8"
        )
    else:
        invalid_export.to_csv(OUTPUT_REPORT_CSV, index=False, encoding="utf-8")

    print("Fusion terminée.")
    print(f"Dataset fusionné : {OUTPUT_MERGED}")
    print(f"Rapport qualité JSON : {OUTPUT_REPORT_JSON}")
    print(f"Rapport lignes invalides / quasi-doublons : {OUTPUT_REPORT_CSV}")


if __name__ == "__main__":
    main()