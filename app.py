
import sqlite3
from pathlib import Path
from io import BytesIO
from datetime import datetime
import hashlib
import re

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Archivio Lotti", layout="wide")

DB_PATH = Path("archivio_lotti.db")

EXPECTED_COLUMNS = {
    "LOTTO": "LOTTO",
    "LOTTO EST.": "LOTTO EST.",
    "DATA AFFIDAMENTO": "DATA AFFIDAMENTO",
    "DATA SCADENZA": "DATA SCADENZA",
    "TOTALE AFFIDATO": "TOTALE AFFIDATO",
    "TOTALE RECUPERATO": "TOTALE RECUPERATO",
    "SALDO RESIDUO": "SALDO RESIDUO",
    "HOME COLLECTION": "HOME COLLECTION",
}

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS import_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_import TEXT NOT NULL,
            file_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS lotto_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER NOT NULL,
            data_import TEXT NOT NULL,
            lotto TEXT NOT NULL,
            lotto_est TEXT,
            data_affido TEXT,
            data_scadenza TEXT,
            affidato REAL,
            recuperato REAL,
            promesso REAL,
            attuale REAL,
            previsione REAL,
            cash_balance REAL,
            movimentato REAL,
            previsione_mov REAL,
            perc_mov REAL,
            perc_prev_mov REAL,
            giorno_affido INTEGER,
            mancano_a_chiusura INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY(batch_id) REFERENCES import_batches(id)
        )
    """)
    conn.commit()
    conn.close()

def get_admin_credentials():
    user = st.secrets.get("ADMIN_USER", "admin")
    password = st.secrets.get("ADMIN_PASSWORD", "admin")
    return user, password

def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def login():
    st.title("Archivio Lotti")
    st.caption("Accesso amministratore")
    admin_user, admin_password = get_admin_credentials()

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if st.session_state.logged_in:
        return True

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Entra", use_container_width=True)

    if submitted:
        if hash_text(username) == hash_text(admin_user) and hash_text(password) == hash_text(admin_password):
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Credenziali non corrette.")
    return False

def parse_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0)
    cleaned = (
        series.astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.replace("€", "", regex=False)
        .str.strip()
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)

def extract_dates(value):
    if pd.isna(value):
        return []
    if isinstance(value, pd.Timestamp):
        return [value.normalize()]
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []

    # Try direct parse first
    direct = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.notna(direct):
        return [pd.Timestamp(direct).normalize()]

    patterns = re.findall(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", text)
    dates = []
    for p in patterns:
        d = pd.to_datetime(p, errors="coerce", dayfirst=True)
        if pd.notna(d):
            dates.append(pd.Timestamp(d).normalize())
    return dates

def first_non_empty(series: pd.Series):
    vals = [str(v).strip() for v in series if pd.notna(v) and str(v).strip()]
    return vals[0] if vals else ""

def join_unique(series: pd.Series):
    vals = []
    seen = set()
    for v in series:
        if pd.notna(v):
            s = str(v).strip()
            if s and s not in seen:
                seen.add(s)
                vals.append(s)
    return " | ".join(vals)

def percent(numerator, denominator):
    if denominator in (0, None) or pd.isna(denominator):
        return 0.0
    return numerator / denominator

def build_summary(df: pd.DataFrame, source_name: str = "") -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Mancano queste colonne nel file: {', '.join(missing)}")

    work = df.copy()

    work["LOTTO"] = work["LOTTO"].astype(str).str.strip()
    work = work[work["LOTTO"].notna() & (work["LOTTO"] != "") & (work["LOTTO"].str.lower() != "nan")].copy()

    work["TOTALE AFFIDATO"] = parse_number(work["TOTALE AFFIDATO"])
    work["TOTALE RECUPERATO"] = parse_number(work["TOTALE RECUPERATO"])
    work["SALDO RESIDUO"] = parse_number(work["SALDO RESIDUO"])
    work["ESITO"] = work["HOME COLLECTION"].astype(str).str.strip().str.upper()

    now = pd.Timestamp.now().normalize()
    data_import = datetime.now().strftime("%d%m%y%H")

    work["PROMESSO_ROW"] = np.where(work["ESITO"] == "APC", work["TOTALE AFFIDATO"], 0.0)
    work["MOVIMENTATO_ROW"] = np.where(work["ESITO"].isin(["POSITIVA TOT", "POSITIVA TOT."]), work["SALDO RESIDUO"], 0.0)
    work["PREVISIONE_APC_MOV_ROW"] = np.where(work["ESITO"] == "APC", work["SALDO RESIDUO"], 0.0)

    rows = []
    for lotto, grp in work.groupby("LOTTO", dropna=False):
        affidato = float(grp["TOTALE AFFIDATO"].sum())
        recuperato = float(grp["TOTALE RECUPERATO"].sum())
        promesso = float(grp["PROMESSO_ROW"].sum())
        cash_balance = float(grp["SALDO RESIDUO"].sum())
        movimentato = float(grp["MOVIMENTATO_ROW"].sum())
        previsione_mov = movimentato + float(grp["PREVISIONE_APC_MOV_ROW"].sum())

        affid_dates = []
        for val in grp["DATA AFFIDAMENTO"]:
            affid_dates.extend(extract_dates(val))
        scad_dates = []
        for val in grp["DATA SCADENZA"]:
            scad_dates.extend(extract_dates(val))

        data_affido = min(affid_dates) if affid_dates else pd.NaT
        data_scadenza = max(scad_dates) if scad_dates else pd.NaT

        giorno_affido = int((now - data_affido).days) if pd.notna(data_affido) else None
        mancano = int((data_scadenza - now).days) if pd.notna(data_scadenza) else None

        rows.append({
            "DATA IMPORT": data_import,
            "LOTTO": lotto,
            "LOTTO EST": join_unique(grp["LOTTO EST."]),
            "DATA AFFIDO": data_affido.date() if pd.notna(data_affido) else None,
            "DATA SCADENZA": data_scadenza.date() if pd.notna(data_scadenza) else None,
            "AFFIDATO": affidato,
            "RECUPERATO": recuperato,
            "PROMESSO": promesso,
            "ATTUALE": percent(recuperato, affidato),
            "PREVISIONE": percent(recuperato + promesso, affidato),
            "CASH BALANCE": cash_balance,
            "MOVIMENTATO": movimentato,
            "PREVISIONE MOV": previsione_mov,
            "%MOV": percent(movimentato, cash_balance),
            "% PREV MOV": percent(previsione_mov, cash_balance),
            "GIORNO AFFIDO": giorno_affido,
            "MANCANO A CHIUSURA": mancano,
        })

    result = pd.DataFrame(rows).sort_values(["LOTTO"]).reset_index(drop=True)
    return result

def save_batch(summary: pd.DataFrame, file_name: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    created_at = datetime.now().isoformat(timespec="seconds")
    data_import = summary["DATA IMPORT"].iloc[0]
    cur.execute(
        "INSERT INTO import_batches (data_import, file_name, created_at) VALUES (?, ?, ?)",
        (data_import, file_name, created_at),
    )
    batch_id = cur.lastrowid

    cols = [
        "DATA IMPORT","LOTTO","LOTTO EST","DATA AFFIDO","DATA SCADENZA","AFFIDATO","RECUPERATO",
        "PROMESSO","ATTUALE","PREVISIONE","CASH BALANCE","MOVIMENTATO","PREVISIONE MOV",
        "%MOV","% PREV MOV","GIORNO AFFIDO","MANCANO A CHIUSURA"
    ]
    for _, row in summary[cols].iterrows():
        cur.execute("""
            INSERT INTO lotto_summary (
                batch_id, data_import, lotto, lotto_est, data_affido, data_scadenza,
                affidato, recuperato, promesso, attuale, previsione, cash_balance,
                movimentato, previsione_mov, perc_mov, perc_prev_mov, giorno_affido,
                mancano_a_chiusura, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            batch_id,
            row["DATA IMPORT"],
            row["LOTTO"],
            row["LOTTO EST"],
            str(row["DATA AFFIDO"]) if pd.notna(row["DATA AFFIDO"]) and row["DATA AFFIDO"] is not None else None,
            str(row["DATA SCADENZA"]) if pd.notna(row["DATA SCADENZA"]) and row["DATA SCADENZA"] is not None else None,
            float(row["AFFIDATO"] or 0),
            float(row["RECUPERATO"] or 0),
            float(row["PROMESSO"] or 0),
            float(row["ATTUALE"] or 0),
            float(row["PREVISIONE"] or 0),
            float(row["CASH BALANCE"] or 0),
            float(row["MOVIMENTATO"] or 0),
            float(row["PREVISIONE MOV"] or 0),
            float(row["%MOV"] or 0),
            float(row["% PREV MOV"] or 0),
            int(row["GIORNO AFFIDO"]) if pd.notna(row["GIORNO AFFIDO"]) and row["GIORNO AFFIDO"] is not None else None,
            int(row["MANCANO A CHIUSURA"]) if pd.notna(row["MANCANO A CHIUSURA"]) and row["MANCANO A CHIUSURA"] is not None else None,
            created_at,
        ))
    conn.commit()
    conn.close()

def load_history():
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT
            data_import AS "DATA IMPORT",
            lotto AS "LOTTO",
            lotto_est AS "LOTTO EST",
            data_affido AS "DATA AFFIDO",
            data_scadenza AS "DATA SCADENZA",
            affidato AS "AFFIDATO",
            recuperato AS "RECUPERATO",
            promesso AS "PROMESSO",
            attuale AS "ATTUALE",
            previsione AS "PREVISIONE",
            cash_balance AS "CASH BALANCE",
            movimentato AS "MOVIMENTATO",
            previsione_mov AS "PREVISIONE MOV",
            perc_mov AS "%MOV",
            perc_prev_mov AS "% PREV MOV",
            giorno_affido AS "GIORNO AFFIDO",
            mancano_a_chiusura AS "MANCANO A CHIUSURA"
        FROM lotto_summary
        ORDER BY created_at DESC, lotto ASC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Archivio Lotti", index=False)
        ws = writer.book["Archivio Lotti"]

        widths = {
            "A": 12, "B": 18, "C": 24, "D": 15, "E": 15,
            "F": 14, "G": 14, "H": 14, "I": 12, "J": 12,
            "K": 14, "L": 14, "M": 16, "N": 10, "O": 13,
            "P": 14, "Q": 18
        }
        for col, width in widths.items():
            ws.column_dimensions[col].width = width

        percentage_cols = ["I", "J", "N", "O"]
        money_cols = ["F", "G", "H", "K", "L", "M"]
        date_cols = ["D", "E"]

        for col in percentage_cols:
            for cell in ws[col][1:]:
                cell.number_format = "0.0%"

        for col in money_cols:
            for cell in ws[col][1:]:
                cell.number_format = '#,##0.00'

        for col in date_cols:
            for cell in ws[col][1:]:
                cell.number_format = 'DD/MM/YYYY'

    output.seek(0)
    return output.getvalue()
def format_for_display(df):
    display = df.copy()
    for col in ["DATA AFFIDO", "DATA SCADENZA"]:
        if col in display.columns:
            display[col] = pd.to_datetime(display[col], errors="coerce").dt.strftime("%d/%m/%Y")
            display[col] = display[col].fillna("")
    return (
        display.style.format({
            "AFFIDATO": "{:,.2f}",
            "RECUPERATO": "{:,.2f}",
            "PROMESSO": "{:,.2f}",
            "ATTUALE": "{:.1%}",
            "PREVISIONE": "{:.1%}",
            "CASH BALANCE": "{:,.2f}",
            "MOVIMENTATO": "{:,.2f}",
            "PREVISIONE MOV": "{:,.2f}",
            "%MOV": "{:.1%}",
            "% PREV MOV": "{:.1%}",
        })
    )

def main():
    init_db()
    if not login():
        st.stop()

    st.sidebar.success("Accesso admin effettuato")
    if st.sidebar.button("Esci", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

    st.header("Caricamento file Excel")
    uploaded = st.file_uploader("Seleziona il file Excel", type=["xls", "xlsx"])

    if uploaded is not None:
        try:
            raw = pd.read_excel(uploaded)
            summary = build_summary(raw, uploaded.name)
            st.subheader("Anteprima aggregata per LOTTO")
            st.dataframe(format_for_display(summary), use_container_width=True, height=500)

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Salva nel database", type="primary", use_container_width=True):
                    save_batch(summary, uploaded.name)
                    st.success("Importazione salvata.")
            with c2:
                excel_bytes = to_excel_bytes(summary)
                st.download_button(
                    "Scarica Excel aggregato",
                    data=excel_bytes,
                    file_name=f"archivio_lotti_{summary['DATA IMPORT'].iloc[0]}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"Errore nel file: {e}")

    st.divider()
    st.header("Storico archiviato")
    history = load_history()
    if history.empty:
        st.info("Nessun dato archiviato.")
    else:
        lotti = sorted([x for x in history["LOTTO"].dropna().astype(str).unique().tolist() if x])
        selected = st.multiselect("Filtra per LOTTO", lotti)
        shown = history.copy()
        if selected:
            shown = shown[shown["LOTTO"].astype(str).isin(selected)].copy()

        st.dataframe(format_for_display(shown), use_container_width=True, height=500)
        st.download_button(
            "Scarica storico Excel",
            data=to_excel_bytes(shown),
            file_name="storico_archivio_lotti.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

if __name__ == "__main__":
    main()
