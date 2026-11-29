import io

import pandas as pd


def read_statistics(data: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(data))
    required = {"Cause", "Type", "Year", "Total Deaths", "Source", "Page at Source", "Source URL"}
    if required.difference(frame.columns) or frame.empty:
        raise ValueError("Struktur dataset tidak lengkap.")
    for column in ("Year", "Total Deaths"):
        values = pd.to_numeric(frame[column], errors="raise")
        if values.isna().any() or (values % 1 != 0).any() or (values < 0).any():
            raise ValueError("Tahun atau jumlah kematian tidak valid.")
        frame[column] = values.astype("int64")
    for column in ("Cause", "Type", "Source"):
        frame[column] = frame[column].fillna("").str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"Kolom {column} berisi nilai kosong.")
    if frame.duplicated(["Cause", "Year"]).any():
        raise ValueError("Ada penyebab yang tercatat ganda pada tahun yang sama.")
    return frame
