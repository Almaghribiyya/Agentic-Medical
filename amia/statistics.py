import io

import pandas as pd


def rank_year(frame, year: int, highest: bool = True):
    annual = frame.loc[frame["Year"].eq(year)]
    if annual.empty:
        return annual
    totals = annual["Total Deaths"]
    return annual.loc[totals.eq(totals.max() if highest else totals.min())]


def example_statistics() -> pd.DataFrame:
    """Show a gap, a zero and a tie using wholly fictional observations."""
    rows = [
        ("Kategori Alfa", 2020, 12),
        ("Kategori Alfa", 2022, 18),
        ("Kategori Alfa", 2023, 14),
        ("Kategori Beta", 2020, 9),
        ("Kategori Beta", 2021, 0),
        ("Kategori Beta", 2022, 18),
        ("Kategori Beta", 2023, 10),
    ]
    frame = pd.DataFrame(rows, columns=["Cause", "Year", "Total Deaths"])
    return frame.assign(
        Type="Simulasi",
        Source="Contoh sintetis AMIA",
        **{"Page at Source": "—", "Source URL": ""},
    )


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
