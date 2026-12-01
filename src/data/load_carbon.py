from pathlib import Path

import pandas as pd

def load_regional_carbon_data(data_dir=None):
    """
    Loads the 5 regional CSVs and merges them by timestamp.
    """
    root = Path(__file__).resolve().parents[2]
    raw_dir = Path(data_dir) if data_dir is not None else root / "data" / "raw"
    files = {
        "IN-EA": raw_dir / "carbon_in_ea.csv",
        "IN-NE": raw_dir / "carbon_in_ne.csv",
        "IN-NO": raw_dir / "carbon_in_no.csv",
        "IN-SO": raw_dir / "carbon_in_so.csv",
        "IN-WE": raw_dir / "carbon_in_we.csv",
    }

    dfs = []
    for zone, filepath in files.items():
        if not filepath.exists():
            raise FileNotFoundError(f"Missing {filepath}. Please download it from Electricity Maps.")

        df = pd.read_csv(filepath)

        # Filter for the zone if the file contains multiple
        if "Zone id" in df.columns:
            df = df[df["Zone id"] == zone]

        required_columns = {
            "Datetime (UTC)",
            "Carbon intensity gCO₂eq/kWh (direct)",
        }
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"{filepath} is missing required columns: {sorted(missing_columns)}"
            )

        df = df[["Datetime (UTC)", "Carbon intensity gCO₂eq/kWh (direct)"]].copy()
        df = df.rename(columns={
            "Datetime (UTC)": "timestamp",
            "Carbon intensity gCO₂eq/kWh (direct)": zone,
        })

        source_rows = len(df)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df[zone] = pd.to_numeric(df[zone], errors="coerce")
        df = df.dropna(subset=["timestamp", zone])
        discarded_rows = source_rows - len(df)
        if discarded_rows:
            print(f"Discarded {discarded_rows} invalid rows from {filepath}.")
        df = df.drop_duplicates(subset="timestamp", keep="last")
        df = df.set_index("timestamp").sort_index()
        dfs.append(df)

    # Merge all regions on the timestamp
    combined_df = pd.concat(dfs, axis=1)
    merged_df = combined_df.dropna()
    missing_region_rows = len(combined_df) - len(merged_df)
    if missing_region_rows:
        print(
            f"Dropped {missing_region_rows} timestamps without data for every region."
        )

    if merged_df.empty:
        raise ValueError(f"No timestamps are shared by the regional data in {raw_dir}")

    print(f"Successfully loaded {len(merged_df)} hours of regional carbon data.")
    print(f"Regions loaded: {list(merged_df.columns)}")

    for zone in files.keys():
        print(f"Average Carbon ({zone}): {merged_df[zone].mean():.1f} gCO2/kWh")

    return merged_df

if __name__ == "__main__":
    df = load_regional_carbon_data()
    print(df.head())