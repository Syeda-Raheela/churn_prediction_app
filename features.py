import pandas as pd

# Columns that represent extra services a customer can have
SERVICE_COLS = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new useful columns from the existing ones."""
    df = df.copy()

    # Average amount paid per month (+1 avoids division by zero for new customers)
    df["AvgChargePerMonth"] = df["TotalCharges"] / (df["tenure"] + 1)

    # How many services the customer is using
    df["NumServices"] = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS)

    # Group tenure (months) into simple stages of customer life
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-1y", "1-2y", "2-4y", "4-6y"]).astype(str)
    return df
