import pandas as pd

CAT_COLS = ["type"]
NUM_COLS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns se model ke features banata hai."""
    df = df.copy()
    # Balance ka hisaab match nahi hota to fraud ka chance badhta hai
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return df[CAT_COLS + NUM_COLS]