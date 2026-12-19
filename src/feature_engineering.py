import pandas as pd

WEATHER_MAP = {'Low': 1, 'Medium': 2, 'High': 3}

BASE_FEATURES = [
    'current_stock',
    'daily_demand',
    'lead_time_days',
    'supplier_reliability_score',
    'promotion_active_enc',
    'weather_impact_enc',
    'days_of_coverage',
    'stock_gap',
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['days_of_coverage'] = df['current_stock'] / df['daily_demand']
    df['stock_gap'] = df['current_stock'] - df['daily_demand'] * df['lead_time_days']
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['promotion_active_enc'] = (df['promotion_active'] == 'Yes').astype(int)
    df['weather_impact_enc'] = df['weather_impact'].map(WEATHER_MAP)
    df['target'] = (df['stockout_risk'] == 'Yes').astype(int)
    return df


def prepare_full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    df = add_engineered_features(df)
    df = encode_categorical(df)
    return df


def build_feature_matrix(df: pd.DataFrame, use_store: bool = True):
    if use_store:
        store_dummies = pd.get_dummies(df['store_id'], prefix='store')
        X = pd.concat([df[BASE_FEATURES], store_dummies], axis=1)
    else:
        X = df[BASE_FEATURES].copy()
    y = df['target']
    return X, y