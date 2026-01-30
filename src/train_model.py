import os
from pathlib import Path
import json

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Expecting columns: year, month, passengers
    df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'], format='%Y-%B')
    df = df.sort_values('date').reset_index(drop=True)
    return df


def make_lag_features(series: pd.Series, nlags: int = 12) -> pd.DataFrame:
    df = pd.DataFrame({'y': series.values})
    for lag in range(1, nlags + 1):
        df[f'lag_{lag}'] = df['y'].shift(lag)
    return df


def train_and_save(csv_path: str, model_dir: str = 'models'):
    src = Path(csv_path)
    df = load_data(src)
    series = df['passengers']

    nlags = 12
    feat = make_lag_features(series, nlags).dropna().reset_index(drop=True)

    X = feat[[f'lag_{i}' for i in range(1, nlags + 1)]].values
    y = feat['y'].values

    # Use last 12 rows as test
    test_size = 12
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))

    os.makedirs(model_dir, exist_ok=True)
    model_path = Path(model_dir) / 'rf_model.joblib'
    meta = {
        'nlags': nlags,
        'mae': mae,
        'train_last_date': df['date'].iloc[-test_size-1].strftime('%Y-%m-%d') if len(df) > test_size else None,
    }

    joblib.dump({'model': model, 'nlags': nlags}, model_path)
    with open(Path(model_dir) / 'metrics.json', 'w') as f:
        json.dump(meta, f)

    print('Model saved to', model_path)
    print('MAE on last', test_size, 'months:', mae)


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--csv', default=str(Path(__file__).parents[1] / 'flights.csv'))
    p.add_argument('--out', default='models')
    args = p.parse_args()
    train_and_save(args.csv, args.out)
