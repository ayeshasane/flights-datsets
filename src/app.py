import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt


@st.cache_data
def load_default_csv():
    return pd.read_csv(Path(__file__).parents[1] / 'flights.csv')


@st.cache_data
def load_model(model_path: str = 'models/rf_model.joblib'):
    return joblib.load(model_path)


def make_lag_features_from_series(series: pd.Series, nlags: int):
    arr = []
    for lag in range(1, nlags + 1):
        arr.append(series.shift(lag))
    return arr


def recursive_forecast(model, history: pd.Series, n_periods: int, nlags: int):
    preds = []
    hist = history.copy().reset_index(drop=True)
    for _ in range(n_periods):
        last_vals = hist.iloc[-nlags:].values[::-1]
        # model expects [lag1, lag2, ...]
        x = np.array(last_vals).reshape(1, -1)
        yhat = model.predict(x)[0]
        preds.append(float(yhat))
        hist = pd.concat([hist, pd.Series([yhat])], ignore_index=True)
    return preds


def main():
    st.title('Flights — Forecasting Demo')

    st.sidebar.header('Data & Model')
    uploaded = st.sidebar.file_uploader('Upload flights CSV', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        df = load_default_csv()

    st.write('Sample data')
    st.dataframe(df.head())

    model_info = None
    try:
        model_info = load_model()
    except Exception as e:
        st.error('Model not found. Run the training script first: python src/train_model.py')
        st.stop()

    model = model_info['model']
    nlags = int(model_info['nlags'])

    # prepare series
    df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'], format='%Y-%B')
    df = df.sort_values('date').reset_index(drop=True)
    series = df['passengers']

    n_forecast = st.sidebar.slider('Forecast months', min_value=1, max_value=36, value=12)

    st.sidebar.markdown('Model NLAGS: **{}**'.format(nlags))

    preds = recursive_forecast(model, series, n_forecast, nlags)

    last_date = df['date'].iloc[-1]
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=n_forecast, freq='MS')

    forecast_df = pd.DataFrame({'date': future_dates, 'forecast': preds})

    plot_df = pd.concat([df[['date','passengers']].rename(columns={'passengers':'value'}),
                         forecast_df.rename(columns={'forecast':'value'})], ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df['date'], df['passengers'], label='historical')
    ax.plot(forecast_df['date'], forecast_df['forecast'], label='forecast', linestyle='--')
    ax.set_xlabel('Date')
    ax.set_ylabel('Passengers')
    ax.legend()
    st.pyplot(fig)

    st.subheader('Forecast table')
    st.dataframe(forecast_df)

    csv = forecast_df.to_csv(index=False).encode('utf-8')
    st.download_button('Download forecast CSV', data=csv, file_name='forecast.csv', mime='text/csv')


if __name__ == '__main__':
    main()
