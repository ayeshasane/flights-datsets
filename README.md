# Flights Forecast Demo

This workspace contains a small demo that trains a Random Forest on the monthly `flights.csv` (passengers) time series and provides a Streamlit GUI to forecast future months.

Quickstart

1. Create a Python environment and install requirements:

```bash
python -m pip install -r requirements.txt
```

2. Train the model (saves to `models/rf_model.joblib`):

```bash
python src/train_model.py
```

3. Run the GUI:

```bash
streamlit run src/app.py
```

The app shows historical values and lets you forecast 1–36 months ahead.
