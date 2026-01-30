import threading
import subprocess
import json
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt


BASE = Path(__file__).parents[1]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'], format='%Y-%B')
    df = df.sort_values('date').reset_index(drop=True)
    return df


def load_model(model_path: Path = BASE / 'models' / 'rf_model.joblib'):
    if not model_path.exists():
        return None
    data = joblib.load(model_path)
    return data


def recursive_forecast(model, history: pd.Series, n_periods: int, nlags: int):
    preds = []
    hist = history.copy().reset_index(drop=True)
    for _ in range(n_periods):
        last_vals = hist.iloc[-nlags:].values[::-1]
        x = np.array(last_vals).reshape(1, -1)
        yhat = model.predict(x)[0]
        preds.append(float(yhat))
        hist = pd.concat([hist, pd.Series([yhat])], ignore_index=True)
    return preds


class App:
    def __init__(self, root):
        self.root = root
        root.title('Flights Forecast — Desktop')
        self.df = None
        self.model_info = None

        # Top frame for controls
        ctrl = ttk.Frame(root)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        ttk.Button(ctrl, text='Open CSV', command=self.open_csv).pack(side=tk.LEFT)
        ttk.Button(ctrl, text='Train Model', command=self.train_model).pack(side=tk.LEFT, padx=6)

        ttk.Label(ctrl, text='Forecast months:').pack(side=tk.LEFT, padx=(10, 2))
        self.nspin = tk.Spinbox(ctrl, from_=1, to=36, width=5)
        self.nspin.pack(side=tk.LEFT)

        ttk.Button(ctrl, text='Forecast', command=self.on_forecast).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text='Save Forecast CSV', command=self.save_forecast).pack(side=tk.LEFT, padx=6)

        # Matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Table for forecast
        self.tree = ttk.Treeview(root, columns=('date', 'forecast'), show='headings', height=8)
        self.tree.heading('date', text='Date')
        self.tree.heading('forecast', text='Forecast')
        self.tree.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        # status
        self.status = tk.StringVar(value='Ready')
        ttk.Label(root, textvariable=self.status).pack(side=tk.BOTTOM, fill=tk.X)

        # load defaults
        default_csv = BASE / 'flights.csv'
        if default_csv.exists():
            try:
                self.df = load_csv(default_csv)
            except Exception:
                self.df = None

        self.reload_model()
        self.draw_initial()

    def draw_initial(self):
        self.ax.clear()
        if self.df is not None:
            self.ax.plot(self.df['date'], self.df['passengers'], label='historical')
        self.ax.set_title('Flights')
        self.ax.set_xlabel('Date')
        self.ax.set_ylabel('Passengers')
        self.ax.legend()
        self.canvas.draw()

    def open_csv(self):
        p = filedialog.askopenfilename(filetypes=[('CSV', '*.csv')], initialdir=BASE)
        if not p:
            return
        try:
            self.df = load_csv(Path(p))
            self.status.set(f'Loaded {p}')
            self.draw_initial()
        except Exception as e:
            messagebox.showerror('Error', f'Failed to load CSV: {e}')

    def reload_model(self):
        self.model_info = load_model()
        if self.model_info is None:
            self.status.set('Model not found — train model')
        else:
            self.status.set('Model loaded')

    def train_model(self):
        def _run():
            try:
                self.status.set('Training model...')
                subprocess.run(["python", str(BASE / 'src' / 'train_model.py')], check=True)
                self.reload_model()
                messagebox.showinfo('Done', 'Model trained and saved to models/rf_model.joblib')
            except subprocess.CalledProcessError as e:
                messagebox.showerror('Error', f'Training failed: {e}')
            finally:
                self.status.set('Ready')

        threading.Thread(target=_run, daemon=True).start()

    def on_forecast(self):
        if self.df is None:
            messagebox.showwarning('No data', 'Load a CSV first')
            return
        if self.model_info is None:
            messagebox.showwarning('No model', 'Train or load a model first')
            return

        model = self.model_info['model']
        nlags = int(self.model_info['nlags'])
        n = int(self.nspin.get())

        series = self.df['passengers']
        preds = recursive_forecast(model, series, n, nlags)

        last_date = self.df['date'].iloc[-1]
        future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(), periods=n, freq='MS')
        self.forecast_df = pd.DataFrame({'date': future_dates, 'forecast': preds})

        # update plot
        self.ax.clear()
        self.ax.plot(self.df['date'], self.df['passengers'], label='historical')
        self.ax.plot(self.forecast_df['date'], self.forecast_df['forecast'], label='forecast', linestyle='--')
        self.ax.legend()
        self.canvas.draw()

        # update table
        for i in self.tree.get_children():
            self.tree.delete(i)
        for _, row in self.forecast_df.iterrows():
            self.tree.insert('', 'end', values=(row['date'].strftime('%Y-%m-%d'), f"{row['forecast']:.2f}"))

        self.status.set('Forecast ready')

    def save_forecast(self):
        if not hasattr(self, 'forecast_df'):
            messagebox.showwarning('No forecast', 'Run a forecast first')
            return
        p = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV','*.csv')], initialdir=BASE)
        if not p:
            return
        try:
            self.forecast_df.to_csv(p, index=False)
            messagebox.showinfo('Saved', f'Forecast saved to {p}')
        except Exception as e:
            messagebox.showerror('Error', f'Failed to save: {e}')


def main():
    root = tk.Tk()
    app = App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
