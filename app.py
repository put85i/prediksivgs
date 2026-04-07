import os
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])


def load_and_prepare(filepath):
    """
    Baca CSV dengan deteksi otomatis separator (; atau ,).
    Mendukung dua format dataset:
      - Format lama : kolom 'Year' dan 'Global_Sales'
      - Format baru : kolom 'release_date' (DD/MM/YYYY) dan 'total_sales'
    Mengembalikan DataFrame dengan kolom standar: Year, Global_Sales.
    """
    # --- 1. Deteksi separator ---
    try:
        df = pd.read_csv(filepath, sep=';', on_bad_lines='skip')
        if len(df.columns) <= 1:
            df = pd.read_csv(filepath, sep=',', on_bad_lines='skip')
    except Exception:
        df = pd.read_csv(filepath, sep=',', on_bad_lines='skip')

    cols = [c.strip() for c in df.columns]
    df.columns = cols

    # --- 2. Format lama: Year + Global_Sales ---
    if 'Year' in cols and 'Global_Sales' in cols:
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        df['Global_Sales'] = pd.to_numeric(df['Global_Sales'], errors='coerce')
        df = df.dropna(subset=['Year', 'Global_Sales'])
        return df[['Year', 'Global_Sales']], 'juta unit'

    # --- 3. Format baru: release_date + total_sales ---
    if 'release_date' in cols and 'total_sales' in cols:
        # Ekstrak tahun dari tanggal DD/MM/YYYY
        df['Year'] = pd.to_datetime(
            df['release_date'], dayfirst=True, errors='coerce'
        ).dt.year
        df['total_sales'] = pd.to_numeric(df['total_sales'], errors='coerce')
        df = df.dropna(subset=['Year', 'total_sales'])
        df = df.rename(columns={'total_sales': 'Global_Sales'})
        return df[['Year', 'Global_Sales']], 'ribu unit'

    raise ValueError(
        "Kolom yang dibutuhkan tidak ditemukan. "
        "Dataset harus memiliki ('Year' + 'Global_Sales') "
        "atau ('release_date' + 'total_sales')."
    )


@app.route('/', methods=['GET', 'POST'])
def index():
    plot_url = None
    predictions_table = []
    error = None
    tahun_target = None
    prediksi_hasil = None
    satuan = None
    r2, mae, mse = None, None, None

    if request.method == 'POST':
        file = request.files.get('file_csv')
        tahun_input = request.form.get('tahun_prediksi')

        if file and file.filename != '':
            try:
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filepath)

                # Muat & standarisasi dataset
                df, satuan = load_and_prepare(filepath)

                if df.empty:
                    error = "Data kosong setelah dibersihkan. Pastikan kolom berisi angka."
                else:
                    X = df[['Year']]
                    y = df['Global_Sales']

                    # Split untuk evaluasi
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )

                    # Hitung metrik dari test set
                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    y_pred_test = model.predict(X_test)

                    r2  = round(float(r2_score(y_test, y_pred_test)), 4)
                    mae = round(float(mean_absolute_error(y_test, y_pred_test)), 4)
                    mse = round(float(mean_squared_error(y_test, y_pred_test)), 4)

                    # Re-train dengan seluruh data untuk prediksi final
                    model.fit(X, y)

                    tahun_target = int(tahun_input) if tahun_input else 2026
                    pred_val = model.predict([[tahun_target]])[0]
                    prediksi_hasil = round(float(pred_val), 2)

                    # Grafik
                    plt.rcdefaults()
                    fig, ax = plt.subplots(figsize=(8, 5))
                    fig.patch.set_facecolor('#1a1a2e')
                    ax.set_facecolor('#16213e')

                    ax.scatter(X, y, color='#4e73df', alpha=0.5, s=30, label="Data Historis")
                    x_line = np.linspace(X['Year'].min(), tahun_target, 300).reshape(-1, 1)
                    ax.plot(x_line, model.predict(x_line),
                            color='#ff2e63', linewidth=2, label="Garis Tren")
                    ax.scatter([tahun_target], [prediksi_hasil],
                               color='#22d1ee', s=200, edgecolors='white', zorder=5,
                               label=f"Prediksi {tahun_target}")

                    ax.set_xlabel("Tahun", color='#e9ecef')
                    ax.set_ylabel(f"Penjualan ({satuan})", color='#e9ecef')
                    ax.set_title("Regresi Linear — Penjualan Video Game Global",
                                 color='#22d1ee', fontsize=12, fontweight='bold')
                    ax.tick_params(colors='#e9ecef')
                    for spine in ax.spines.values():
                        spine.set_edgecolor('#4e73df')
                    ax.legend(facecolor='#0f3460', edgecolor='#4e73df', labelcolor='#e9ecef')

                    img = io.BytesIO()
                    plt.savefig(img, format='png', bbox_inches='tight',
                                facecolor=fig.get_facecolor())
                    img.seek(0)
                    plot_url = base64.b64encode(img.getvalue()).decode()
                    plt.close(fig)

            except ValueError as ve:
                error = str(ve)
            except Exception as e:
                error = f"Sistem Error: {str(e)}"

    return render_template(
        'index.html',
        plot_url=plot_url,
        predictions_table=predictions_table,
        error=error,
        tahun_target=tahun_target,
        prediksi_hasil=prediksi_hasil,
        satuan=satuan,
        r2=r2,
        mae=mae,
        mse=mse
    )


if __name__ == '__main__':
    app.run(debug=True)