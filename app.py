import os
import io
import base64
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

@app.route('/', methods=['GET', 'POST'])
def index():
    plot_url = None
    mae = None
    mse = None
    r2 = None
    predictions_table = []
    error = None
    tahun_target = None
    prediksi_hasil = None

    if request.method == 'POST':
        if 'file_csv' not in request.files:
            error = "File tidak ditemukan."
        else:
            file = request.files['file_csv']
            # Ambil tahun dari input form (default ke tahun berikutnya jika kosong)
            tahun_input = request.form.get('tahun_prediksi')
            
            if file.filename == '':
                error = "Tidak ada file yang dipilih."
            else:
                try:
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                    file.save(filepath)

                    df = pd.read_csv(filepath, sep=';')
                    df = df.dropna(subset=['Year', 'Global_Sales'])
                    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
                    df = df.dropna(subset=['Year'])
                    df['Year'] = df['Year'].astype(int)
                    
                    X = df[['Year']]
                    y = df['Global_Sales']

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    # LOGIKA DINAMIS: Gunakan tahun dari input dosen
                    if tahun_input:
                        tahun_target = int(tahun_input)
                    else:
                        tahun_target = int(df['Year'].max()) + 1
                    
                    pred_val = model.predict([[tahun_target]])[0]
                    prediksi_hasil = round(float(pred_val), 2)

                    # Evaluasi
                    mae = round(mean_absolute_error(y_test, y_pred), 2)
                    mse = round(mean_squared_error(y_test, y_pred), 2)
                    r2 = round(r2_score(y_test, y_pred), 2)

                    # Grafik
                    plt.figure(figsize=(8, 5))
                    plt.scatter(X, y, color='blue', alpha=0.3, label="Data Historis")
                    plt.plot(X_test, model.predict(X_test), color='red', linewidth=2, label="Garis Tren")
                    plt.scatter([tahun_target], [prediksi_hasil], color='green', s=150, edgecolors='black', label=f"Prediksi {tahun_target}")
                    plt.xlabel("Tahun")
                    plt.ylabel("Global Sales")
                    plt.title(f"Analisis Regresi: Prediksi Tahun {tahun_target}")
                    plt.legend()
                    
                    img = io.BytesIO()
                    plt.savefig(img, format='png', bbox_inches='tight')
                    img.seek(0)
                    plot_url = base64.b64encode(img.getvalue()).decode()
                    plt.close()

                    # Data Tabel
                    X_test_list = X_test.values.flatten()
                    y_test_list = y_test.values
                    for i in range(min(len(y_pred), 10)):
                        predictions_table.append({
                            'X_val': int(X_test_list[i]),
                            'Pred': round(float(y_pred[i]), 2),
                            'Actual': round(float(y_test_list[i]), 2)
                        })

                except Exception as e:
                    error = f"Error: {str(e)}"

    return render_template('index.html', plot_url=plot_url, mae=mae, mse=mse, r2=r2, 
                           predictions_table=predictions_table, error=error,
                           tahun_target=tahun_target, prediksi_hasil=prediksi_hasil)

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)