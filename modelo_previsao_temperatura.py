
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------
# 1. Load data from Excel file
# ------------------------------
@st.cache_data
def load_data():
    df = pd.read_excel("controle_de_temperatura.xlsx")
    df['Data'] = pd.to_datetime(df['Data'], format='%d/%m/%Y')
    df['Dia'] = df['Data'].dt.day
    df['Mês'] = df['Data'].dt.month
    df['DiaSemana'] = df['Data'].dt.dayofweek
    return df

df = load_data()

# Features sem horário
features = ['Dia', 'Mês', 'DiaSemana']
X = df[features]
y_temp = df['Temperatura (°C)']
y_umid = df['Umidade (%)']

# ------------------------------
# 2. Chronological split (70/20/10)
# ------------------------------
n = len(df)
train_end = int(n * 0.7)
test_end = int(n * 0.9)

X_train, y_temp_train, y_umid_train = X.iloc[:train_end], y_temp.iloc[:train_end], y_umid.iloc[:train_end]
X_test, y_temp_test, y_umid_test = X.iloc[train_end:test_end], y_temp.iloc[train_end:test_end], y_umid.iloc[train_end:test_end]
X_val, y_temp_val, y_umid_val = X.iloc[test_end:], y_temp.iloc[test_end:], y_umid.iloc[test_end:]

# ------------------------------
# 3. Models and evaluation
# ------------------------------
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
}

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_val_scaled = scaler.transform(X_val)

results = []
best_overall_score = -np.inf
best_model_name = None
best_model_temp = None
best_model_umid = None

for name, model in models.items():
    if name in ['Linear Regression', 'SVR']:
        X_tr = X_train_scaled
        X_te = X_test_scaled
        X_v = X_val_scaled
    else:
        X_tr = X_train
        X_te = X_test
        X_v = X_val

    # Temperature
    model_temp = model.__class__()
    model_temp.fit(X_tr, y_temp_train)
    pred_temp_val = model_temp.predict(X_v)
    r2_temp = r2_score(y_temp_val, pred_temp_val)
    mae_temp = mean_absolute_error(y_temp_val, pred_temp_val)
    rmse_temp = np.sqrt(mean_squared_error(y_temp_val, pred_temp_val))

    # Humidity
    model_umid = model.__class__()
    model_umid.fit(X_tr, y_umid_train)
    pred_umid_val = model_umid.predict(X_v)
    r2_umid = r2_score(y_umid_val, pred_umid_val)
    mae_umid = mean_absolute_error(y_umid_val, pred_umid_val)
    rmse_umid = np.sqrt(mean_squared_error(y_umid_val, pred_umid_val))

    avg_r2 = (r2_temp + r2_umid) / 2
    results.append({
        'Modelo': name,
        'R² Temp': round(r2_temp, 3),
        'MAE Temp': round(mae_temp, 2),
        'RMSE Temp': round(rmse_temp, 2),
        'R² Umid': round(r2_umid, 3),
        'MAE Umid': round(mae_umid, 2),
        'RMSE Umid': round(rmse_umid, 2),
        'R² Médio': round(avg_r2, 3)
    })

    if avg_r2 > best_overall_score:
        best_overall_score = avg_r2
        best_model_name = name
        best_model_temp = model_temp
        best_model_umid = model_umid

# ------------------------------
# 4. Streamlit UI
# ------------------------------
st.set_page_config(page_title="Previsão Temperatura e Umidade", layout="wide")
st.title("📊 Previsão de Temperatura e Umidade")
st.markdown("Dados carregados de: **controle_de_temperatura.xlsx** (horário desconsiderado)")

st.subheader("📋 Dados Utilizados")
st.dataframe(df)

st.subheader("📈 Comparação de Modelos (Validação)")
results_df = pd.DataFrame(results).set_index('Modelo')
st.dataframe(results_df)

st.subheader(f"🏆 Modelo Vencedor: **{best_model_name}**")
st.write(f"R² médio na validação: {best_overall_score:.3f}")

# Previsão com base apenas na data
st.subheader("🔮 Fazer Previsão")
data_input = st.date_input("Data", value=pd.to_datetime("2026-04-02"))
dia = data_input.day
mes = data_input.month
dia_semana = data_input.weekday()

if st.button("Prever"):
    input_df = pd.DataFrame([[dia, mes, dia_semana]], columns=features)
    if best_model_name in ['Linear Regression', 'SVR']:
        input_scaled = scaler.transform(input_df)
    else:
        input_scaled = input_df
    temp_pred = best_model_temp.predict(input_scaled)[0]
    umid_pred = best_model_umid.predict(input_scaled)[0]
    st.success(f"Temperatura prevista: {temp_pred:.1f} °C  |  Umidade prevista: {umid_pred:.1f} %")