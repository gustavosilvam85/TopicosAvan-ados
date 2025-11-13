

import pandas as pd
import random
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Caminho do arquivo CSV local
CSV_PATH = "C:\\Users\\Gustavo\\Desktop\\Topicos\\b3_stocks_1994_2020.csv"
WINDOW_SIZE = 10  # últimos 10 dias

# ---------------- Carregar dados ----------------
def carregar_dados():
    df = pd.read_csv(CSV_PATH)
    print(f"Arquivo carregado Total de linhas: {len(df)}")
    return df

# ---------------- Heurísticas ----------------
def heuristica_aleatoria():
    return random.choice(["Comprar", "Não comprar"])

def heuristica_simples(resultados):
    if len(resultados) < 2:
        return "N/A", 0.0
    today_close = resultados.iloc[-1]['close']
    yesterday_close = resultados.iloc[-2]['close']
    variacao = ((today_close - yesterday_close) / yesterday_close) * 100
    decisao = "Comprar" if variacao > 0 else "Não comprar"
    return decisao, variacao

# =====================================================
# ---------------- MACHINE LEARNING --------------------
# =====================================================
def preparar_dados_ml(df):
    df = df.copy()
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    df = df.dropna()

    X = df[['open', 'high', 'low', 'close', 'volume']]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    return X_train, X_test, y_train, y_test

def treinar_modelo_ml(X_train, y_train):
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo

def prever_ml(modelo, X_test):
    ultimo = pd.DataFrame([X_test.iloc[-1]], columns=X_test.columns)
    prob = modelo.predict_proba(ultimo)[0][1]
    decisao = "Comprar" if prob > 0.5 else "Não comprar"

    explicacao = (
        f"O modelo de Machine Learning prevê {prob*100:.2f}% de chance de alta "
        f"baseado nas últimas características da ação."
    )

    return decisao, explicacao

# =====================================================
# ---------------- DEEP LEARNING -----------------------
# =====================================================
def preparar_dados_para_lstm(df):
    features = df[['open', 'high', 'low', 'close', 'volume']].values
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    X, y = [], []
    for i in range(WINDOW_SIZE, len(features_scaled)-1):
        X.append(features_scaled[i-WINDOW_SIZE:i])
        y.append(1 if df.iloc[i+1]['close'] > df.iloc[i]['close'] else 0)
    return np.array(X), np.array(y), scaler

def treinar_modelo_dl(X, y):
    model = Sequential()
    model.add(LSTM(50, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)
    return model

def prever_dl(model, X, df):
    pred = model.predict(X[-1].reshape(1, X.shape[1], X.shape[2]), verbose=0)[0][0]
    decisao = "Comprar" if pred > 0.5 else "Não comprar"

    tendencia = df['close'].iloc[-WINDOW_SIZE:].pct_change().mean() * 100
    volume_medio = df['volume'].iloc[-WINDOW_SIZE:].mean()

    if decisao == "Comprar":
        explicacao = (
            f"O modelo prevê uma chance de {pred*100:.2f}% de alta. "
            f"Nos últimos {WINDOW_SIZE} dias, a variação média foi de {tendencia:.2f}%, "
            f"indicando tendência de alta com volume médio de {volume_medio:.0f}."
        )
    else:
        explicacao = (
            f"O modelo prevê apenas {pred*100:.2f}% de chance de alta. "
            f"A variação média dos últimos {WINDOW_SIZE} dias foi de {tendencia:.2f}%, "
            f"indicando estabilidade ou leve queda no período."
        )

    return decisao, explicacao

# =====================================================
# ---------------- CONSULTA FINAL ----------------------
# =====================================================
def consultar_acao(df):
    while True:
        codigo = input("\nDigite o código da ação (ex: ITUB4 ou ENTER para sair): ").upper().strip()
        if codigo == "":
            break
        
        resultados = df[df['ticker'].astype(str).str.upper() == codigo].reset_index(drop=True)
        if resultados.empty:
            print(f"Nenhum resultado encontrado para {codigo}.")
            continue

        row = resultados.iloc[-1]
        data = row['datetime']
        open_ = row['open']
        close = row['close']
        high = row['high']
        low = row['low']
        volume = row['volume']

        aleatoria = heuristica_aleatoria()
        simples, variacao = heuristica_simples(resultados)

        # MACHINE LEARNING
        if len(resultados) > 30:
            X_train, X_test, y_train, y_test = preparar_dados_ml(resultados)
            modelo_ml = treinar_modelo_ml(X_train, y_train)
            ml_decisao, ml_explicacao = prever_ml(modelo_ml, X_test)
        else:
            ml_decisao, ml_explicacao = "N/A", "Poucos dados para treinar o modelo de Machine Learning."

        # DEEP LEARNING
        if len(resultados) > WINDOW_SIZE + 1:
            X, y, scaler = preparar_dados_para_lstm(resultados)
            model = treinar_modelo_dl(X, y)
            dl_decisao, explicacao_dl = prever_dl(model, X, resultados)
        else:
            dl_decisao, explicacao_dl = "N/A", "Poucos dados para treinar o modelo de Deep Learning."

        print(f"\nÚltimo registro da ação {codigo}:")
        print(f"{data}  {codigo}  {open_:.2f}  {close:.2f}  {high:.2f}  {low:.2f}  {volume}")
        print(f"Aleatória: {aleatoria}")
        print(f"Simples: {simples} ({variacao:.2f}% em relação ao dia anterior)")
        print(f"Machine Learning: {ml_decisao} ({ml_explicacao})")
        print(f"Deep Learning: {dl_decisao} ({explicacao_dl})")

def main():
    df = carregar_dados()
    consultar_acao(df)

if __name__ == "__main__":
    main()