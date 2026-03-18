import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# função para carregar o dataset
def get_data():
    return pd.read_csv('data.csv')

# função para treinar o modelo
def train_model():
    data = get_data()
    x = data.drop('MEDV', axis=1)
    y = data['MEDV']
    rf_regressor = RandomForestRegressor()
    rf_regressor.fit(x, y)
    return rf_regressor

# carregando dados
data = get_data()

# treinando modelo
model = train_model()

# título
st.title("Data App - Prevendo valores de imóveis")

# subtítulo
st.markdown("App de Machine Learning para prever valores de imóveis.")

# seleção de colunas
st.subheader("Visualização dos dados")

defaultcols = ['RM', 'PTRATIO', 'CRIM', 'MEDV']
cols = st.multiselect('Atributos', data.columns.tolist(), default=defaultcols)

st.dataframe(data[cols].head(10))

# gráfico
st.subheader('Distribuição de imóveis por preço')

faixa_valores = st.slider('Faixa de preço', float(data.MEDV.min()), 150., (10.0, 100.0))

dados = data[data['MEDV'].between(faixa_valores[0], faixa_valores[1])]

fig = px.histogram(dados, x='MEDV', nbins=100, title='Distribuição de Preços')
st.plotly_chart(fig)

# sidebar
st.sidebar.subheader('Defina os atributos do imóvel')

crim = st.sidebar.number_input('Taxa de criminalidade', value=float(data.CRIM.mean()))
indus = st.sidebar.number_input("Proporção de indústrias", value=float(data.INDUS.mean()))
chas = st.sidebar.selectbox('Faz limite com o rio?', ('Sim', 'Não'))
chas = 1 if chas == "Sim" else 0
nox = st.sidebar.number_input('Concentração de óxido nítrico', value=float(data.NOX.mean()))
rm = st.sidebar.number_input('Número de quartos', value=1)
ptratio = st.sidebar.number_input('Índice alunos/professor', value=float(data.PTRATIO.mean()))

# botão
if st.sidebar.button('Realizar predição'):
    result = model.predict([[crim, indus, chas, nox, rm, ptratio]])
    valor = 'US $ ' + str(round(result[0] * 10, 2))
    st.subheader('Valor previsto:')
    st.write(valor)