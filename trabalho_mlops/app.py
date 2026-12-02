"""Aplicativo Streamlit — previsão de aprovação de empréstimo (Loan Prediction).

O app faz as três coisas exigidas no enunciado:
  1. recebe os dados de um pedido de empréstimo novo pela tela;
  2. mostra a previsão (e a probabilidade);
  3. grava cada previsão em registros/previsoes.csv (data e hora, entradas, resultado e nº do experimento).

Executar:  streamlit run app.py
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent
ARQ_MODELO = RAIZ / "modelos" / "modelo.joblib"
ARQ_META = RAIZ / "modelos" / "metadados.json"
ARQ_LOG = RAIZ / "registros" / "previsoes.csv"
ARQ_BASE = RAIZ / "dados" / "emprestimos.csv"
FUSO = ZoneInfo("America/Fortaleza")

st.set_page_config(page_title="Previsão de aprovação de empréstimo", page_icon="🏦", layout="wide")

# ---------------------------------------------------------------- textos amigáveis
ROTULOS = {
    "Gender": "Gênero", "Married": "Casado(a)", "Dependents": "Dependentes", "Education": "Escolaridade",
    "Self_Employed": "Trabalha por conta própria", "ApplicantIncome": "Renda mensal do solicitante",
    "CoapplicantIncome": "Renda mensal do co-solicitante", "LoanAmount": "Valor do empréstimo (milhares)",
    "Loan_Amount_Term": "Prazo (meses)", "Credit_History": "Histórico de crédito dentro das regras",
    "Property_Area": "Área do imóvel",
}
VALORES = {
    "Yes": "Sim", "No": "Não", "Male": "Masculino", "Female": "Feminino",
    "Graduate": "Superior completo", "Not Graduate": "Sem superior completo",
    "Urban": "Urbana", "Semiurban": "Semiurbana", "Rural": "Rural", "3+": "3 ou mais",
}
GRUPOS = [
    ("👤 Perfil do solicitante", ["Gender", "Married", "Dependents", "Education", "Self_Employed"]),
    ("💰 Renda e empréstimo", ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]),
    ("🏠 Crédito e imóvel", ["Credit_History", "Property_Area"]),
]
# Exemplos prontos para demonstração (botões na barra lateral). Só valem para colunas que existem no modelo.
EXEMPLOS = {
    "⚠️ Pedido de alto risco": {"Gender": "Male", "Married": "No", "Dependents": "0", "Education": "Not Graduate",
                                "Self_Employed": "No", "ApplicantIncome": 2500, "CoapplicantIncome": 0.0,
                                "LoanAmount": 150.0, "Loan_Amount_Term": 360.0, "Credit_History": "No", "Property_Area": "Rural"},
    "✅ Pedido de baixo risco": {"Gender": "Male", "Married": "Yes", "Dependents": "1", "Education": "Graduate",
                                 "Self_Employed": "No", "ApplicantIncome": 6000, "CoapplicantIncome": 2000.0,
                                 "LoanAmount": 120.0, "Loan_Amount_Term": 360.0, "Credit_History": "Yes", "Property_Area": "Semiurban"},
}
AJUDA = {"Credit_History": "Sim = o solicitante cumpriu as regras de crédito em empréstimos anteriores.",
         "LoanAmount": "Em milhares (ex.: 120 = 120 mil).", "Loan_Amount_Term": "Prazo total do empréstimo, em meses (360 = 30 anos).",
         "Dependents": "Quantas pessoas dependem da renda do solicitante."}
PASSO = {"ApplicantIncome": 500, "CoapplicantIncome": 500, "LoanAmount": 10, "Loan_Amount_Term": 12}
ROT_POS, ROT_NEG = "Provável negação", "Provável aprovação"   # classe positiva = pedido negado


# ---------------------------------------------------------------- carga do modelo
@st.cache_resource
def carregar_modelo():
    if not ARQ_MODELO.exists() or not ARQ_META.exists():
        return None, None
    return joblib.load(ARQ_MODELO), json.loads(ARQ_META.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- registro de previsões
def colunas_do_log(meta):
    return ["data_hora", "experimento", *meta["features"], "previsao", "probabilidade_negado"]


def gravar_previsao(meta, entrada, rotulo, prob):
    """Acrescenta uma linha ao CSV de registros. Se o formato mudou (outro modelo), guarda o arquivo antigo."""
    ARQ_LOG.parent.mkdir(exist_ok=True)
    cols = colunas_do_log(meta)
    if ARQ_LOG.exists():
        with open(ARQ_LOG, encoding="utf-8", newline="") as f:
            cabecalho = next(csv.reader(f), [])
        if cabecalho != cols:
            ARQ_LOG.rename(ARQ_LOG.with_name(f"previsoes_antigo_{datetime.now():%Y%m%d_%H%M%S}.csv"))
    novo = not ARQ_LOG.exists()
    linha = {"data_hora": datetime.now(FUSO).strftime("%Y-%m-%d %H:%M:%S"), "experimento": meta["experimento"],
             **entrada, "previsao": rotulo, "probabilidade_negado": round(prob, 4)}
    with open(ARQ_LOG, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if novo:
            w.writeheader()
        w.writerow(linha)


def ler_registro():
    return pd.read_csv(ARQ_LOG) if ARQ_LOG.exists() else None


# ---------------------------------------------------------------- exemplos prontos
def preencher_exemplo(nome, meta):
    """Callback dos botões: coloca os valores do exemplo nos campos (ignora o que o modelo não usa)."""
    for col, v in EXEMPLOS[nome].items():
        if col in meta["numericas"]:
            n = meta["numericas"][col]
            st.session_state[col] = int(v) if n["inteiro"] else float(v)
        elif col in meta["categoricas"] and v in meta["categoricas"][col]:
            st.session_state[col] = v


def barra_lateral(meta):
    with st.sidebar:
        st.header("Configurações")
        st.caption("Atalhos para a demonstração: preenchem o formulário com um pedido de exemplo.")
        for nome in EXEMPLOS:
            st.button(nome, on_click=preencher_exemplo, args=(nome, meta), width="stretch")
        st.divider()
        st.caption(f"Modelo: experimento nº {meta['experimento']}  \nNega se a probabilidade for ≥ {meta['limiar']:.0%}")


# ---------------------------------------------------------------- formulário
def campo(col, meta):
    rotulo, ajuda = ROTULOS.get(col, col), AJUDA.get(col)
    if col in meta["numericas"]:
        n = meta["numericas"][col]
        if col not in st.session_state:  # valor inicial vai pelo session_state (os botões de exemplo mudam o mesmo valor)
            st.session_state[col] = int(n["padrao"]) if n["inteiro"] else float(n["padrao"])
        if n["inteiro"]:
            return st.number_input(rotulo, int(n["min"]), int(n["max"] * 2), step=PASSO.get(col, 1), help=ajuda, key=col)
        return st.number_input(rotulo, float(n["min"]), float(n["max"] * 1.5), step=float(PASSO.get(col, 1)), help=ajuda, key=col)
    opcoes = meta["categoricas"][col]
    return st.selectbox(rotulo, opcoes, format_func=lambda v: VALORES.get(v, v), help=ajuda, key=col)


def formulario(meta):
    entrada, restantes = {}, [c for c in meta["features"]]
    with st.form("formulario_cliente"):
        colunas = st.columns(len(GRUPOS))
        for coluna, (titulo, cols) in zip(colunas, GRUPOS):
            with coluna:
                st.markdown(f"**{titulo}**")
                for c in cols:
                    if c in meta["features"]:
                        entrada[c] = campo(c, meta)
                        restantes.remove(c)
        if restantes:  # colunas que não estão em nenhum grupo (caso o modelo mude)
            st.markdown("**Outros dados**")
            for c in restantes:
                entrada[c] = campo(c, meta)
        enviado = st.form_submit_button("🔮 Fazer previsão", type="primary", width="stretch")
    return enviado, entrada


# ---------------------------------------------------------------- páginas
def aba_previsao(modelo, meta):
    st.markdown("Preencha os dados do pedido e clique em **Fazer previsão**. Cada previsão fica registrada na aba *Registro de previsões*.")
    enviado, entrada = formulario(meta)
    if enviado:
        df = pd.DataFrame([entrada])[meta["features"]]
        prob = float(modelo.predict_proba(df)[0, 1])
        negado = prob >= meta["limiar"]
        rotulo = ROT_POS if negado else ROT_NEG
        gravar_previsao(meta, entrada, rotulo, prob)
        c1, c2, c3 = st.columns([1.3, 1, 1])
        if negado:
            c1.error(f"### ⚠️ {rotulo}\nRisco alto: vale uma análise mais cuidadosa do pedido.")
        else:
            c1.success(f"### ✅ {rotulo}\nRisco baixo de negação.")
        c2.metric("Probabilidade de negação", f"{prob:.1%}")
        c3.metric("Experimento que gerou o modelo", f"nº {meta['experimento']}")
        st.progress(prob)
        st.caption(f"Previsão gravada em `registros/previsoes.csv` · regra: nega se probabilidade ≥ {meta['limiar']:.0%}")


def aba_registro(meta):
    reg = ler_registro()
    if reg is None or reg.empty:
        st.info("Nenhuma previsão registrada ainda. Faça uma na aba *Nova previsão*.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Previsões registradas", len(reg))
    c2.metric("Previstos como negação", int((reg["previsao"] == ROT_POS).sum()))
    c3.metric("Último registro", str(reg["data_hora"].iloc[-1]))
    destaque = ["data_hora", "experimento", "previsao", "probabilidade_negado"]  # o que importa primeiro na tela
    exibir = reg[destaque + [c for c in reg.columns if c not in destaque]]
    st.dataframe(exibir.iloc[::-1], width="stretch", hide_index=True,
                 column_config={"previsao": st.column_config.TextColumn("previsao", width="medium")})
    st.download_button("⬇️ Baixar registro (CSV)", reg.to_csv(index=False).encode("utf-8-sig"),
                       "previsoes.csv", "text/csv")


def aba_modelo(meta):
    m = meta["metricas_teste"]
    st.markdown(f"**Experimento nº {meta['experimento']}** — {meta['descricao']}")
    st.caption(f"{meta['tarefa']} · treinado com {meta['n_treino']:,} pedidos e avaliado em {meta['n_teste']:,} pedidos que ele nunca viu".replace(",", "."))
    cols = st.columns(5)
    for col, (nome, v) in zip(cols, m.items()):
        col.metric(nome, f"{v:.3f}" if nome in ("F1 (Negado)", "AUC") else f"{v:.1%}")
    st.markdown(
        "**Como ler:** *Recall* é a fração dos pedidos que realmente seriam negados e que o modelo consegue apontar; "
        "*Precisão* é a fração dos apontados que realmente seriam negados. Este modelo prioriza encontrar os pedidos de risco, "
        "aceitando mais alarmes falsos."
    )
    fig = RAIZ / "notebooks" / "figuras" / "modelo_publicado.png"
    if fig.exists():
        st.image(str(fig), width="stretch")
    st.caption(f"scikit-learn {meta['sklearn']} · treinado em {meta['treinado_em']}")


# ---------------------------------------------------------------- main
st.title("🏦 Previsão de aprovação de empréstimo")
st.caption("Base Loan Prediction · Trabalho Final de MLOps")

modelo, meta = carregar_modelo()
if modelo is None:
    st.error("Modelo não encontrado em `modelos/`. Rode o notebook `notebooks/experimentos.ipynb` até a seção 11.")
    st.stop()

@st.cache_data
def ler_base():
    return pd.read_csv(ARQ_BASE) if ARQ_BASE.exists() else None


def aba_base():
    """Mostra a base como ela vem no arquivo (equivalente a df.head(n) no notebook)."""
    base = ler_base()
    if base is None:
        st.info("Arquivo `dados/emprestimos.csv` não encontrado.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Linhas", f"{len(base):,}".replace(",", "."))
    c2.metric("Colunas", base.shape[1])
    c3.metric("Valores ausentes", int(base.isna().sum().sum()))
    n = st.slider("Quantas linhas mostrar (head)", 5, 100, 20, step=5)
    st.dataframe(base.head(n), width="stretch")
    st.caption("Tabela original, sem nenhum tratamento. Células vazias são os valores ausentes que o Pipeline preenche.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Valores ausentes por coluna**")
        aus = base.isna().sum()
        st.dataframe(aus[aus > 0].rename("ausentes"), width="stretch")
    with col_b:
        st.markdown("**Resumo das colunas numéricas** (`describe`)")
        st.dataframe(base.describe().T.round(1), width="stretch")
    if "Loan_Status" in base:
        st.markdown("**Alvo (`Loan_Status`)**: Y = aprovado, N = negado")
        st.bar_chart(base["Loan_Status"].value_counts())


barra_lateral(meta)
t1, t2, t3, t4 = st.tabs(["🔮 Nova previsão", "🗂️ Registro de previsões", "📊 Sobre o modelo", "📋 Base de dados"])
with t1:
    aba_previsao(modelo, meta)
with t2:
    aba_registro(meta)
with t3:
    aba_modelo(meta)
with t4:
    aba_base()
