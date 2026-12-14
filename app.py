"""Interface de chat.  Execute com:  streamlit run app.py"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from assistente_ti import criar_assistente  # noqa: E402

st.set_page_config(page_title="Assistente de TI", page_icon="🛟")
st.title("🛟 Assistente de Suporte de TI")
st.caption("Busca semântica + RAG sobre uma base de conhecimento fictícia de suporte N1.")

with st.sidebar:
    st.header("Configuração")
    motor = st.radio("Motor de busca", ["embeddings", "tfidf"],
                     help="embeddings: busca por significado | tfidf: busca por palavras")
    opcoes_gerador = ["extrativo"] + (["gemini"] if os.environ.get("GEMINI_API_KEY") else [])
    gerador = st.radio("Gerador da resposta", opcoes_gerador,
                       help="gemini aparece quando a variável GEMINI_API_KEY está definida")
    mostrar_fontes = st.checkbox("Mostrar trechos recuperados", value=True)


@st.cache_resource(show_spinner="Carregando a base de conhecimento...")
def carregar(motor: str, gerador: str):
    return criar_assistente(motor, gerador)


try:
    assistente = carregar(motor, gerador)
except ImportError as erro:
    st.error(str(erro))
    st.stop()

if "historico" not in st.session_state:
    st.session_state.historico = []

for papel, texto in st.session_state.historico:
    st.chat_message(papel).markdown(texto)

if pergunta := st.chat_input("Descreva o problema. Ex.: minha senha venceu"):
    st.chat_message("user").markdown(pergunta)
    resposta = assistente.responder(pergunta)
    with st.chat_message("assistant"):
        st.markdown(resposta.texto)
        if mostrar_fontes and resposta.fontes:
            with st.expander("Trechos recuperados"):
                for r in resposta.fontes:
                    st.markdown(f"**{r.score:.3f}** · [{r.trecho.id}] {r.trecho.titulo}")
    st.session_state.historico += [("user", pergunta), ("assistant", resposta.texto)]
