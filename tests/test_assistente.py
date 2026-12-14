"""Testes com o motor TF-IDF (não precisa baixar modelo)."""

import os

import pytest

from assistente_ti import criar_assistente
from assistente_ti.agrupamento import agrupar_artigos
from assistente_ti.avaliacao import avaliar
from assistente_ti.dados import carregar_artigos, carregar_perguntas, dividir_em_trechos
from assistente_ti.embeddings import TfidfEmbedder, criar_embedder
from assistente_ti.indice import IndiceVetorial
from assistente_ti.rag import MENSAGEM_SEM_RESPOSTA, GeradorGemini, montar_prompt


@pytest.fixture(scope="module")
def artigos():
    return carregar_artigos()


@pytest.fixture(scope="module")
def indice(artigos):
    return IndiceVetorial(TfidfEmbedder(), dividir_em_trechos(artigos))


def test_base_de_conhecimento_valida(artigos):
    ids = [a.id for a in artigos]
    assert len(ids) == len(set(ids)) >= 20
    assert all(a.titulo and a.categoria and a.texto for a in artigos)


def test_perguntas_apontam_para_artigos_existentes(artigos):
    ids = {a.id for a in artigos}
    assert all(p["esperado"] in ids for p in carregar_perguntas())


def test_divide_por_paragrafo(artigos):
    trechos = dividir_em_trechos(artigos)
    assert len(trechos) > len(artigos)
    assert trechos[0].id == "KB001-1"
    assert "\n\n" not in trechos[0].texto


def test_busca_encontra_artigo_com_mesmas_palavras(indice):
    resultado = indice.buscar("impressora não imprime documento na fila", k=1)[0]
    assert resultado.trecho.id_artigo == "KB010"


def test_busca_artigos_sem_repetir(indice):
    resultados = indice.buscar_artigos("senha", k=3)
    ids = [r.trecho.id_artigo for r in resultados]
    assert len(ids) == len(set(ids)) == 3


def test_scores_em_ordem_decrescente(indice):
    scores = [r.score for r in indice.buscar("vpn certificado", k=5)]
    assert scores == sorted(scores, reverse=True)


def test_avaliacao_calcula_metricas(indice):
    res = avaliar(indice, carregar_perguntas())
    assert 0 <= res["acerto_1"] <= res["acerto_3"] <= 1
    assert 0 < res["mrr"] <= 1
    assert res["perguntas"] == len(res["detalhes"])


def test_assistente_responde_com_fonte():
    resposta = criar_assistente().responder("como trocar a senha expirada")
    assert resposta.encontrou
    assert "[KB001]" in resposta.texto


def test_assistente_reconhece_assunto_fora_da_base():
    resposta = criar_assistente().responder("qual a receita de bolo de cenoura")
    assert not resposta.encontrou
    assert resposta.texto == MENSAGEM_SEM_RESPOSTA


def test_pergunta_vazia():
    assert not criar_assistente().responder("   ").encontrou


def test_prompt_exige_citar_fontes(indice):
    prompt = montar_prompt("vpn não conecta", indice.buscar("vpn não conecta", k=2))
    assert "APENAS" in prompt and "[KB004]" in prompt and "PERGUNTA: vpn não conecta" in prompt


def test_gemini_sem_chave_da_erro_claro(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeradorGemini()


def test_agrupamento(artigos):
    res = agrupar_artigos(artigos, TfidfEmbedder(), k=5)
    assert res["k"] == 5 and len(res["grupos"]) == 5
    total = sum(len(g["artigos"]) for g in res["grupos"])
    assert total == len(artigos)


def test_motor_invalido():
    with pytest.raises(ValueError):
        criar_embedder("outro")


@pytest.mark.skipif(not os.environ.get("TESTAR_EMBEDDINGS"),
                    reason="Baixa o modelo; rode com TESTAR_EMBEDDINGS=1")
def test_embeddings_superam_tfidf(artigos):  # pragma: no cover
    trechos = dividir_em_trechos(artigos)
    perguntas = carregar_perguntas()
    base = avaliar(IndiceVetorial(TfidfEmbedder(), trechos), perguntas)
    semantico = avaliar(IndiceVetorial(criar_embedder("embeddings"), trechos), perguntas)
    assert semantico["mrr"] > base["mrr"]
