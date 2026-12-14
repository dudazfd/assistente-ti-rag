<h1 align="center">Assistente de TI com RAG</h1>

<p align="center">
  <b>Assistente de suporte N1 que entende a pergunta pelo significado, busca a resposta numa base de conhecimento e cita a fonte.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-MVP-8B5CF6?style=flat-square&labelColor=0D0D12" alt="Status">
  <img src="https://github.com/dudazfd/assistente-ti-rag/actions/workflows/tests.yml/badge.svg" alt="Testes">
  <img src="https://img.shields.io/badge/Python-3.10+-0D0D12?style=flat-square&logo=python&logoColor=8B5CF6" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--Learn-0D0D12?style=flat-square&logo=scikitlearn&logoColor=8B5CF6" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/Sentence%20Transformers-0D0D12?style=flat-square&logo=huggingface&logoColor=8B5CF6" alt="Sentence Transformers">
  <img src="https://img.shields.io/badge/Streamlit-0D0D12?style=flat-square&logo=streamlit&logoColor=8B5CF6" alt="Streamlit">
  <img src="https://img.shields.io/badge/licença-MIT-8B5CF6?style=flat-square&labelColor=0D0D12" alt="Licença">
</p>

<p align="center">
  <a href="#-problema">Problema</a> ·
  <a href="#-solução">Solução</a> ·
  <a href="#️-arquitetura-e-tecnologias">Arquitetura</a> ·
  <a href="#-resultados">Resultados</a> ·
  <a href="#-como-executar">Como executar</a> ·
  <a href="#-aprendizados">Aprendizados</a>
</p>

---

## 🎯 Problema

No suporte de TI nível 1, a maioria dos chamados já tem solução documentada. O problema é encontrá-la: o usuário escreve *"deixei meu notebook no táxi"* e o artigo se chama *"Notebook perdido ou roubado"*. Uma busca por palavras não liga uma coisa à outra, e o analista perde tempo procurando ou escala chamados que poderiam ser resolvidos na hora.

Usar um chatbot genérico também não resolve: ele pode **inventar** um procedimento que não existe na empresa.

## 💡 Solução

Um assistente que aplica **RAG** (*Retrieval-Augmented Generation*): primeiro recupera os trechos certos da base de conhecimento e só então monta a resposta **a partir deles**, citando a fonte.

**O que o projeto faz**
- **Busca semântica com embeddings:** encontra o artigo pelo significado da pergunta, não pelas palavras exatas
- **Comparação com uma linha de base** (TF-IDF, busca por palavras), medida com perguntas de teste
- **Resposta com fonte:** todo retorno indica o artigo usado, ex.: `[KB020]`
- **Sabe dizer "não sei":** abaixo de um nível mínimo de similaridade, orienta a abrir chamado em vez de arriscar
- **Dois geradores:** extrativo (sem LLM, offline e sem custo) ou **Gemini** (LLM redige a resposta usando só os trechos recuperados)
- **Agrupamento não supervisionado** (K-Means) dos artigos por tema, comparado com as categorias reais
- Interface de **chat em Streamlit**, **CLI** e **notebook para o Google Colab**

> A base de conhecimento tem 24 artigos de suporte **fictícios**, escritos para este projeto.

## 🏗️ Arquitetura e Tecnologias

```mermaid
flowchart LR
    subgraph Indexação
        A[artigos.json] --> B[Trechos<br>1 por parágrafo]
        B --> C[Embedder<br>TF-IDF ou<br>Sentence Transformers]
        C --> D[(Índice vetorial)]
    end
    subgraph Pergunta
        P[Pergunta] --> E[Embedder]
        E --> D
        D -->|top-k por cosseno| F{score ≥ limiar?}
        F -->|não| G[Orienta abrir chamado]
        F -->|sim| H[Gerador<br>extrativo ou Gemini]
        H --> R[Resposta + fonte]
    end
```

| Etapa | Tecnologia | Por que escolhi |
|---|---|---|
| Divisão em trechos | Python | Um trecho por parágrafo, com o título junto para dar contexto |
| Busca por palavras (linha de base) | TF-IDF (Scikit-Learn) | Referência para medir o ganho dos embeddings |
| Busca semântica | `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers) | Modelo leve, multilíngue e bom em português; roda em CPU |
| Índice vetorial | NumPy (cosseno = produto escalar de vetores normalizados) | Simples e suficiente para centenas de trechos |
| Geração | Extrativa ou Google Gemini (`google-genai`) | Funciona sem custo e, com chave, gera texto natural |
| Agrupamento | K-Means + silhueta + Adjusted Rand Index | Mede se os vetores capturam os temas sem rótulos |
| Interface | Streamlit, CLI e Colab | Demonstração para qualquer pessoa, sem instalar nada no Colab |

**Decisões técnicas**
- **Prompt restrito ao contexto:** o LLM recebe só os trechos recuperados e a instrução de citar a fonte e não inventar procedimentos.
- **Limiar de confiança por motor:** cada técnica tem uma escala de similaridade diferente, então cada uma tem seu próprio limiar.
- **Avaliação com perguntas "difíceis":** as perguntas de teste usam palavras diferentes das dos artigos, como um usuário real escreveria.
- **Chave de API fora do código:** lida de variável de ambiente (`.env` ou Secrets do Colab), nunca versionada.
- **Motores intercambiáveis:** a busca e a geração seguem uma interface comum, o que permite trocar o modelo sem mexer no resto.

## 📊 Resultados

**Busca:** 24 perguntas escritas com palavras diferentes das usadas nos artigos.

| Motor | Acerto@1 | Acerto@3 | MRR |
|---|---|---|---|
| TF-IDF (busca por palavras) | 58% | 67% | 0,637 |
| Embeddings (busca por significado) | [ ] | [ ] | [ ] |

<!-- Preencha rodando: python -m assistente_ti avaliar --motor tfidf --motor embeddings -->

- **Acerto@1:** o artigo certo veio em 1º lugar.
- **Acerto@3:** o artigo certo está entre os 3 primeiros.
- **MRR:** média de 1/posição do artigo certo (1,0 = sempre em 1º).

**Exemplos em que a busca por palavras falha:** *"o portátil não dá sinal de vida"*, *"conectei a segunda tela e ela continua apagada"*, *"apaguei sem querer uma planilha importante"*.

**Agrupamento (K-Means, k = 8):**

| Motor | ARI vs. categorias reais |
|---|---|
| TF-IDF | [ ] |
| Embeddings | [ ] |

## 📁 Estrutura do projeto

```text
assistente-ti-rag/
├── data/
│   ├── artigos.json               # base de conhecimento (24 artigos fictícios)
│   └── perguntas_avaliacao.json   # perguntas de teste com o artigo esperado
├── src/assistente_ti/
│   ├── dados.py         # carga dos artigos e divisão em trechos
│   ├── embeddings.py    # TF-IDF e Sentence Transformers
│   ├── indice.py        # índice vetorial e busca por cosseno
│   ├── rag.py           # prompt, geradores e assistente
│   ├── avaliacao.py     # acerto@k e MRR
│   ├── agrupamento.py   # K-Means, silhueta e ARI
│   └── __main__.py      # CLI
├── app.py               # chat em Streamlit
├── notebooks/assistente_ti_colab.ipynb
└── tests/
```

## 🚀 Como executar

### No Google Colab (sem instalar nada)
Abra `notebooks/assistente_ti_colab.ipynb` no Colab e execute as células em ordem.

### No computador
```bash
git clone https://github.com/dudazfd/assistente-ti-rag.git
cd assistente-ti-rag
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -e ".[embeddings,web,dev]"
```

```bash
# Perguntar
python -m assistente_ti perguntar "deixei meu notebook no táxi" --motor embeddings

# Comparar os motores
python -m assistente_ti avaliar --motor tfidf --motor embeddings --detalhes

# Agrupar os artigos por tema
python -m assistente_ti agrupar --motor embeddings --k 8

# Chat
streamlit run app.py

# Testes
pytest
```

Na primeira execução com `--motor embeddings`, o modelo (~470 MB) é baixado automaticamente.

**Opcional: respostas com LLM (Gemini)**
```bash
pip install -e ".[llm]"
cp .env.example .env     # coloque sua chave em GEMINI_API_KEY
python -m assistente_ti perguntar "errei a senha várias vezes" --motor embeddings --gerador gemini
```
Antes de rodar, carregue as variáveis do `.env` no terminal, ou defina `GEMINI_API_KEY` diretamente.

## 📸 Demo

<!-- Rode `streamlit run app.py`, tire um print e salve em docs/img/chat.png -->
<p align="center">
  <img src="docs/img/chat.png" alt="Chat do assistente" width="720">
</p>

## 🧠 Aprendizados

- [Ex.: A diferença prática entre buscar por palavras e por significado, medida em números]
- [Ex.: Por que o RAG reduz alucinações e por que ainda assim é preciso um limiar de confiança]
- [Ex.: Como avaliar um sistema de busca com acerto@k e MRR]
- [Ex.: Ligação com o MVP de copiloto N1 da Squad Sherlock (Pulse Mais)]

## 🗺️ Próximos passos

- [ ] Banco vetorial (Chroma ou pgvector) para bases maiores
- [ ] Busca híbrida (TF-IDF + embeddings) e reranking
- [ ] Avaliação automática da resposta gerada, além da busca
- [ ] Histórico de conversa para perguntas de acompanhamento

---

<p align="center">
  Feito por <a href="https://github.com/dudazfd">Duda Santos</a> ·
  <a href="https://www.linkedin.com/in/mariaeduardaferreirasantos">LinkedIn</a>
</p>
