# ia-generativa-senai

# 🤖 Aprendizados em IA Generativa com Python

Repositório dedicado à documentação, estudo e implementação prática de técnicas de **Inteligência Artificial Generativa** utilizando **Python**. Aqui organizo meus códigos e experimentos abrangendo as diferentes abordagens do aprendizado de máquina (Supervisionado, Não Supervisionado e Aprendizado por Reforço).

---

## 📌 Visão Geral do Conteúdo

### 🎯 1. Aprendizado Supervisionado (Supervised Learning)
Técnicas em que o modelo é treinado com dados rotulados para mapear entradas e saídas desejadas:
- **Supervised Fine-Tuning (SFT):** Ajuste fino de modelos de linguagem (LLMs) para seguir instruções específicas.
- **Tradução e Sumarização:** Treinamento sequence-to-sequence com pares de entrada e saída.

### 🔍 2. Aprendizado Não Supervisionado (Unsupervised & Self-Supervised Learning)
Modelos que identificam padrões, distribuições e estruturas ocultas nos dados sem rótulos explícitos:
- **Language Modeling (Autoregressivo):** Previsão do próximo token a partir de grandes corpora de texto.
- **Embeddings & Agrupamento:** Representação vetorial de textos/dados para busca semântica e clustering.
- **Modelos Generativos de Distribuição:** Representação de dados em espaço latente.

### 🎮 3. Aprendizado por Reforço (Reinforcement Learning)
Aprimoramento do comportamento de modelos através de recompensas e alinhamento de preferências:
- **RLHF (Reinforcement Learning from Human Feedback):** Alinhamento de LLMs para respostas mais úteis e seguras.
- **Algoritmos de Otimização de Preferência:** Experimentos conceituais de recompensa (Reward Modeling / DPO).

---

## 📂 Estrutura do Repositório

```text
.
├── 01_supervisionado/        # Scripts de Fine-Tuning, SFT e tarefas com dados rotulados
├── 02_nao_supervisionado/    # Previsão de tokens, embeddings, clustering e espaço latente
├── 03_reforco/               # Conceitos de RLHF, modelos de recompensa e alinhamento
└── requirements.txt          # Dependências do projeto
