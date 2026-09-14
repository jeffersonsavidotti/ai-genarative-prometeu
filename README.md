---

# Prometeu-AI

**A IA de RAG organizacional em que você pode confiar.**

Aplicação de chat com **RAG** (Retrieval-Augmented Generation) em Streamlit.
Consulta a base de documentos da empresa e gera respostas fundamentadas no
contexto recuperado — com transparência sobre o que está nos arquivos.

Assistente: **Alpha-C**.

## Arquitetura (visão de aula)

```
PDFs (app/Data)
    → pdf_processing.py   (extração + chunking com PyMuPDF)
    → embedding.py        (índice TF-IDF + similaridade de cosseno)
Pergunta do usuário
    → recupera o melhor chunk
    → api_config.gerar_resposta()
         ├─ Gemini (nuvem)          → Google Generative AI
         └─ Llama local (Ollama)    → http://localhost:11434
    → resposta no chat + histórico JSON
```

**Observação didática:** o módulo `embedding.py` usa **TF-IDF** (lexical),
não embeddings neurais. O nome permanece por legado do projeto.

## Funcionalidades

- Carregamento de PDFs da pasta `app/Data` e upload pela sidebar
- Busca por similaridade (TF-IDF + cosseno)
- Seletor na sidebar: **Gemini (nuvem)** ou **Llama local (Ollama)**
- Histórico de conversas em `conversation_history/conversations.json`
- Persona Alpha-C com respostas no contexto do Prometeu-AI
- Identidade visual em `app/static/images/` (logo, avatar e ícone)

## Pré-requisitos

- Python 3.9+
- (Opcional) Conta Google AI Studio e `GOOGLE_API_KEY` para Gemini
- (Opcional) [Ollama](https://ollama.com) instalado para Llama local

## Instalação e execução (local)

1. Clone o repositório e entre na pasta:

   ```bash
   git clone https://github.com/jeffersonsavidotti/ai-genarative-prometeu.git
   cd ai-genarative-prometeu
   ```

2. Crie e ative o ambiente virtual (`venv`):

   **Windows (PowerShell):**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   **Linux / macOS:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Instale as dependências (com o `venv` ativo):

   ```bash
   pip install -r requirements.txt
   ```

4. Configure o arquivo `.env` na raiz:

   ```bash
   copy .env.example .env
   ```

   Edite o `.env` e preencha os valores (exemplo):

   ```env
   GOOGLE_API_KEY=sua_chave_aqui
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=qwen3:1.7b
   ```

5. Execute a partir da **raiz do repositório** (o loader de PDFs usa `app/Data`):

   ```bash
   streamlit run app/main.py
   ```

6. Abra o navegador em `http://localhost:8501`.

## Usando Llama local (Ollama)

1. Instale o Ollama: https://ollama.com
2. Baixe um modelo leve para notebook:

   ```bash
   ollama pull qwen3:1.7b
   ```

3. Garanta que o serviço está ativo (`ollama serve` se necessário).
4. Na sidebar da app, escolha **Llama local (Ollama)**.
5. Confirme a URL (`http://localhost:11434`) e o modelo (`qwen3:1.7b`).

Se o Ollama estiver offline, a UI mostra um aviso claro em vez de stacktrace.

## Docker

```bash
docker compose up --build
```

- Streamlit: `http://localhost:8501`
- Ollama **não** sobe no compose (fica no host).
- Dentro do container (Windows/Mac), use:

  ```env
  OLLAMA_BASE_URL=http://host.docker.internal:11434
  ```

  (já é o default do `docker-compose.yml`)

## Estrutura principal

| Arquivo | Papel na aula |
|---------|----------------|
| `app/main.py` | UI Streamlit, orquestração RAG + seletor de LLM |
| `app/utils/api_config.py` | Abstração Gemini / Ollama (`gerar_resposta`) |
| `app/utils/pdf_processing.py` | Extração de texto e chunking |
| `app/utils/embedding.py` | Índice TF-IDF e busca por similaridade |
| `app/utils/conversation.py` | Persistência do histórico em JSON |
| `app/Data/` | PDFs da base de conhecimento |

## Como usar

1. (Opcional) Faça upload de PDFs na aba **Upload**
2. Escolha o provedor na sidebar (Gemini ou Llama local)
3. Pergunte em linguagem natural no chat
4. Acompanhe o histórico na aba **Histórico de Conversas**

---
