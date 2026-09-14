"""
Configuração dos modelos de linguagem (LLMs).

Este módulo centraliza o acesso aos provedores de geração de texto:

- Gemini (nuvem): Google Generative AI, precisa de GOOGLE_API_KEY
- Llama local (Ollama): roda na máquina do aluno em http://localhost:11434

A ideia didática é ter UMA função (`gerar_resposta`) que o restante do app
chama, sem se preocupar com detalhes de cada API. Assim a aula mostra o
padrão "abstração de provedor" usado em sistemas reais de IA.
"""

import os
import logging

import dotenv
import requests

dotenv.load_dotenv()

# ---------------------------------------------------------------------------
# Variáveis de ambiente (com defaults pensados para aula)
# ---------------------------------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

# Persona do assistente (mesmo texto para Gemini e Ollama)
# Persona do assistente (tom profissional, alinhado à marca Prometeu-AI)
SYSTEM_PROMPT = (
    "Você é o Alpha-C, assistente oficial do Prometeu-AI — "
    "a plataforma de RAG organizacional da empresa. "
    "Responda com clareza, objetividade e tom profissional, "
    "sempre fundamentado nos documentos fornecidos como contexto. "
    "Não invente informações e não responda perguntas fora do escopo "
    "dos documentos e do conhecimento organizacional disponível. "
    "Quando o contexto for insuficiente, diga isso de forma transparente. "
    "Seja útil, preciso e confiável."
)

# Cache interno do modelo Gemini (lazy-init: só cria quando for usado)
_gemini_model = None


def _get_gemini_model():
    """
    Cria (ou reutiliza) o cliente Gemini.

    Lazy-init evita derrubar o app na importação quando o aluno
    só quer usar Ollama e ainda não configurou GOOGLE_API_KEY.

    Returns:
        genai.GenerativeModel configurado com gemini-2.0-flash.

    Raises:
        ValueError: se GOOGLE_API_KEY não estiver no .env.
    """
    global _gemini_model
    if _gemini_model is not None:
        return _gemini_model

    if not GOOGLE_API_KEY:
        logging.error("GOOGLE_API_KEY não encontrado no arquivo .env")
        raise ValueError(
            "GOOGLE_API_KEY não encontrado no arquivo .env. "
            "Configure a chave ou escolha 'Llama local (Ollama)' na barra lateral."
        )

    import google.generativeai as genai

    genai.configure(api_key=GOOGLE_API_KEY)
    model_config = genai.GenerationConfig(
        temperature=0.1,
        top_k=1000,
        max_output_tokens=1000,
        top_p=1,
    )
    _gemini_model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        generation_config=model_config,
    )
    return _gemini_model


# Compatibilidade: código antigo usava `api_config.model`.
# Com __getattr__ do módulo, o Gemini só é criado na primeira leitura.
def __getattr__(name):
    if name == "model":
        return _get_gemini_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def verificar_ollama(base_url=None):
    """
    Verifica se o servidor Ollama está acessível.

    Args:
        base_url: URL base do Ollama (ex.: http://localhost:11434).
                  Se None, usa OLLAMA_BASE_URL do ambiente.

    Returns:
        True se o endpoint /api/tags responder com sucesso; False caso contrário.
    """
    url = (base_url or OLLAMA_BASE_URL).rstrip("/")
    try:
        response = requests.get(f"{url}/api/tags", timeout=3)
        return response.status_code == 200
    except requests.RequestException as exc:
        logging.warning("Ollama indisponível em %s: %s", url, exc)
        return False


def _gerar_com_gemini(prompt, contexto, historico):
    """
    Gera resposta usando Google Gemini (nuvem).

    Args:
        prompt: pergunta atual do usuário.
        contexto: trecho de PDF recuperado pelo RAG (TF-IDF).
        historico: lista de mensagens no formato Gemini
                   [{"role": "user"|"model", "parts": [texto]}, ...].

    Returns:
        Texto da resposta do modelo.
    """
    gemini = _get_gemini_model()
    chat_session = gemini.start_chat(
        history=[
            {
                "role": "model",
                "parts": [SYSTEM_PROMPT],
            },
            {
                "role": "user",
                "parts": [
                    f"Use o seguinte contexto para responder: {contexto}",
                    prompt,
                ],
            },
        ]
        + historico
    )
    response = chat_session.send_message(prompt)
    return response.text


def _gerar_com_ollama(prompt, contexto, historico, base_url=None, model_name=None):
    """
    Gera resposta usando Llama (ou outro modelo) via Ollama local.

    Ollama expõe uma API HTTP. Usamos /api/chat com stream=false para
    receber a resposta completa de uma vez (mais simples para a aula).

    Args:
        prompt: pergunta atual do usuário.
        contexto: trecho de PDF recuperado pelo RAG.
        historico: lista no formato Gemini (role user/model + parts).
                   Convertida aqui para o formato Ollama (role user/assistant).
        base_url: URL do Ollama (default: OLLAMA_BASE_URL).
        model_name: nome do modelo (default: OLLAMA_MODEL, ex. qwen3:1.7b).

    Returns:
        Texto da resposta do modelo.

    Raises:
        ConnectionError: se o Ollama não estiver rodando.
        RuntimeError: se a API retornar erro HTTP.
    """
    url = (base_url or OLLAMA_BASE_URL).rstrip("/")
    nome_modelo = model_name or OLLAMA_MODEL

    if not verificar_ollama(url):
        raise ConnectionError(
            f"Ollama não está acessível em {url}. "
            "Na máquina local, execute: `ollama serve` e depois "
            f"`ollama pull {nome_modelo}`."
        )

    # Monta o histórico no formato esperado pela API do Ollama
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Use o seguinte contexto para responder: {contexto}",
        },
    ]

    for msg in historico:
        role = "assistant" if msg.get("role") == "model" else "user"
        # parts pode ser lista de strings (formato Gemini)
        parts = msg.get("parts", [])
        content = parts[0] if parts else msg.get("content", "")
        if content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            f"{url}/api/chat",
            json={
                "model": nome_modelo,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 1000,
                },
            },
            timeout=120,
        )
    except requests.RequestException as exc:
        raise ConnectionError(
            f"Falha ao conectar no Ollama ({url}): {exc}. "
            "Verifique se o serviço está rodando (`ollama serve`)."
        ) from exc

    if response.status_code != 200:
        raise RuntimeError(
            f"Ollama retornou HTTP {response.status_code}: {response.text}. "
            f"Confira se o modelo '{nome_modelo}' está instalado "
            f"(`ollama pull {nome_modelo}`)."
        )

    data = response.json()
    return data.get("message", {}).get("content", "")


def gerar_resposta(
    provedor,
    prompt,
    contexto,
    historico,
    ollama_base_url=None,
    ollama_model=None,
):
    """
    Função única de geração — ponto de entrada para a aula.

    O restante do app (main.py) chama apenas esta função. Trocar de
    Gemini para Llama local vira uma escolha de parâmetro, não uma
    reescrita do fluxo RAG.

    Args:
        provedor: "gemini" ou "ollama".
        prompt: pergunta do usuário.
        contexto: trecho relevante recuperado dos PDFs.
        historico: histórico no formato Gemini (lista de dicts com role/parts).
        ollama_base_url: URL opcional do Ollama (sidebar pode sobrescrever).
        ollama_model: nome opcional do modelo Ollama (sidebar pode sobrescrever).

    Returns:
        String com a resposta do assistente.

    Raises:
        ValueError: provedor desconhecido.
        ConnectionError / RuntimeError: problemas com Ollama.
        ValueError: Gemini sem API key.
    """
    provedor = (provedor or "gemini").lower().strip()

    if provedor == "gemini":
        return _gerar_com_gemini(prompt, contexto, historico)
    if provedor in ("ollama", "llama", "local"):
        return _gerar_com_ollama(
            prompt,
            contexto,
            historico,
            base_url=ollama_base_url,
            model_name=ollama_model,
        )

    raise ValueError(
        f"Provedor desconhecido: {provedor!r}. Use 'gemini' ou 'ollama'."
    )
