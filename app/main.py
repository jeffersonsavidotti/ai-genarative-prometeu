"""
Prometeu-AI — ponto de entrada da aplicação Streamlit.

Arquitetura didática (pipeline RAG):

  PDFs (app/Data)
      → pdf_processing (extrai texto + divide em chunks)
      → embedding (TF-IDF + similaridade de cosseno)
  Pergunta do usuário
      → busca o melhor chunk
      → api_config.gerar_resposta (Gemini na nuvem OU Llama local via Ollama)
      → resposta no chat + histórico em JSON

Persona do assistente: Alpha-C (definida em api_config.SYSTEM_PROMPT).
"""

import logging
import os

import streamlit as st

from utils.api_config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    GOOGLE_API_KEY,
    gerar_resposta,
    verificar_ollama,
)
from utils.conversation import (
    delete_conversation,
    edit_conversation_title,
    load_conversations_from_json,
    save_and_load_conversation,
    save_current_conversation,
    start_new_conversation,
)
from utils.embedding import (
    create_embeddings,
    search_with_embeddings,
    try_fallback_search,
)
from utils.pdf_processing import load_existing_pdfs

# ---------------------------------------------------------------------------
# Identidade visual Prometeu-AI (assets locais)
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_IMG_DIR = os.path.join(_BASE_DIR, "static", "images")
LOGO_PATH = os.path.join(_IMG_DIR, "logo.png")
AVATAR_PATH = os.path.join(_IMG_DIR, "avatar.png")
ICON_PATH = os.path.join(_IMG_DIR, "icon.png")

BRAND_NAME = "Prometeu-AI"
BRAND_TAGLINE = "A IA de RAG organizacional em que você pode confiar."
BRAND_SUPPORT = (
    "Respostas fundamentadas nos documentos da sua empresa — "
    "com contexto, transparência e precisão."
)

# Avatar exibido nas mensagens do assistente
avatar = AVATAR_PATH

EMPTY_KB_MESSAGE = (
    "Ainda não há informações na base de conhecimento para trabalhar. "
    "Adicione documentos PDF (aba **Upload** na barra lateral ou o campo abaixo) "
    "para criar o contexto do RAG."
)

# ---------------------------------------------------------------------------
# Configuração da página (deve ser o primeiro comando Streamlit)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{BRAND_NAME} | RAG organizacional",
    page_icon=ICON_PATH if os.path.exists(ICON_PATH) else LOGO_PATH,
    layout="centered",
)

# Estilos leves da marca (teal corporativo)
st.markdown(
    """
    <style>
      :root {
        --prometeu-teal: #0F766E;
        --prometeu-ink: #111827;
        --prometeu-muted: #6B7280;
      }
      .prometeu-hero h1 {
        color: var(--prometeu-ink);
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0.35rem 0 0.25rem 0;
      }
      .prometeu-hero .tagline {
        color: var(--prometeu-teal);
        font-size: 1.05rem;
        font-weight: 600;
        margin: 0;
      }
      .prometeu-hero .support {
        color: var(--prometeu-muted);
        font-size: 0.92rem;
        margin: 0.35rem 0 0.75rem 0;
      }
      .prometeu-sidebar-brand h2 {
        color: var(--prometeu-ink);
        font-size: 1.15rem;
        margin: 0.4rem 0 0.15rem 0;
      }
      .prometeu-sidebar-brand p {
        color: var(--prometeu-muted);
        font-size: 0.85rem;
        margin: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _resolve_upload_dir():
    """Pasta onde os PDFs de contexto são salvos."""
    if os.path.isdir(os.path.join("app", "Data")):
        return os.path.join("app", "Data")
    return "Data"


def _save_uploaded_pdf(uploaded_file):
    """
    Salva um PDF enviado e reconstrói o índice.

    Returns:
        Tupla (all_text_segments, vectorizer, embeddings, save_path).
    """
    name, ext = os.path.splitext(uploaded_file.name)
    ext = ext.lower() or ".pdf"
    save_dir = _resolve_upload_dir()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, name + ext)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    segments = load_existing_pdfs()
    vec, emb = create_embeddings(segments, client=None)
    return segments, vec, emb, save_path


# ---------------------------------------------------------------------------
# Inicialização do índice RAG (tolera base vazia)
# ---------------------------------------------------------------------------
all_text_segments = load_existing_pdfs()
vectorizer, embeddings = create_embeddings(all_text_segments, client=None)
has_knowledge = bool(all_text_segments) and vectorizer is not None


# Estado da sessão: histórico de conversas e conversa atual
if "conversations" not in st.session_state:
    st.session_state.conversations = load_conversations_from_json()

if "current_conversation" not in st.session_state:
    start_new_conversation()

if "delete_confirm" not in st.session_state:
    st.session_state.delete_confirm = None

# ---------------------------------------------------------------------------
# Barra lateral: persona, seletor de LLM, histórico e upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="prometeu-sidebar-brand">', unsafe_allow_html=True)
    if os.path.exists(AVATAR_PATH):
        st.image(AVATAR_PATH, width=120)
    st.markdown(
        f"""
        <h2>Alpha-C</h2>
        <p>Assistente do {BRAND_NAME}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(BRAND_TAGLINE)

    # --- Seletor de provedor (Gemini nuvem x Llama local) ---
    st.subheader("Modelo de IA")
    provedor_label = st.radio(
        "Escolha o provedor:",
        options=["Gemini (nuvem)", "Llama local (Ollama)"],
        index=0,
        help=(
            "Gemini usa a API do Google (precisa de GOOGLE_API_KEY). "
            "Llama local usa Ollama em http://localhost:11434."
        ),
    )
    provedor = "gemini" if provedor_label.startswith("Gemini") else "ollama"

    ollama_url = OLLAMA_BASE_URL
    ollama_model = OLLAMA_MODEL

    if provedor == "ollama":
        ollama_url = st.text_input(
            "URL do Ollama",
            value=OLLAMA_BASE_URL,
            help="Se a Streamlit rodar em Docker no Windows/Mac, tente http://host.docker.internal:11434",
        )
        ollama_model = st.text_input(
            "Modelo Ollama",
            value=OLLAMA_MODEL,
            help="Ex.: qwen3:1.7b, llama3.2, mistral. Instale com: ollama pull <modelo>",
        )
        if verificar_ollama(ollama_url):
            st.success("Ollama conectado.")
        else:
            st.warning(
                "Ollama não está acessível. No terminal: `ollama serve` e "
                f"`ollama pull {ollama_model}`."
            )
    else:
        if GOOGLE_API_KEY:
            st.caption("Gemini configurado (GOOGLE_API_KEY encontrada).")
        else:
            st.warning(
                "GOOGLE_API_KEY não encontrada no .env. "
                "Configure a chave ou escolha Llama local (Ollama)."
            )

    st.divider()

    with st.container():
        col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
        with col2:
            st.button("Nova Conversa", on_click=start_new_conversation)

    tab1, tab2 = st.sidebar.tabs(["Histórico de Conversas", "Upload"])

    with tab1:
        # Lista cada conversa salva; botão carrega, ⚙️ abre opções
        if "conversations" in st.session_state:
            for i, conversation in enumerate(st.session_state.conversations):
                col1, col2 = st.columns([8, 1])

                with col1:
                    if st.button(conversation["title"], key=f"conversation_{i}"):
                        save_and_load_conversation(conversation)

                        with st.expander(f"Opções da Conversa '{conversation['title']}'"):
                            new_title = st.text_input(
                                "Editar título",
                                value=conversation["title"],
                                key=f"title_{i}",
                            )

                            if st.button("Salvar título", key=f"save_title_{i}"):
                                edit_conversation_title(i, new_title)

                            if st.button("Apagar", key=f"delete_{i}"):
                                st.session_state.delete_confirm = i

                            if st.session_state.delete_confirm == i:
                                with st.container():
                                    st.warning(
                                        "Tem certeza que deseja apagar esta conversa?"
                                    )
                                    c1, c2 = st.columns(2)
                                    with c1:
                                        st.button(
                                            "Sim, apagar",
                                            key=f"confirm_delete_{i}",
                                            on_click=delete_conversation,
                                            args=(i,),
                                        )
                                    with c2:
                                        st.button(
                                            "Não, cancelar",
                                            key=f"cancel_delete_{i}",
                                            on_click=lambda: st.session_state.update(
                                                {"delete_confirm": None}
                                            ),
                                        )

                with col2:
                    if st.button(
                        "⚙️",
                        key=f"menu_{i}",
                        on_click=lambda: st.session_state.update(
                            {
                                "menu_open": i
                                if st.session_state.get("menu_open") != i
                                else None
                            }
                        ),
                    ):
                        pass

                    if st.session_state.get("menu_open") == i:
                        with st.sidebar.expander("Opções", expanded=True):
                            new_title = st.text_input(
                                "Editar título",
                                value=conversation["title"],
                                key=f"title_menu_{i}",
                            )

                            if st.button("Salvar título", key=f"save_title_menu_{i}"):
                                edit_conversation_title(i, new_title)

                            if st.button("Apagar", key=f"delete_menu_{i}"):
                                st.session_state.delete_confirm = i

                        if st.session_state.delete_confirm == i:
                            with st.sidebar.container():
                                st.warning(
                                    "Tem certeza que deseja apagar esta conversa?"
                                )
                                c1, c2 = st.columns(2)
                                with c1:
                                    st.button(
                                        "Sim, apagar",
                                        key=f"confirm_delete_menu_{i}",
                                        on_click=delete_conversation,
                                        args=(i,),
                                    )
                                with c2:
                                    st.button(
                                        "Não, cancelar",
                                        key=f"cancel_delete_menu_{i}",
                                        on_click=lambda: st.session_state.update(
                                            {
                                                "delete_confirm": None,
                                                "menu_open": None,
                                            }
                                        ),
                                    )

    with tab2:
        # Upload de PDF: salva em disco e reconstrói o índice TF-IDF
        st.caption("Adicione PDFs para alimentar o contexto do RAG.")
        uploaded_file = st.file_uploader("Upload 📎:", type=["pdf"], key="sidebar_upload")
        if uploaded_file is not None:
            all_text_segments, vectorizer, embeddings, save_path = _save_uploaded_pdf(
                uploaded_file
            )
            has_knowledge = bool(all_text_segments) and vectorizer is not None
            st.success(f"Arquivo PDF salvo em: {save_path}")
            if has_knowledge:
                st.success(
                    f"Base pronta: {len(all_text_segments)} segmento(s) indexado(s)."
                )
                st.rerun()
            else:
                st.error(
                    "O arquivo foi salvo, mas nenhum texto pôde ser extraído. "
                    "Verifique se o PDF não é apenas imagem/escaneado."
                )

# ---------------------------------------------------------------------------
# Interface principal (chat)
# ---------------------------------------------------------------------------
st.markdown('<div class="prometeu-hero" style="text-align:center;">', unsafe_allow_html=True)
if os.path.exists(LOGO_PATH):
    col_l, col_c, col_r = st.columns([1.2, 1, 1.2])
    with col_c:
        st.image(LOGO_PATH, width=160)
st.markdown(
    f"""
    <h1>{BRAND_NAME}</h1>
    <p class="tagline">{BRAND_TAGLINE}</p>
    <p class="support">{BRAND_SUPPORT}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Estado vazio: app abre normalmente e orienta a adicionar documentos
if not has_knowledge:
    st.info(EMPTY_KB_MESSAGE)
    st.subheader("Adicionar documentos para contexto")
    empty_upload = st.file_uploader(
        "Selecione um ou mais PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="main_empty_upload",
        help="Os arquivos entram na base de conhecimento usada pelo RAG.",
    )
    if empty_upload:
        for uploaded in empty_upload:
            all_text_segments, vectorizer, embeddings, save_path = _save_uploaded_pdf(
                uploaded
            )
            st.success(f"Salvo: {save_path}")
        has_knowledge = bool(all_text_segments) and vectorizer is not None
        if has_knowledge:
            st.success(
                f"Base de conhecimento pronta com {len(all_text_segments)} segmento(s)."
            )
            st.rerun()
        else:
            st.warning(
                "Nenhum texto foi extraído dos arquivos enviados. "
                "Tente outro PDF com texto selecionável."
            )
else:
    st.caption(f"Base ativa: {len(all_text_segments)} segmento(s) indexado(s).")

# Redesenha o histórico da conversa atual
for msg in st.session_state.current_conversation.get("messages", []):
    st.chat_message(
        msg["role"], avatar=avatar if msg["role"] == "assistant" else None
    ).write(msg["content"])

# Entrada do usuário (chat_input retorna None até o aluno enviar algo)
chat_placeholder = (
    "Pergunte sobre os documentos da sua organização..."
    if has_knowledge
    else "Adicione documentos antes de perguntar..."
)
if prompt := st.chat_input(chat_placeholder, disabled=not has_knowledge):
    # Converte o histórico interno (user/assistant) para o formato Gemini
    # (user/model + parts). A abstração em api_config também usa esse formato.
    api_history = []
    for msg in st.session_state.current_conversation["messages"]:
        role = "model" if msg["role"] == "assistant" else "user"
        api_history.append(
            {
                "role": role,
                "parts": [msg["content"]],
            }
        )

    st.session_state.current_conversation["messages"].append(
        {"role": "user", "content": prompt}
    )
    st.chat_message("user").write(prompt)

    if not has_knowledge:
        answer = EMPTY_KB_MESSAGE
        st.session_state.current_conversation["messages"].append(
            {"role": "assistant", "content": answer}
        )
        st.chat_message("assistant", avatar=avatar).write(answer)
    else:
        # --- RETRIEVAL: encontra o chunk mais similar à pergunta ---
        try:
            best_match_index, best_match_segment = search_with_embeddings(
                prompt, vectorizer, embeddings, all_text_segments
            )
        except Exception as e:
            logging.error("Erro ao buscar a primeira vez: %s", e)
            best_match_index, best_match_segment = try_fallback_search(
                prompt, vectorizer, embeddings, all_text_segments
            )

        if best_match_index is None:
            # Fallback: mensagem de erro amigável (sem chamar o LLM)
            st.session_state.current_conversation["messages"].append(
                {"role": "assistant", "content": best_match_segment}
            )
            st.chat_message("assistant", avatar=avatar).write(best_match_segment)
        else:
            # --- GENERATION: Gemini ou Ollama, mesma assinatura ---
            try:
                answer = gerar_resposta(
                    provedor=provedor,
                    prompt=prompt,
                    contexto=best_match_segment,
                    historico=api_history,
                    ollama_base_url=ollama_url,
                    ollama_model=ollama_model,
                )
            except Exception as e:
                # Erros de API key / Ollama offline aparecem de forma legível na UI
                answer = f"Não foi possível gerar a resposta: {e}"
                logging.error("Falha na geração (%s): %s", provedor, e)

            st.session_state.current_conversation["messages"].append(
                {"role": "assistant", "content": answer}
            )
            st.chat_message("assistant", avatar=avatar).write(answer)

# Persiste a conversa atual no JSON (se houver mensagem do usuário)
save_current_conversation()
