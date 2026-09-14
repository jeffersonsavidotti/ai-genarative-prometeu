"""
IA Generativa PI (Prometeu) — ponto de entrada da aplicação Streamlit.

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

# Avatar exibido nas mensagens do assistente
avatar = "https://i.imgur.com/10PJpQH.png"

# ---------------------------------------------------------------------------
# Inicialização do índice RAG (roda uma vez no carregamento do script)
# ---------------------------------------------------------------------------
all_text_segments = load_existing_pdfs()
vectorizer, embeddings = create_embeddings(all_text_segments, client=None)

# Configurações da página Streamlit (deve vir antes de outros widgets)
st.set_page_config(
    page_title="IA Generativa PI",
    page_icon="https://i.imgur.com/LlUM5am.jpg",
)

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
    st.markdown(
        """
        <style>
        .sidebar-content {
            text-align: center;
        }
        </style>
        <div class="sidebar-content">
            <img src='https://i.imgur.com/10PJpQH.png' width="150">
            <h1>Alpha-C, ao seu dispor! 💬</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
        uploaded_file = st.file_uploader("Upload 📎:", type=["pdf"])
        if uploaded_file is not None:
            original_filename = uploaded_file.name
            name, ext = os.path.splitext(original_filename)
            ext = ext.lower()
            # Preferir app/Data (raiz do repo); senão Data (Docker / cwd em app/)
            if os.path.isdir(os.path.join("app", "Data")):
                save_dir = os.path.join("app", "Data")
            else:
                save_dir = "Data"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, name + ext)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            st.success(f"Arquivo PDF salvo com sucesso em: {save_path}")

            all_text_segments = load_existing_pdfs()
            if all_text_segments:
                vectorizer, embeddings = create_embeddings(
                    all_text_segments, client=None
                )
                st.success("Índice TF-IDF recriado com sucesso!")
            else:
                vectorizer, embeddings = None, None
                st.error(
                    "Nenhum segmento de texto foi encontrado nos PDFs carregados."
                )

# ---------------------------------------------------------------------------
# Interface principal (chat)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align: center;">
        <img src="https://i.imgur.com/LlUM5am.jpg" width="150">
        <h1>IA Generativa PI</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# Redesenha o histórico da conversa atual
for msg in st.session_state.current_conversation.get("messages", []):
    st.chat_message(
        msg["role"], avatar=avatar if msg["role"] == "assistant" else None
    ).write(msg["content"])

# Entrada do usuário (chat_input retorna None até o aluno enviar algo)
if prompt := st.chat_input("Qual é a sua dúvida hoje?"):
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
