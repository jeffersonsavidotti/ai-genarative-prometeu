"""
Persistência do histórico de conversas.

O Streamlit guarda estado em `st.session_state` (memória do processo).
Para não perder o histórico ao reiniciar a app, salvamos em JSON:

  conversation_history/conversations.json

Cada conversa tem o formato:
  {
    "title": "Conversa iniciada em ...",
    "messages": [
      {"role": "assistant"|"user", "content": "..."},
      ...
    ]
  }
"""

import json
import os
from datetime import datetime

import streamlit as st


def save_conversations_to_json():
    """
    Grava a lista de conversas do session_state em disco.

    Cria a pasta conversation_history se ainda não existir.
    """
    if not os.path.exists("conversation_history"):
        os.makedirs("conversation_history")
    with open("conversation_history/conversations.json", "w", encoding="utf-8") as f:
        json.dump(st.session_state.conversations, f, ensure_ascii=False, indent=2)


def load_conversations_from_json():
    """
    Carrega conversas salvas do JSON.

    Returns:
        Lista de conversas, ou lista vazia se o arquivo não existir.
    """
    if os.path.exists("conversation_history/conversations.json"):
        with open("conversation_history/conversations.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def start_new_conversation():
    """
    Inicia uma conversa nova no session_state.

    O título usa timestamp para identificar a sessão.
    A primeira mensagem é a saudação do assistente (Alpha-C).
    """
    st.session_state.current_conversation = {
        "title": f"Conversa iniciada em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "messages": [
            {
                "role": "assistant",
                "content": (
                    "Olá. Sou o Alpha-C, assistente do Prometeu-AI. "
                    "Posso ajudar com perguntas sobre a base de conhecimento "
                    "da sua organização — com respostas fundamentadas nos documentos."
                ),
            }
        ],
    }


def save_current_conversation():
    """
    Persiste a conversa atual na lista e no JSON.

    Só salva se houver pelo menos uma mensagem do usuário
    (evita poluir o histórico com conversas vazias).
    Se o título já existir, atualiza; senão, acrescenta.
    """
    if any(
        msg["role"] == "user"
        for msg in st.session_state.current_conversation["messages"]
    ):
        current_title = st.session_state.current_conversation["title"]
        conversation_titles = [conv["title"] for conv in st.session_state.conversations]

        if current_title in conversation_titles:
            index = conversation_titles.index(current_title)
            st.session_state.conversations[index] = st.session_state.current_conversation
        else:
            st.session_state.conversations.append(st.session_state.current_conversation)

        save_conversations_to_json()


def edit_conversation_title(index, new_title):
    """
    Renomeia uma conversa pelo índice na lista.

    Args:
        index: posição em st.session_state.conversations.
        new_title: novo título escolhido pelo usuário.
    """
    st.session_state.conversations[index]["title"] = new_title
    save_conversations_to_json()


def delete_conversation(index):
    """
    Apaga uma conversa com confirmação em duas etapas.

    Fluxo didático do Streamlit:
    1º clique: grava o índice em delete_confirm.
    2º clique (botão "Sim, apagar"): realmente remove.

    Args:
        index: posição da conversa a apagar.
    """
    if st.session_state.delete_confirm == index:
        st.session_state.conversations.pop(index)
        st.session_state.delete_confirm = None
        save_conversations_to_json()
        if st.session_state.conversations:
            st.session_state.current_conversation = st.session_state.conversations[0]
        else:
            start_new_conversation()
    else:
        st.session_state.delete_confirm = index


def save_and_load_conversation(conversation):
    """
    Salva a conversa atual e troca para outra selecionada no histórico.

    Args:
        conversation: dict da conversa a carregar (title + messages).
    """
    current_title = st.session_state.current_conversation.get("title")
    conversation_titles = [conv["title"] for conv in st.session_state.conversations]

    if current_title in conversation_titles:
        index = conversation_titles.index(current_title)
        st.session_state.conversations[index] = st.session_state.current_conversation
    else:
        if current_title:
            st.session_state.conversations.append(st.session_state.current_conversation)

    st.session_state.current_conversation = conversation
