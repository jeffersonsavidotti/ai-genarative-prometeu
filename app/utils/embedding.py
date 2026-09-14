"""
Recuperação de contexto via TF-IDF (etapa de RETRIEVAL do RAG).

Importante para a aula:
- O nome do arquivo fala em "embedding", mas aqui NÃO usamos
  embeddings neurais (OpenAI, Gemini Embedding, etc.).
- Usamos TF-IDF (Term Frequency – Inverse Document Frequency):
  representa cada chunk como um vetor esparso de pesos de palavras
  e busca o mais similar à pergunta com similaridade de cosseno.

Fluxo:
  create_embeddings(chunks) -> (vectorizer, matriz)
  search_with_embeddings(pergunta, ...) -> melhor chunk
"""

import logging

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def create_embeddings(all_text_segments, client=None):
    """
    Indexa os segmentos de texto com TF-IDF.

    O parâmetro `client` existe por legado (quando se imaginava
    usar um cliente de API de embeddings). Hoje é ignorado —
    a indexação é 100% local com scikit-learn.

    Args:
        all_text_segments: lista de strings (chunks dos PDFs).
        client: ignorado (compatibilidade com código antigo).

    Returns:
        Tupla (vectorizer, embeddings) ou (None, None) se não houver
        segmentos — assim a app sobe mesmo sem PDFs na base.

    Raises:
        Nenhum erro por lista vazia (estado vazio é tratado na UI).
    """
    if not all_text_segments:
        logging.warning(
            "Nenhum segmento de texto disponível — índice TF-IDF não criado."
        )
        return None, None

    vectorizer = TfidfVectorizer()
    # fit_transform: aprende o vocabulário E transforma os documentos
    embeddings = vectorizer.fit_transform(all_text_segments)
    logging.info(
        "Índice TF-IDF criado: %d documentos, %d termos.",
        embeddings.shape[0],
        embeddings.shape[1],
    )
    return vectorizer, embeddings


def search_with_embeddings(prompt, vectorizer, embeddings, all_text_segments):
    """
    Busca o chunk mais similar à pergunta do usuário.

    Não há limiar de similaridade: sempre devolve o melhor match
    (mesmo que a similaridade seja baixa). Em produção costuma-se
    definir um threshold para evitar contexto irrelevante.

    Args:
        prompt: pergunta do usuário.
        vectorizer: TfidfVectorizer retornado por create_embeddings.
        embeddings: matriz TF-IDF dos documentos.
        all_text_segments: lista original de chunks (mesmo índice da matriz).

    Returns:
        Tupla (índice_do_melhor_chunk, texto_do_chunk).

    Raises:
        ValueError: se o índice ainda não foi criado (base vazia).
    """
    if vectorizer is None or embeddings is None or not all_text_segments:
        raise ValueError(
            "A base de conhecimento está vazia. Adicione documentos PDF para continuar."
        )

    # Transforma a pergunta no mesmo espaço vetorial dos documentos
    query_vec = vectorizer.transform([prompt])
    similarities = cosine_similarity(query_vec, embeddings).flatten()

    best_match_index = int(np.argmax(similarities))
    best_match_segment = all_text_segments[best_match_index]

    logging.info(
        "Melhor correspondência: índice %d (similaridade=%.4f)",
        best_match_index,
        float(similarities[best_match_index]),
    )

    return best_match_index, best_match_segment


def try_fallback_search(prompt, vectorizer, embeddings, all_text_segments):
    """
    Segunda tentativa de busca: recria o índice e pesquisa de novo.

    Útil se o índice em memória ficou inconsistente (ex.: após upload
    ou falha parcial). Se ainda assim falhar, devolve mensagem amigável.

    Args:
        prompt: pergunta do usuário.
        vectorizer: vectorizer atual (pode ser recriado).
        embeddings: matriz atual (pode ser recriada).
        all_text_segments: chunks disponíveis.

    Returns:
        (índice, segmento) em caso de sucesso, ou
        (None, mensagem_de_erro) se a busca falhar de novo.
    """
    try:
        logging.info("Tentando buscar novamente após recriar embeddings.")
        vectorizer, embeddings = create_embeddings(all_text_segments, client=None)
        best_match_index, best_match_segment = search_with_embeddings(
            prompt, vectorizer, embeddings, all_text_segments
        )
        return best_match_index, best_match_segment
    except Exception as e:
        logging.error("Erro ao tentar a busca de fallback: %s", e)
        return None, "Desculpe, não consegui encontrar uma resposta para sua pergunta."
