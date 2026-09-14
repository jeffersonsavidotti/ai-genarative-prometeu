"""
Processamento de PDFs (extração de texto e divisão em chunks).

Na aula de RAG, este é o passo de INGESTÃO:
1. Ler o PDF (PyMuPDF / fitz)
2. Extrair o texto de cada página
3. Dividir em segmentos (chunks) para indexação

Os chunks depois vão para embedding.py (TF-IDF) e alimentam a busca.
"""

import os
import logging

import fitz  # PyMuPDF


def extract_text_from_pdf(file):
    """
    Extrai todo o texto de um arquivo PDF.

    Args:
        file: objeto file-like aberto em modo binário (ex.: open(..., "rb")
              ou UploadedFile do Streamlit).

    Returns:
        String com o texto concatenado de todas as páginas.
    """
    pdf_data = file.read()
    doc = fitz.open(stream=pdf_data, filetype="pdf")
    text = ""
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text += page.get_text()
    return text


def split_text(text, max_len=50000):
    """
    Divide o texto em segmentos menores (chunks).

    Chunking por palavras: evita cortar no meio de uma palavra.
    O max_len=50000 é bem grande — em documentos curtos costuma
    resultar em ~1 chunk por PDF. Em produção costuma-se usar
    chunks menores (ex.: 500–2000 caracteres) com overlap.

    Args:
        text: texto completo do PDF.
        max_len: tamanho máximo aproximado de cada segmento (em caracteres).

    Returns:
        Lista de strings (segmentos).
    """
    words = text.split()
    segments = []
    current_segment = []
    current_length = 0

    for word in words:
        # +1 conta o espaço que será inserido no join
        if current_length + len(word) + 1 > max_len:
            segments.append(" ".join(current_segment))
            current_segment = []
            current_length = 0
        current_segment.append(word)
        current_length += len(word) + 1

    if current_segment:
        segments.append(" ".join(current_segment))

    return segments


def _resolve_data_dir():
    """
    Descobre onde estão os PDFs, independente do CWD.

    Casos comuns na aula:
    - Rodando na raiz do repo → app/Data
    - Rodando dentro de app/ ou no Docker (WORKDIR /app) → Data
    """
    candidates = [
        os.path.join("app", "Data"),
        "Data",
        os.path.join(os.path.dirname(__file__), "..", "Data"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return os.path.normpath(path)
    return os.path.normpath(candidates[0])


def load_existing_pdfs():
    """
    Carrega todos os PDFs da pasta de dados e retorna os chunks.

    Observação didática sobre caminhos:
    - O upload em main.py salva em "./Data".
    - Em Docker o volume monta ./app em /app, então os PDFs ficam em /app/Data.
    - Por isso resolvemos a pasta com _resolve_data_dir().

    Returns:
        Lista de segmentos de texto de todos os PDFs encontrados.
    """
    data_dir = _resolve_data_dir()
    if not os.path.isdir(data_dir):
        logging.warning("Pasta de PDFs não encontrada: %s", data_dir)
        return []

    pdf_paths = [
        os.path.join(data_dir, filename)
        for filename in os.listdir(data_dir)
        if filename.lower().endswith(".pdf")
    ]

    all_text_segments = []
    for pdf_path in pdf_paths:
        with open(pdf_path, "rb") as file:
            text = extract_text_from_pdf(file)
            text_segments = split_text(text)
            logging.info(
                "PDF %s: %d caracteres, %d segmentos",
                pdf_path,
                len(text),
                len(text_segments),
            )
            all_text_segments.extend(text_segments)

    return all_text_segments
