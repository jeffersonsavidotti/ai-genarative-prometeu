# Imagem base oficial do Python (slim = menor, sem pacotes extras do sistema)
FROM python:3.9-slim-buster

# Diretório de trabalho dentro do container
WORKDIR /app

# Copia primeiro o requirements para aproveitar cache de camadas do Docker
COPY requirements.txt requirements.txt

# Instala dependências Python sem guardar cache do pip (imagem menor)
RUN pip install --no-cache-dir -r requirements.txt

# Copia o código da pasta app/ para /app no container
COPY app/ .

# Sobe a aplicação Streamlit (porta padrão 8501)
# Observação de aula: Ollama fica no HOST. Se usar Llama local de dentro
# do container, aponte OLLAMA_BASE_URL para http://host.docker.internal:11434
CMD ["streamlit", "run", "main.py"]
