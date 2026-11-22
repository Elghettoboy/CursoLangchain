import os
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Cargar documentos PDF
loader = PyPDFDirectoryLoader("/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/contratos")
documentos = loader.load()

print(f"Se cargaron {len(documentos)} páginas/documentos desde el directorio.")

# 2. Dividir el texto (overlap ajustado a un valor inferior al chunk_size)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=5000,
    chunk_overlap=1000
)

docs_split = text_splitter.split_documents(documentos)

print(f"Se crearon {len(docs_split)} chunks de texto.")

# 3. Vectorstore con modelo válido de Google y ruta externa para ChromaDB
vectorstore = Chroma.from_documents(
    docs_split,
    embedding=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory= "/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/chroma_db"
)

# 4. Búsqueda por similitud
consulta = "¿Donde se encuentra el local del contrato en el que participa María Jiménez Campos?"

k_top = 3
resultados = vectorstore.similarity_search(consulta, k=k_top)

print(f"\nTop {len(resultados)} documentos más similares a la consulta:\n")
for i, doc in enumerate(resultados, start=1):
    print(f"--- Resultado {i} ---")
    print(f"Contenido: {doc.page_content}")
    print(f"Metadatos: {doc.metadata}\n")