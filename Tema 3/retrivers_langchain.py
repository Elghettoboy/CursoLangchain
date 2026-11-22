from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

vectorstore = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory= "/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/contratos/chroma_db"
)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":2})

consulta = "¿Donde se encuentra el local del contrato en el que participa María Jiménez Campos?"
resultados = retriever.invoke(consulta)

print("Top 3 documentos mas similares a la consulta: \n")
for i, doc in enumerate(resultados, start=1):
    print("--------------------------------")
    print(f"Contenido:  {doc.page_content}")
    print(f"Metadatos: {doc.metadata}")
