# Config de modelos
EMBEDDING_MODEL = "gemini-embedding-001"

#Config del vector store
CHROMA_DB_PATH = "/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/chroma_db"

# Modelos de consulta y generacion
QUERY_MODEL= "gemini-3.5-flash-lite"
GENERATION_MODEL= "gemini-3.5-flash-lite"

# Config retriever
SEARCH_TYPE = "mmr"
MMR_DIVERSITY_LAMBDA = 0.7
MMR_FETCH_K = 20
SEARCH_K = 2