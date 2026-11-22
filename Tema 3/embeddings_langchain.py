from langchain_google_genai import GoogleGenerativeAIEmbeddings
import numpy as np


embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

texto1 = "La capital de Francia es Paris"
texto2 = "Paris es un nombre comun para mascotas"

vec1 = embeddings.embed_query(texto1)
vec2 = embeddings.embed_query(texto2)


# print(f"Dimension de los vectores: {len(vec1)}")

# cos_sim = np.dot(vec1,vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# print(f"Similitud coseno entre vec1 y vec2: {cos_sim:.3f}")
