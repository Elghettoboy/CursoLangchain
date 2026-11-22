import warnings
warnings.filterwarnings("ignore")  # Silencia los avisos en consola

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
cadena = llm | StrOutputParser()

pregunta = "¿En que año llego el ser humano a la luna?"
print("Pregunta: ", pregunta)

respuesta = cadena.invoke(pregunta)
print("Respuesta: ", respuesta.content)