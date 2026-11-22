
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

plantilla = PromptTemplate(
    input_variables= ["nombre"],
    template= "Saluda al usuario con su nombre\nNombre del usuario:{nombre}\nAsistente: "
)

chain = plantilla | chat | StrOutputParser()

resultado = chain.invoke({"nombre": "Ale"})
print(resultado)