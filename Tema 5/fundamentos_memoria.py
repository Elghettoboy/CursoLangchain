from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
from langchain_core.messages import HumanMessage,AIMessage

# Evita advertencias en la terminal
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt= ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente util"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

history = []

# Funcion para extraer el texto
def extraer_texto(respuesta) -> str:
    if isinstance(respuesta.content, list):
        return "".join(
            bloque.get("text","")
            for bloque in respuesta.content 
            if isinstance(bloque, dict) and bloque.get("type") == "text"
        )
    return str(respuesta.content)


print("Chat en terminal (escribe 'salir' para terminar)\n")

while True:
    try:
        user_input = input("Tu: ").strip()
    except(EOFError, KeyboardInterrupt):
        print("\nHasta luego amiguito")
        break
    
    
    if not user_input:
        continue
    if user_input.lower() in {"salir", "exit", "quit"}:
        print("Hasta luego")
        break
    
    respuesta = chain.invoke({"history": history, "input": user_input})
    print(f"\nAsistente:\n{extraer_texto(respuesta)}\n")
    
    # Actualizamos el historial de mensajes
    history.extend([
        HumanMessage(content=user_input),
        AIMessage(content=respuesta.content)
    ])
    