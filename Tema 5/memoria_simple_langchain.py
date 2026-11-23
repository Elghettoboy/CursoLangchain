from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
from langchain_core.messages import HumanMessage,AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory


# Evita advertencias en la terminal
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt= ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente util"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

store = {}
"""Guarda el historial de mensajes en memoria volatil"""
def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Cadena de memoria automatica por sesion
chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key= "input",
    history_messages_key= "history"
)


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
session_id = "session_terminal"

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
    
    respuesta = chain_with_memory.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    )
    print(f"\nAsistente:\n{extraer_texto(respuesta)}\n")
