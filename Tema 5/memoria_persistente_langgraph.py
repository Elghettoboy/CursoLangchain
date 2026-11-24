import logging
from langgraph.graph import MessagesState, StateGraph, START
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# Evita advertencias en la terminal
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

workflow = StateGraph(state_schema=MessagesState)


def chatbot_node(state: MessagesState):
    """Nodo que procesa mensajes y genera respuestas"""
    system_prompt = "Eres un asistente amigable que recuerda conversaciones previas."
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


workflow.add_node("chatbot", chatbot_node)
workflow.add_edge(START, "chatbot")

# Compilar el grafo
conn = sqlite3.connect("historial.db", check_same_thread=False)
memory = SqliteSaver(conn)
app = workflow.compile(checkpointer=memory)


def chat(message: str, thread_id: str = "session_terminal"):
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"messages": [HumanMessage(content=message)]}, config)
    return result["messages"][-1]


def extraer_texto(respuesta) -> str:
    if isinstance(respuesta.content, list):
        return "".join(
            bloque.get("text", "")
            for bloque in respuesta.content
            if isinstance(bloque, dict) and bloque.get("type") == "text"
        )
    return str(respuesta.content)


if __name__ == "__main__":
    print("Chat en terminal (escribe 'salir' para terminar)\n")
    session_id = "session_terminal"

    while True:
        try:
            user_input = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego amiguito")
            break

        if not user_input:
            continue
        if user_input.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego")
            break

        respuesta = chat(user_input, session_id)
        print(f"\nAsistente:\n{extraer_texto(respuesta)}\n")