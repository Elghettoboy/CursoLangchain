import logging
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_chroma import Chroma
import uuid

# Evita advertencias en la terminal
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

CHROMA_PATH = "/home/elghettoboy/Escritorio/CursoLangchain/Tema 5/chromadb"

# Configuracion basica del llm
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Configuracion de la base de datos vectorial (chromadb)
vectorstore = Chroma(
    collection_name="memoria_chat",
    embedding_function=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory=CHROMA_PATH
)


def extraer_texto(respuesta) -> str:
    content = respuesta.content if hasattr(respuesta, "content") else respuesta
    if isinstance(content, list):
        return "".join(
            bloque.get("text", "") if isinstance(bloque, dict) else str(bloque)
            for bloque in content
            if not isinstance(bloque, dict) or bloque.get("type") == "text"
        )
    return str(content)


def guardar_memoria(texto):
    """Guarda informacion relevante del usuario en la base de datos vectorial"""
    try:
        vectorstore.add_texts(
            texts=[texto],
            ids=[str(uuid.uuid4())]
        )
        print(f"[+] Guardado en memoria: {texto}")
    except Exception as e:
        print(f"Error guardando en memoria: {texto}: {e}")


def buscar_memoria(consulta, k=3):
    """Busca documentos relevantes en la memoria de chromadb"""
    try:
        total = vectorstore._collection.count()
        if total == 0:
            return []
        docs = vectorstore.similarity_search(consulta, k=min(k, total))
        return [doc.page_content for doc in docs]
    except Exception as e:
        print(f"Error buscando en memoria: {e}")
        return []


def chatbot_node(state):
    """Nodo principal del grafo"""
    messages = state['messages']
    ultimo_mensaje = extraer_texto(messages[-1]) if messages else ""
    
    # 1. Buscar memorias relevantes
    memorias = buscar_memoria(ultimo_mensaje)
    
    # 2. Crear el prompt con memorias
    system_content = "Eres un asistente que recuerda informacion importante"
    
    if memorias:
        system_content+= "\n\nInformacion que recuerdas: "
        for memoria in memorias:
            system_content += f"\n- {memoria}"
            
    # 3. Generar la respuesta
    messages_con_sistema= [SystemMessage(content=system_content)]+ messages
    response = llm.invoke(messages_con_sistema)
    
    # 4. Guardar informacion relevante del usuario en la memoria vectorial
    mensaje_lower = ultimo_mensaje.lower()
    if "me llamo" in mensaje_lower:
        guardar_memoria(f"El usuario se llama: {ultimo_mensaje}")
    elif any(frase in mensaje_lower for frase in ["trabajo en", "trabajo como", "soy programador", "soy estudiante"]):
        guardar_memoria(f"Trabajo del usuario: {ultimo_mensaje}")
    elif "me gusta" in mensaje_lower or "me encanta" in mensaje_lower:
        guardar_memoria(f"Le gusta:  {ultimo_mensaje}")
    elif "vivo en" in mensaje_lower or "soy de" in mensaje_lower:
        guardar_memoria(f"Ubicacion: {ultimo_mensaje}")
        
    return {"messages": [response]}

# Crear Grafo
workflow = StateGraph(state_schema=MessagesState)
workflow.add_node("chatbot", chatbot_node)
workflow.add_edge(START, "chatbot")

# Compilar con memoria volatil de conversacion

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

def chat(message, thread_id="sesion_terminal"):
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"messages": [HumanMessage(content=message)]}, config)
    return extraer_texto(result["messages"][-1])

def mostrar_memorias():
    """Funcion auxiliar para ver todas las memorias guardadas del usuario"""
    try:
        all_memories = vectorstore.get()
        if all_memories['documents']:
            print("[+] Memorias guardadas")
            for i, memoria in enumerate(all_memories['documents'], 1):
                print(f"{i}. {memoria}")
        else:
            print("[-] No hay memorias guardadas aun")
    except Exception as e:
        print(f"Error obteniendo memorias: {e}")

if __name__ == "__main__":
    print("Chat en terminal (escribe 'salir' para terminar, 'memorias' para ver memorias historicas)\n")
    session_id = "sesion_terminal"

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
        
        if user_input.lower() == "memorias":
            mostrar_memorias()
            continue

        respuesta = chat(user_input, session_id)
        print(f"\nAsistente: ", respuesta)