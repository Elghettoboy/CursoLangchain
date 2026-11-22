from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import streamlit as st 

# Función auxiliar para extraer texto limpio de las respuestas del modelo
def obtener_texto(contenido):
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        textos = [bloque["text"] for bloque in contenido if isinstance(bloque, dict) and "text" in bloque]
        return "\n".join(textos)
    return str(contenido)

# Configurar la página de la app
st.set_page_config(page_title="ELCHATBOY", page_icon="🤖")
st.title("Chatbot del ghettoboy 🤖")
st.markdown("Este es mi chatbot siguiendo el curso de udemy")

# Botón para reiniciar la conversación en la barra lateral
with st.sidebar:
    if st.button("Nueva Conversación"):
        st.session_state.mensajes = []
        st.rerun()

# Instanciar el modelo de Chat
chat_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Historial de mensajes en session_state
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
    
# Crear plantilla de prompt para modelo de chat con historial
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente útil y amigable llamado ElChatBoy."),
    MessagesPlaceholder(variable_name="historial"),
    ("human", "{mensaje}")
])

# Creamos la cadena usando LCEL 
cadena = prompt_template | chat_model

# Mostrar mensajes previos en la interfaz
for msg in st.session_state.mensajes:
    if isinstance(msg, SystemMessage):
        continue
    
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    
    with st.chat_message(role):
        st.markdown(obtener_texto(msg.content))

# Entrada de texto del usuario 
pregunta = st.chat_input("Escribe tu mensaje: ")

if pregunta:
    # Mostrar el mensaje del usuario en la pantalla
    with st.chat_message("user"):
        st.markdown(pregunta)
    
    # Generar y mostrar respuesta del asistente con streaming
    try:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Streaming de la respuesta
            for chunk in cadena.stream({"mensaje": pregunta, "historial": st.session_state.mensajes}):
                fragmento = obtener_texto(chunk.content)
                full_response += fragmento
                response_placeholder.markdown(full_response + "▌")
                
            response_placeholder.markdown(full_response)
            
        # Almacenar en la memoria de Streamlit
        st.session_state.mensajes.append(HumanMessage(content=pregunta))
        st.session_state.mensajes.append(AIMessage(content=full_response))

    except Exception as e:
        st.error(f"Error al generar respuesta: {str(e)}")
        st.info("Verifica que tu API Key de Gemini esté configurada correctamente.")