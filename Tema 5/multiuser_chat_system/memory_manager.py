import os
import uuid
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from typing_extensions import TypedDict, Annotated
import chromadb
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import USERS_DIR, MAX_VECTOR_RESULTS, DEAFULT_MODEL

# Estado extendido que combina mensajes con memoria vectorial
class MemoryState(TypedDict):
    """Estado que combina mensajes de LangGraph con memoria vectorial"""
    messages: Annotated[List[BaseMessage], add_messages]
    vector_memories = List[str] # ID de memorias vectorial activas
    user_profile: Dict[str, Any] # Perfil del usuario
    last_memory_extraction : Optional[str] # Ultimo mensaje procesado para memorias

class ExtractedMemory(BaseModel):
    """Modelo para memoria extraida estructurada"""
    category: str = Field(description="Categoria: personal, profesional, preferencias, hecho_importantes")
    content: str = Field(description="Contenido de la memoria")
    importance: int = Field(description="Importancia de 1 al 5", ge=1, le=5)

class ModernMemoryManager:
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.user_dir = os.path.join(USERS_DIR, user_id)
        os.makedirs(self.user_dir, exist_ok=True)
        
        # Base de datos vectorial chromadb para memoria transversal
        self.chromadb_path = os.path.join(self.user_dir, "chromadb")
        self._init_vector_db()
        
        # Sistema de extraccion inteligentede memeoria transversal
        self._init_extraccion_system()
        
        # Ruta de la base de datos langgraph
        self.langgraph_db_path = os.path.join(self.user_dir, "langgraph_memory.db")

    def _init_vector_db(self):
        """Inicializa la base de datos vectorial chromadb"""
        try:
            self.vectorstore = Chroma(
                collection_name= f"memoria_{self.user_id}",
                embedding_function= GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
                persist_directory= self.chromadb_path
            )
            
            self.client = chromadb.PersistentClient(path=self.chromadb_path)
            try:
                self.collection = self.client.get_collection(f"memoria_{self.user_id}")
            except:
                self.collection = self.client.create_collection(f"memoria_{self.user_id}")
        except Exception as e:
            print(f"Error inicializando Chromadb: {e}")
            self.vectorstore = None
            self.collection = None
            

    def _init_extraccion_system(self):
        """Inicializa el sistema de extraccion inteligente de memeoria transversal"""
        try:
            self.extraction_llm = ChatGoogleGenerativeAI(model=DEAFULT_MODEL)
            self.memory_parser = PydanticOutputParser(pydantic_object=ExtractedMemory)
            
            self.extraction_template = PromptTemplate(
                template=""" Analiza el siguiente mensaje del usuario y determina si contiene infomacion importante que deba recordarse
Categorias disponibles:
        - persona1 : Nombre, edad, ubicacion, familia, etc.
        - profesional: Trabajo, empresa, proyectos, habilidades
        - preferencias: Gustos, disgustos, preferencias personales
        - hechos_importantes: Informacion relevante que debe recordarse
            
Mensajes del usuario: "{user_message}"
        
Si el mensaje contiene informacion importante, extrae UNA memoria (la mas importante)
Si no contiene la informacion relevante para recordar, responde con categoria "none".

{format_instructions}""",

            input_variables=["user_messages"],
            partion_variables ={"format_instructions": self.memory_parser.get_format_instructions()}
            )

            self.extraction_chain = self.extraction_template | self.extraction_llm | self.memory_parser
        
        except Exception as e:
            print(f"Error inicilizando el sistema de extraccion: {e}")
            self.extraction_chain = None
            
# === Gestion de chats (hibrido: JSON ligero + LangGraph para la persistencia) ===

def get_user_chats(self):
    """Obtiene todos los chats de los usuarios"""
    try:
        # Si no existe archivo de matedatos, retornar vacio
        chats_meta_file = os.path.join(self.user_dir, "chats_meta-json")
        if not os.path.exists(chats_meta_file):
            return []
        
        # En caso de que si exista cargamos los metadatos
        with open(chats_meta_file, 'r', encoding= 'utf-8') as f:
            chats_data = json.load(f)
            
        # Ordenar estos chats por ultima actualizacion
        chats_data.sort(key=lambda x: x.get('updated_at', ''), reversed=True)
        return chats_data
    
    except Exception as e:
        print(f"Error obteniendo chats: {e}")
        return []
    
def _save_chats_metadata(self, chats_data):
        """Guarda metadatos ligeros del chat"""
        try:
            chats_meta_file = os.path.join(self.user_dir, "chats_metadata.json")
            with open(chats_meta_file, "w", encoding='utf-8') as f:
                json.dump(chats_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error guardando metadatos de chat: {e}")


def create_new_chat(self, first_message: str = ""):
    """Crea un nuevo chat y actualiza metadatos"""
    chat_id = str(uuid.uuid4())
    
    # Generar un titulo basado en el primer mensaje
    title = self._generate_chat_title(first_message) if first_message else "Nuevo chat"
    
    # Crear los metadatos del chat
    new_chat = {
        'chat_id': chat_id,
        'title': title,
        'created_at': datetime.now().isoformat(),
        'updated_at': datetime.now().isoformat(),
        'message_count': 0
    }
    
    # Cargar los chats existentes y agregar el nuevo chat
    chats_data = self.get_user_chats()
    chats_data.append(new_chat)
    self._save_chats_metadata(chats_data)
    
    return chat_id

def update_chat_metadata(self, chat_id, title: str = None, increment_messages: bool = False):
    """Actualiza metadatos de un chat"""
    chats_data = self.get_user_chats()
    
    for chat in chats_data:
        if chat['chat_id'] == chat_id:
            if title:
                chat['title'] = title
            if increment_messages:
                chat['messages_count']= chat.get('message_count', 0) + 1
            chat['update_at'] = datetime.now().isoformat()
            break
    else:
        # Si no existe chat, crear entrada
        if chat_id:
            new_chat ={
                'chat_id': chat_id,
                'title': title or "Chat sin titulo",
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat(),
                'message_count': 1 if increment_messages else 0
            }
            chats_data.append(new_chat)
            
    self._save_chats_metadata(chats_data)

def delete_chat(self, chat_id):
    """Elimina un chat de los metadatos"""
    try:
        # Eliminar los metadatos del chat
        chats_data = self.get_user_chats()
        chats_data = [chat for chat in chats_data if chat["chat_id"] != chat_id]
        self._save_chats_metadata(chats_data)
        return True
    except Exception as e:
        print(f"Error eliminando chat: {e}")
        return False

def get_chat_info(self, chat_id):
    """Obtiene los metadatos de un chat especifico"""
    chats = self.get_user_chats()
    for chat in chats:
        if chat['chat_id'] == chat_id:
            return chat
    return None

def _generate_chat_title(self,first_message):
    """Genera un titulo para el chat basado en el primer mensaje"""
    try:
        if not self.extraction_llm:
            return first_message[:30]+ "..." if len(first_message) > 30 else first_message
        
        title_prompt = PromptTemplate(
            template="""Genera un titulo corto (maximo 4-5 palabras) para una conversacion que comienza con este mensaje "{message}"
            El titulo debe:
            - Ser conciso y descriptivo
            - Capturar el tema principal
            - Ser apropiado para un historial de chat
            - No incluir comillas
            Titulo:""",
            
            input_variables= ["messages"]
        )
        
        title_chain = title_prompt | self.extractiom_llm
        
        response = title_chain.invoke({"message": first_message[:200]})
        
        title = response.content.strip().strip('"').strip("'")
        return title if len(title) <= 50 else title[:47] + "..."
    
    except Exception as e:
        print(f"Error al generar el titulo: {e}")
        return first_message[:30] + "..." if len(first_message) > 30 else first_message