import os
# Configuracion de los directorios
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_DIR = os.path.join(BASE_DIR, "users")

# Crear los directorios si no existen
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(USERS_DIR,exist_ok=True)

# Configuracion del modelo
DEAFULT_MODEL = "gemini-3.5-flash-lite"
# Configuracion de la memoria
MAX_VECTOR_RESULTS = 3
MEMORY_CATEGORIES= [
    "personal",
    "profesional",
    "preferencias",
    "hechos_importantes"
]

# Configuraciones de la interfaz
PAGE_TITLE = "Chat Multi-Usuario con memoria hecha por elghettoboy"
PAGE_ICON = "🤖"

