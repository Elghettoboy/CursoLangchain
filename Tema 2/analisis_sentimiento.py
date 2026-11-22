from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_google_genai import ChatGoogleGenerativeAI
import json
import re

# Configuramos el modelo de chat
chat = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Función auxiliar para convertir el contenido del modelo a texto str
def obtener_texto(contenido):
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        textos = [bloque["text"] for bloque in contenido if isinstance(bloque, dict) and "text" in bloque]
        return "\n".join(textos)
    return str(contenido)

# Limpia espacios y limita a 500 caracteres
def preprocess_text(text):
    """Limpia el texto eliminando espacios extras"""
    return text.strip()[:500]

preprocess = RunnableLambda(preprocess_text)

# Generación de Resumen
def generate_summary(text):
    """Genera un resumen del texto"""
    prompt = f"Resume en una sola oración: {text}"
    response = chat.invoke(prompt)
    return obtener_texto(response.content) 

summary_branch = RunnableLambda(generate_summary)

# Análisis de sentimiento con formato JSON
def analyze_sentiment(text):
    """Analiza el sentimiento y lo devuelve estructurado"""
    
    prompt = f"""Analiza el sentimiento del siguiente texto.
    Responde ÚNICAMENTE en formato JSON válido:
    {{ "sentimiento": "positivo|negativo|neutro", "razon": "justificacion breve"}}
    
    Texto: {text}""" 
    
    response = chat.invoke(prompt)
    
    # 1. Convertir la lista de bloques a una cadena de texto limpia
    texto_raw = obtener_texto(response.content)
    
    # 2. Eliminar comillas inversas o bloques ```json si el modelo los añade
    texto_limpio = re.sub(r"```(?:json)?\n?", "", texto_raw).strip("` \n")
    
    try:
        return json.loads(texto_limpio)
    except json.JSONDecodeError:
        return {"sentimiento": "neutro", "razon": "Error en el análisis"}
    
sentiment_branch = RunnableLambda(analyze_sentiment)

# Combinación de resultados
def merge_results(data):
    """Combina los resultados de ambas ramas en un formato único"""
    return {
        "resumen": data["resumen"],
        "sentimiento": data["sentimiento_data"]["sentimiento"],
        "razon": data["sentimiento_data"]["razon"]
    }     
merger = RunnableLambda(merge_results)

# Ejecución paralela
parallel_analysis = RunnableParallel({
    "resumen": summary_branch,
    "sentimiento_data": sentiment_branch
})

# Cadena completa usando pipes
chain = preprocess | parallel_analysis | merger

reviews_batch = [
    "Excelente producto, muy satisfecho con la compra",
    "Terrible calidad, no lo recomiendo para nada",
    "Esta bien, cumple con su funcion basica pero nada especial"
]

resultado_batch = chain.batch(reviews_batch)
print(resultado_batch)

