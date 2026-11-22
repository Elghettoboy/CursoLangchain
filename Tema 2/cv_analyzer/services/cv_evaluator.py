from langchain_google_genai import ChatGoogleGenerativeAI
from models.cv_model import AnalisisCv
from prompts.cv_prompts import crear_sistema_prompts

def crear_evaluador_cv():
    modelo_base = ChatGoogleGenerativeAI(
        model = "gemini-3.5-flash-lite",
        temperature =0.1
    ) 
    
    modelo_estructurado = modelo_base.with_structured_output(AnalisisCv)
    chat_prompt = crear_sistema_prompts()
    cadena_evaluacion = chat_prompt | modelo_estructurado 
    
    return cadena_evaluacion


def evaluar_candidato(texto_cv: str, descripcion_puesto: str)-> AnalisisCv:
    try:
        cadena_evaluacion = crear_evaluador_cv()
        
        resultado = cadena_evaluacion.invoke({
            "texto_cv": texto_cv,
            "descripcion_puesto": descripcion_puesto
        })
        
        return resultado
    
    except Exception as e:
        return AnalisisCv(
            nombre_candidato="Error en procesamiento",
            experiencia_años= ["Error al procesar cv"],
            educacion= "No se puede determinar",
            experiencia_relevante ="Error en el analisis",
            fortalezas="Requiere chequeo manual",
            areas_mejora= ["Verificar formato y legibilidad del PDF"],
            porcentaje_ajuste=0
        )