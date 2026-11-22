from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

class AnalisisTexto(BaseModel):
    resumen : str = Field(description="Resumen breve del texto")
    sentimiento : str = Field(description=" Sentimiento del texto (Positivo, neutro o negativo)")
    

chat = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

structured_chat = chat.with_structured_output(AnalisisTexto)

texto_prueba = "Me encanto la pelicula de Mary & Max"

resultado = structured_chat.invoke(f"Analiza el siguiente texto: {texto_prueba}")

print(resultado.model_dump_json)

'''class Usuario(BaseModel):
    id: int
    nombre: str
    activo: bool = True
    
data = {"id": "123", "nombre": "ana" }

usuario = Usuario(**data)
print(usuario.model_dump_json())'''