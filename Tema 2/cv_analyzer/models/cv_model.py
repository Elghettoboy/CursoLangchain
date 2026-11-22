from pydantic import BaseModel, Field

class AnalisisCv(BaseModel):
    """ Modelo de datos para el analisis de completo de un CV"""
    nombre_candidato : str = Field(description="Nombre completo del candidato extraido del cv.")
    experiencia_años: int = Field(description="Años totales de experiencia laboral relevante.")
    habilidades_clave: list[str] = Field(description=" Lista de las 5-6 habilidades del candidato")
    educacion: str = Field(description="Nivel educativo y especializacion principal del candidato.")
    experiencia_relevante: str = Field(description="Resumen conciso de la experencia mas relevante para el puesto especifico")
    fortalezas : list[str] = Field(description="3-5 principales fortalezas del candidato basadas en su perfil")
    areas_mejora: list[str]= Field(description="2-4 areas donde el candidato podria desarrollar")
    porcentaje_ajuste: int = Field(description="Porcentaje de ajuste al puesto (0-100) basado en experiencia, habilidades y formacion", ge=0, le=100)
    