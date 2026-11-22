from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

plantilla_sistema = SystemMessagePromptTemplate.from_template("" \
    "Eres un {rol} especializado en {especialidad}. Responde de manera {tono}"

    )

plantilla_humano = HumanMessagePromptTemplate.from_template(
    "Mi pregunta sobre {tema} es: {pregunta}"
)

chat_prompt = ChatPromptTemplate.from_messages([
    plantilla_sistema,
    plantilla_humano
])

mensajes =chat_prompt.format_messages(
    rol = "ingeniero en sistemas",
    especialidad = "backend e IA",
    tono = "Profesional y accesible",
    tema= "Abstraccion",
    pregunta = "¿Como mejorar la abstraccion?"
)

for m in mensajes:
    print(m.content)