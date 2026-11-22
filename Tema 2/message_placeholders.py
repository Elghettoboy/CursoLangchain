from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

chat_prompt= ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente util que mantiene el contexto de la conversacion"),
    MessagesPlaceholder(variable_name="historial"),
    ("human", "Usuario: {pregunta_actual}")
])

# Aqui simulamos el historial de una conversacion
historial_conversacion =[
    HumanMessage(content="Usuario: ¿Cual es la capital de Francia?"),
    AIMessage(content=" IA: La capital de Francia es Paris"),
    HumanMessage(content="Usuario: ¿Y cuantos habitantes tiene?"),
    AIMessage(content="IA: Paris tiene aproximadamente 2.2 millones de habitantes en la ciudad")
    
]

mensajes = chat_prompt.format_messages(
    historial = historial_conversacion,
    pregunta_actual = "¿Puedes decirme algo interesante de su historia?"
)

for m in mensajes:
    print(m.content)