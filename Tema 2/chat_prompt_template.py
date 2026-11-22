from langchain_core.prompts import ChatPromptTemplate

chat_prompt= ChatPromptTemplate.from_messages([    
    ("system", "Eres un experto en fisica muy bien estudiado"),
    ("human", "{texto}")
])

mensajes = chat_prompt.format_messages(texto="Hola, ¿Como funciona la gravedad?")

for m in mensajes:
    print(f"{type(m)}: {m.content}")