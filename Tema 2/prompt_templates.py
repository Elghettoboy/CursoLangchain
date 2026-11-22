from langchain_core.prompts import PromptTemplate

template = """ Eres un experto en fisica. Sugiere un tema de interes para un debate {debate}"""

prompt = PromptTemplate(
    template= template,
    input_variables= ["debate"]
)

prompt_lleno = prompt.format(debate = " La gravedad")
print(prompt_lleno)