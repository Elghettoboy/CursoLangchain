from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

#1. Cargar el documento PDF
loader = PyPDFLoader("/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/Miguel de Cervantes El Ingenioso Hidalgo Don Quijote de la Mancha.pdf")
pages = loader.load()

#Dividir en chunks mas pequeños
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=3000,
    chunk_overlap= 200
    
)

chunks =text_splitter.split_documents(pages)

'''#2. Combinar todas las paginas en un texto unico
full_text = ""
for page in pages:
    full_text += page.page_content + ""
    '''

#3. Pasar el texto al LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
sumaries=[]

i = 0
for chunk in chunks:
    if i > 10:
        break
    response = llm.invoke(f"Haz un resumen de los puntos mas importantes del siguiente documento {chunk.page_content}")
    sumaries.append(response.content)
    i+= 1

print(sumaries)

final_sumary = llm.invoke(f"Combina y sintetiza estos resumenes en un resumen coherente y completo: {" ".join(sumaries)}")
print(final_sumary.content)

