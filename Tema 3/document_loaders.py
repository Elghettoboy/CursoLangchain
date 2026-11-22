from langchain_community.document_loaders import WebBaseLoader

#Para paginas web
loader = WebBaseLoader("https://qa.scarlet.devs-quarkz.com/landing/")

docs= loader.load()
print(docs)

# Para PDF's
'''loader = PyPDFLoader("/home/elghettoboy/Escritorio/CursoLangchain/Tema 3/cvAlessandroSanchez.pdf")

pages = loader.load()

#print(dir(pages[0]))

for i, page in enumerate(pages):
    print(f"=== Pagina {i+1} ===")
    print(f"Contenido: {page.page_content}")
    print(f"Metadatos: {page.metadata}")
    '''