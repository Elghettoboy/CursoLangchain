import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import GoogleDriveLoader

# Carga las variables desde el .env en la raíz del proyecto
load_dotenv(Path(__file__).parent.parent / ".env")

loader = GoogleDriveLoader(
    folder_id=os.getenv("GOOGLE_DRIVE_FOLDER_ID", ""),
    credentials_path=os.getenv("credentials_path", ""),
    token_path=os.getenv("token_path", ""),
    recursive=True,

)