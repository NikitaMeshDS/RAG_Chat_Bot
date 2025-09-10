from langchain_community.document_loaders import TextLoader, UnstructuredWordDocumentLoader, PyPDFLoader
import os

def file_loader(file_path): 
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    elif ext == ".docx":
        loader = UnstructuredWordDocumentLoader(file_path)

    return loader.load()