from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import shutil



PDF_PATH = ''
DB_LOCATION = ''
COLLECTION_NAME = 'pdf_collection'

def build_retriever(rebuild=False):
    
    '''crwates or loads a chroma vector db from a pdf file
    returns a retriever that can search the pdf content'''
    
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    
    if rebuild and os.path.exists(DB_LOCATION):
        shutil.rmtree(DB_LOCATION)
        
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_LOCATION   
    )
    
    # only add documents if the database does not already exist
    
    if rebuild or not os.path.exists(DB_LOCATION) or len(vector_store.get()['ids']) ==0:
        print('Loading PDF ...')
        
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        print(f'Loaded {len(documents)} pages from the PDF')
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        
        chunks = text_splitter.split_documents(documents)
        print(f'Split PDF into {len(chunks)} chunks')
        
        ids = [str(i) for i in range(len(chunks))   ]
        
        vector_store.add_documents(
            documents=chunks,
            ids=ids
            
        )
        
        print('PDF added to Chorma database ')
        
        
    retriever = vector_store.as_retriever(
        search_kwargs={'k': 5}
        
    )
    
    return retriever