import os
import streamlit as st
import pickle
import time
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv() # take environment variables from .env.

st.title("News Research Tool")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)
    
process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store.pkl"

main_placefolder = st.empty()
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.6, max_tokens=500)

if process_url_clicked:
    # load data
    loader = UnstructuredURLLoader(urls=urls, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    main_placefolder.text("Data Loading...Started...")
    data = loader.load()
    # split data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","],
        chunk_size=1000
    )
    main_placefolder.text("Text Splitter...Started...")
    docs = text_splitter.split_documents(data)
    # create embeddings and save it to FAISS index
    embeddings = HuggingFaceEmbeddings(
        model_name="D:/models/all-MiniLM-L6-v2"
    )
    vectorstore =  FAISS.from_documents(docs, embeddings)
    main_placefolder.text("Embedding Vector Started Building...")
    time.sleep(2)
    
    # Save the FAISS index to a pickle file
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)
    
query = main_placefolder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            docs = vectorstore.similarity_search(query, k=3)
            context = "\n\n".join(doc.page_content for doc in docs)
            prompt = f"""
            Answer the question using ONLY the context below.
            
            Context:
            {context}
            
            Question:
            {query}
            """
            response = llm.invoke(prompt)
            st.header("Answer")
            st.write(response.content)
            