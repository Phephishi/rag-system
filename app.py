import os
import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Put your real Gemini API key here
os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY_HERE"

st.title("RAG System")

# Load documents from the docs folder
loader = DirectoryLoader("./docs", glob="*.txt", loader_cls=TextLoader)
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# Create embeddings and vector store
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = Chroma.from_documents(chunks, embeddings)

# Create the QA chain
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

# Interface
question = st.text_input("Ask a question about your documents:")

if question:
    with st.spinner("Searching..."):
        result = qa_chain.invoke({"query": question})
        st.write("**Answer:**")
        st.write(result["result"])
        
        st.write("**Sources:**")
        for doc in result["source_documents"]:
            st.write(doc.page_content[:300] + "...")
            st.write("---")
