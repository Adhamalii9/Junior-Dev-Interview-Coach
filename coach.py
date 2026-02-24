import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import shutil


# --- CONFIG ---
DATA_PATH = "./data"
DB_PATH = "./interview_db_local"
MODEL_NAME = "gemma3:4b"  # Matches your screenshot!

def main():
    # Setup data folder
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created '{DATA_PATH}'. Put your .txt files there and restart.")
        return

    print("--- 📚 Reading your interview notes...")
    loader = DirectoryLoader(DATA_PATH, glob="./*.txt", loader_cls=TextLoader)
    docs = loader.load()

    if not docs:
        print("Folder is empty! Add a .txt file to ./data first.")
        return

    # 1. Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    # 2. Local Embeddings (Fast & Free)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 3. Create the Database - Clear the old data before starting
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)

    # 4. Connect to your Ollama Desktop App
    llm = OllamaLLM(model=MODEL_NAME)

    # 5. Define the Coach's Personality
    template = """You are a Senior .NET Interview Coach. 
    Use the provided context to help the student answer.
    Context: {context}
    Question: {question}
    Coach's Advice:"""
    
    QA_PROMPT = PromptTemplate.from_template(template)

    # 6. The Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_db.as_retriever(),
        chain_type_kwargs={"prompt": QA_PROMPT}
    )

    print("\n✅ COACH IS READY! (Type 'exit' to stop)")
    while True:
        user_input = input("\nAsk Coach: ")
        if user_input.lower() in ['exit', 'quit']: break
        
        print("Thinking...")
        response = qa_chain.invoke(user_input)
        print(f"\n[COACH]: {response['result']}\n" + "-"*30)

if __name__ == "__main__":
    main()