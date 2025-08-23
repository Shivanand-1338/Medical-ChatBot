from dotenv import load_dotenv
import os
from langchain_pinecone import PineconeVectorStore
from helper import load_pdf_files, filter_to_minimal_docs, text_split, download_embeddings
from pinecone import ServerlessSpec
from pinecone import Pinecone

load_dotenv()
#import google.generativeai as genai 
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

extracted_data = load_pdf_files(r"C:\Users\shiva\OneDrive\Desktop\projects\Medical-ChatBot\Medical-ChatBot\data")
minimal_docs = filter_to_minimal_docs(extracted_data)
text_chunk = text_split(minimal_docs)
embeddings = download_embeddings()
# Initialize Pinecone
pincode_api_key = PINECONE_API_KEY
pc = Pinecone(api_key=pincode_api_key)
# ...existing code...

index_name = "medical-chatbot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# Obtain an Index client — try the common constructors used across SDK versions
try:
    # newer style on some builds
    index = pc.Index(index_name)
except Exception:
    try:
        # fallback: top-level Index class
        from pinecone import Index
        index = Index(index_name)
    except Exception as e:
        raise RuntimeError("Could not get Pinecone Index client; check installed pinecone package/version") from e
# ...existing code...

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunk,
    embedding=embeddings,
    index_name=index_name
)
