from fastapi import FastAPI, UploadFile, File
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

client = OpenAI(
    base_url = "https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

def call_llm(query,context):
    completion = client.chat.completions.create(
        model = "zai-org/GLM-5.2:novita",
        messages= [
            {
                "role": "system",
                "content" : 
                        """
                        You are a RAG assistant.
                        Answer ONLY using the provided context.
                        If the answer is not present in the context, say:
                        'I couldn't find that information in the provided documents.'
                        Do not make up facts.
                        """
                    },
                    {
                        "role": "user",
                        "content": f"""
                            Context:
                            {context}
                            Question:
                            {query}
                            """
            }
        ]
    )
    return completion.choices[0].message.content

class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        self.index = None
        self.chunks = []

    def add_documents(self, chunks):
        vectors = self.model.encode(
            chunks,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype(np.float32)

        if self.index is None:
            dimension = vectors.shape[1]
            self.index = faiss.IndexFlatIP(dimension)

        self.index.add(vectors)
        self.chunks.extend(chunks)
        self.save()
       

    def save(self):
        if self.index is not None:
            faiss.write_index(self.index, "index.faiss")

        with open("chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self):
            if os.path.exists("index.faiss"):
                self.index = faiss.read_index("index.faiss")

            if os.path.exists("chunks.pkl"):
                with open("chunks.pkl", "rb") as f:
                    self.chunks = pickle.load(f)


    def search(self, query, k=3):
        if self.index is None:
            return {"message": "No documents indexed yet."}

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_vector, k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            results.append({
                "score": float(score),
                "text": self.chunks[idx]
            })

        return results


vector_store = VectorStore()
vector_store.load()


def chunk_docs(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


@app.post("/ingest-docs")
async def upload_file(file: UploadFile = File(...)):
    pdf_bytes = await file.read()

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    text = ""

    for page in doc:
        text += page.get_text()

    chunks = chunk_docs(text)

    vector_store.add_documents(chunks)

    return {
        "chunks": len(chunks),
        "message": "Document indexed successfully"
    }


@app.post("/query")
def search_query(query: str):
    results = vector_store.search(query)
    context = "\n\n".join(
                    item["text"]
                    for item in results if item["score"] > 0.5
                )
    
    answer = call_llm(query, context)

    return {
        "answer": answer,
        "sources": results
    }