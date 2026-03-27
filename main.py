from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()
model = SentenceTransformer('all-MiniLM-L6-v2')

class TextRequest(BaseModel):
    text: str

class BatchRequest(BaseModel):
    texts: list[str]

@app.get("/embed")
def embed_one(text: str):
    embedding = model.encode(text).tolist()
    return {"embedding": embedding}

@app.post("/embed-batch")
def embed_batch(body: BatchRequest):
    embeddings = model.encode(body.texts)
    return {"embeddings": [e.tolist() for e in embeddings]}