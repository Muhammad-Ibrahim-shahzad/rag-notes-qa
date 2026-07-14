import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq


def extract_text_from_pdf(pdf_path: str) -> str:

    reader = PdfReader(pdf_path)
    content = []
    print(f"Number of pages: {len(reader.pages)}")
    
    for page in reader.pages:
        text = page.extract_text()
        content.append(text)
    
    result = "\n\n".join(content)
    print(f"Total characters extracted: {len(result)}")
    return result

def chunk_text(text: str, chunk_size: int = 600, step: int = 500) -> list[str]:
    chunks = []
    for i in range(0,len(text),step):
        chunks.append(text[i : i + chunk_size])
    print(f"Total Number of chunks: {len(chunks)}")
    return chunks

def embed_and_store(chunks: list[str], model, collection) -> None:
    embeddings = model.encode(chunks)
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embeddings.tolist(),
        documents=chunks
    )

def retrieve_relevant_chunks(query: str, model, collection) -> list[str]:
    query_embedding = model.encode([query])
    
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3
    )
    return results['documents'][0]

def prompt_building(results: list[str], query) -> str: 
    context = "\n\n".join(results)
    
    prompt = f"""Answer the question only using the context below. If the answer isn't in the context, say you don't know.
    Context:{context}
    Question: {query}
    """
    return prompt

def main():

    load_dotenv()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    clients = chromadb.Client()    
    collection = clients.create_collection(name="notes")

    pdf_path = input("File path: ")
    
    text = extract_text_from_pdf(pdf_path)
    
    chunks = chunk_text(text)

    embed_and_store(chunks, model, collection)
    
    user = input("What do you want to ask? ")
    result = retrieve_relevant_chunks(user, model, collection)

    prompt = prompt_building(result, user)
    chat = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{
        "role": "user",
        "content": prompt
        }],
    )
    print(chat.choices[0].message.content)

if __name__ == "__main__" : 
    main()