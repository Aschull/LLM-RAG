import os
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


# Carrega as variáveis de ambiente (sua chave da API)
load_dotenv()

app = FastAPI(title="AI Service")

# 1. Configurar o Banco de Vetores (Local)
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="meu_conhecimento")

# 2. Modelo de Embedding Gratuito (roda no seu PC)
embed_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Cliente da Groq (ou OpenAI)
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)

# Modelo de dados para a requisição
class Question(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.post("/ask")
async def ask_llm(request: Question):
    try:
        # Chamada assíncrona para o modelo
        response = client.responses.create(
            input=request.prompt,
            model="openai/gpt-oss-20b",
        )
        answer = response.output_text
        
        return {"answer": answer}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/treinar")
async def treinar(conteudo: str):
    # Transforma o texto em números e guarda no banco
    vector = embed_model.embed_query(conteudo)
    collection.add(
        embeddings=[vector],
        documents=[conteudo],
        ids=[str(os.urandom(4).hex())]
    )
    return {"status": "Informação guardada no cérebro do RAG!"}


@app.get("/perguntar")
async def perguntar_rag(pergunta: str):
    # A. Busca a informação mais parecida no banco local
    query_vector = embed_model.embed_query(pergunta)
    resultados = collection.query(query_embeddings=[query_vector], n_results=1)
    # Verificação de segurança
    if not resultados['documents'] or not resultados['documents'][0]:
        return {"status": "erro", "mensagem": "Nenhum contexto encontrado no banco de dados para essa pergunta."}
    
    contexto = resultados['documents'][0][0]

    # B. Envia a pergunta + o contexto para o LLM
    prompt_final = f"Contexto: {contexto}\n\nPergunta: {pergunta}\nResponda apenas com base no contexto acima."
    
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt_final}]
    )
    
    return {
        "resposta_da_ia": response.choices[0].message.content,
        "fonte_usada": contexto
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

