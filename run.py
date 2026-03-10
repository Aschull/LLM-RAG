import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "main:app",      # Caminho para o objeto app (arquivo:variável)
        host="0.0.0.0",  # Permite acesso externo (útil para Docker)
        port=8000,       # Porta onde a API vai rodar
        reload=False,     # Reinicia ao salvar arquivos (modo desenvolvimento)
        workers=1        # Número de processos (geralmente 1 com reload=True)
    )
