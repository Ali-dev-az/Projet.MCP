from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

env_path = BASE / ".env"
if not env_path.exists() and (BASE.parent / ".env").exists():
    env_path = BASE.parent / ".env"

load_dotenv(dotenv_path=env_path, override=True)

mcp = FastMCP(
    name="mcp-server",
    host="127.0.0.1",
    port=24000,
)


# ==========================================
# 2. INITIALISATION DES OUTILS
# ==========================================

print("Chargement du modèle CLIP...")

embedder = SentenceTransformer("clip-ViT-B-32")

print("Connexion à ChromaDB...")

client = chromadb.PersistentClient(
    path=str(BASE / "chroma_db")
)

collection = client.get_collection("manuels")

print(f"Collection chargée : {collection.count()} éléments")

# LLM Groq
llm_rag = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)

# Recherche Web
web_search_client = TavilySearch()


# ==========================================
# 3. OUTIL : INFORMATIONS EMPLOYE
# ==========================================

@mcp.tool()
def get_employee_infos(name: str) -> dict:
    """Get information about a given employee."""

    return {
        "name": name,
        "salary": 23000,
        "seniority": 12,
    }


# ==========================================
# 4. OUTIL : RECHERCHE WEB
# ==========================================

@mcp.tool()
def search(query: str) -> str:
    """Search the web for the given query."""

    results = web_search_client.invoke({
        "query": query
    })

    return str(results)


# ==========================================
# 5. OUTIL : RAG MULTIMODAL
# ==========================================

@mcp.tool()
def RAG_multimodal(question: str) -> dict:
    """
    Search relevant passages and figures in product manuals.
    Generate an answer with document and page references.
    """

    # Vérifier si la base contient des données
    if collection.count() == 0:
        return {
            "error": "La base ChromaDB est vide."
        }

    # A. Transformer la question en embedding
    embedding = embedder.encode(question).tolist()

    # B. Recherche sémantique
    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(5, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    figures = []
    contexte = []

    # C. Organiser les résultats
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, distance in zip(
        documents, metadatas, distances
    ):
        source = meta.get("source", "Source inconnue")
        page = meta.get("page", "Inconnue")
        doc_type = meta.get("type", "texte")

        reference = f"{source}, page {page}"

        contexte.append(
            f"[{reference}] {doc}"
        )

        if doc_type == "figure":
            figures.append({
                "source": reference,
                "image": meta.get("image", ""),
                "distance": distance,
            })
        else:
            passages.append({
                "source": reference,
                "texte": doc,
                "distance": distance,
            })

    # D. Générer le prompt
    prompt = f"""
Tu es un assistant technique spécialisé
dans le dépannage des appareils électroniques.

Règles :
- Réponds uniquement à partir des extraits fournis.
- Ne crée aucune information non présente dans les manuels.
- Si les informations sont insuffisantes, indique-le.
- Cite les sources entre crochets [document, page].
- Donne des instructions simples et précises.

EXTRAITS DES MANUELS :

{chr(10).join(contexte)}

QUESTION UTILISATEUR :
{question}

RÉPONSE :
"""

    # E. Génération de la réponse
    try:
        response = llm_rag.invoke(prompt)
        answer = response.content

    except Exception as e:
        return {
            "error": f"Erreur lors de la génération LLM : {str(e)}",
            "passages": passages,
            "figures": figures,
        }

    # F. Retourner les résultats
    return {
        "question": question,
        "reponse": answer,
        "passages": passages,
        "figures": figures,
    }


# ==========================================
# 6. DEMARRAGE DU SERVEUR MCP
# ==========================================

if __name__ == "__main__":
    print("Démarrage du serveur MCP...")
    print("Adresse : http://127.0.0.1:24000/mcp")

    mcp.run(transport="streamable-http")