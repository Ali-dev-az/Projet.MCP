import chromadb
from sentence_transformers import SentenceTransformer

# 1. Charger le modèle d'embedding
print("Chargement du modèle CLIP...")
model = SentenceTransformer("clip-ViT-B-32")

# 2. Connexion à ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="manuels")

# 3. Question utilisateur
question = "Que faire si le voyant rouge clignote ?"

# 4. Transformer la question en embedding
question_embedding = model.encode(question).tolist()

# 5. Recherche des documents similaires
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# 6. Afficher les résultats
print("\n========== QUESTION ==========")
print(question)

print("\n========== RÉSULTATS ==========")

for i in range(len(results["documents"][0])):

    document = results["documents"][0][i]
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"\nRésultat {i+1}")
    print("----------------------------")
    print("Contenu :", document)
    print("Source :", metadata.get("source"))
    print("Page :", metadata.get("page"))
    print("Type :", metadata.get("type"))
    print("Distance :", distance)