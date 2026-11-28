import chromadb

# Connexion à la base persistante
client = chromadb.PersistentClient(path="./chroma_db")

# Récupération des collections
collections = client.list_collections()

print("=== COLLECTIONS DISPONIBLES ===")

if not collections:
    print("Aucune collection trouvée.")
else:
    for collection in collections:
        # Compatibilité avec différentes versions de ChromaDB
        name = collection.name if hasattr(collection, "name") else collection

        print(f"\nCollection : {name}")

        col = client.get_collection(name=name)

        # Nombre de documents indexés
        print(f"Nombre d'éléments : {col.count()}")

        # Afficher quelques données
        results = col.peek(3)

        print("Exemples :")
        print(results.get("documents"))
        print(results.get("metadatas"))