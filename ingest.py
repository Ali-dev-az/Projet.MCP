from pathlib import Path
import chromadb
import fitz
from PIL import Image
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
MANUELS = BASE / "manuels"
IMAGES = BASE / "images_extraites"
IMAGES.mkdir(exist_ok=True)

model = SentenceTransformer("clip-ViT-B-32")  # texte ET images dans le meme espace
client = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
try:
    client.delete_collection("manuels")  # reindexation propre
except Exception:
    pass
col = client.create_collection("manuels", metadata={"hnsw:space": "cosine"})


def decouper(texte: str, taille: int = 300):
    morceaux, courant = [], ""
    for ligne in texte.splitlines():
        if len(courant) + len(ligne) > taille and courant:
            morceaux.append(courant.strip())
            courant = ""
        courant += ligne + " "
    if courant.strip():
        morceaux.append(courant.strip())
    return morceaux


for pdf in MANUELS.glob("*.pdf"):
    doc = fitz.open(pdf)
    for num, page in enumerate(doc, start=1):
        texte_page = page.get_text()

        # Texte
        for i, chunk in enumerate(decouper(texte_page)):
            col.add(
                ids=[f"{pdf.stem}-p{num}-t{i}"],
                documents=[chunk],
                embeddings=[model.encode(chunk).tolist()],
                metadatas=[{"type": "texte", "source": pdf.name, "page": num, "image": ""}],
            )

        # Images (figures)
        for j, info in enumerate(page.get_images(full=True)):
            pix = fitz.Pixmap(doc, info[0])
            if pix.n - pix.alpha >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            chemin = IMAGES / f"{pdf.stem}-p{num}-img{j}.png"
            pix.save(str(chemin))
            col.add(
                ids=[f"{pdf.stem}-p{num}-i{j}"],
                documents=[f"Figure page {num}. Contexte : {texte_page[:300]}"],
                embeddings=[model.encode(Image.open(chemin)).tolist()],
                metadatas=[{"type": "figure", "source": pdf.name, "page": num, "image": str(chemin)}],
            )

print("Elements indexes :", col.count())