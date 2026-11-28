from pathlib import Path
import fitz
from PIL import Image, ImageDraw

Path("manuels").mkdir(exist_ok=True)

img = Image.new("RGB", (300, 300), "white")
ImageDraw.Draw(img).ellipse((90, 90, 210, 210), fill="red")
img.save("led_rouge.png")

TEXTE = """Manuel utilisateur - Imprimante PX-200

1. Voyant d'alimentation
Un voyant rouge clignotant indique un bourrage papier. Ouvrez le capot avant, retirez la feuille coincee, puis refermez le capot.

2. Pictogramme du voyant rouge (Figure 1)
Le pictogramme de cercle rouge correspond a une erreur de papier. Si le voyant continue de clignoter apres avoir retire le papier, eteignez l'imprimante pendant 30 secondes puis rallumez-la.

3. Voyant vert fixe
L'imprimante est prete a imprimer.
"""

doc = fitz.open()
page = doc.new_page()
page.insert_textbox(fitz.Rect(50, 50, 545, 450), TEXTE, fontsize=11)
page.insert_image(fitz.Rect(50, 470, 250, 670), filename="led_rouge.png")
doc.save("manuels/manuel_px200.pdf")
print("PDF cree")