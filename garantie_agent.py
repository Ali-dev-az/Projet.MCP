import calendar
from datetime import date

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool

load_dotenv(override=True)

MODEL = "groq:openai/gpt-oss-120b"

# Registre en lecture seule (simulé)
REGISTRE = {
    "PX200-0042": {"produit": "Imprimante PX-200", "date_achat": "2025-03-15", "duree_mois": 24},
    "PX200-0099": {"produit": "Imprimante PX-200", "date_achat": "2023-01-10", "duree_mois": 12},
}


def ajouter_mois(d: date, n: int) -> date:
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte le registre de garantie (lecture seule) à partir d'un numéro de série."""
    print(f"consulter_garantie appelé pour {numero_serie}")
    fiche = REGISTRE.get(numero_serie.strip().upper())
    if fiche is None:
        return {"numero_serie": numero_serie, "trouve": False}
    fin = ajouter_mois(date.fromisoformat(fiche["date_achat"]), fiche["duree_mois"])
    return {
        "numero_serie": numero_serie,
        "trouve": True,
        "produit": fiche["produit"],
        "date_achat": fiche["date_achat"],
        "fin_garantie": fin.isoformat(),
        "sous_garantie": date.today() <= fin,
    }


agent_garantie = create_agent(
    model=MODEL,
    tools=[consulter_garantie],
    system_prompt=(
        "Tu es l'agent garantie d'un service après-vente. "
        "Utilise l'outil consulter_garantie avec le numéro de série fourni, "
        "puis indique clairement si le produit est sous garantie et jusqu'à quelle date."
    ),
)

if __name__ == "__main__":
    question = "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
    resp = agent_garantie.invoke({"messages": [HumanMessage(question)]})
    print(resp["messages"][-1].content)