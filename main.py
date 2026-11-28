import asyncio
from langchain.messages import HumanMessage
from agent_graph import build_sav_graph


async def main():
    graph = await build_sav_graph()

    while True:
        user_query = input("\nQuestion (ou 'exit') : ").strip()
        if user_query.lower() == "exit":
            break
        if not user_query:
            continue

        image_ref = input("Référence image (Entrée si aucune) : ").strip() or None
        response = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=user_query)],
                "image_ref": image_ref,
                "reponse_finale": None,
            }
        )
        print(f"\n[{response.get('categorie')}] {response['reponse_finale']}")


if __name__ == "__main__":
    asyncio.run(main())