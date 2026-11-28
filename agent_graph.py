from pathlib import Path
from typing import Annotated, Literal, Optional
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from garantie_agent import consulter_garantie

BASE = Path(__file__).resolve().parent
env_path = BASE / ".env"
if not env_path.exists() and (BASE.parent / ".env").exists():
    env_path = BASE.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

mcp_client = MultiServerMCPClient(
    {
        "mcp_server": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:24000/mcp",
        }
    }
)

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class SAVState(TypedDict):
    messages: Annotated[list, add_messages]
    categorie: Optional[Literal["documentation", "garantie"]]
    image_ref: Optional[str]
    reponse_finale: Optional[str]


async def build_sav_graph():
    mcp_tools = await mcp_client.get_tools()
    rag_tools = [t for t in mcp_tools if "rag" in t.name.lower()] or mcp_tools

    agent_doc_runner = create_agent(
        model=llm,
        tools=rag_tools,
        system_prompt=(
            "Tu es l'agent documentaire SAV. Utilise RAG_multimodal pour répondre aux "
            "questions techniques ou de dépannage à partir des manuels et figures. "
            "Cite toujours les sources [document, page]."
        ),
    )

    agent_garantie_runner = create_agent(
        model=llm,
        tools=[consulter_garantie],
        system_prompt=(
            "Tu es l'agent garantie SAV. Extrais le numéro de série de la demande et "
            "appelle consulter_garantie pour indiquer clairement si le produit est "
            "sous garantie et jusqu'à quelle date."
        ),
    )

    async def orchestrateur_node(state: SAVState) -> dict:
        if state.get("reponse_finale"):
            return {}

        last_user_msg = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )
        img_info = f" (Image/référence : {state['image_ref']})" if state.get("image_ref") else ""

        decision = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        "Classe la demande dans UNE seule catégorie : 'garantie' (question de "
                        "garantie ou numéro de série) ou 'documentation' (panne, voyant, "
                        "pictogramme, manuel, utilisation). Réponds uniquement par un seul mot."
                    )
                ),
                HumanMessage(content=f"{last_user_msg}{img_info}"),
            ]
        )
        raw = decision.content.strip().lower()
        categorie: Literal["documentation", "garantie"] = (
            "garantie" if "garantie" in raw else "documentation"
        )
        return {"categorie": categorie}

    def route_orchestrateur(
        state: SAVState,
    ) -> Literal["agent_documentaire", "agent_garantie", "end"]:
        if state.get("reponse_finale"):
            return "end"
        return "agent_garantie" if state.get("categorie") == "garantie" else "agent_documentaire"

    async def agent_documentaire_node(state: SAVState) -> dict:
        last_user_msg = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )
        contenu = last_user_msg
        if state.get("image_ref"):
            contenu = f"{last_user_msg}\nImage jointe : {state['image_ref']}"

        res = await agent_doc_runner.ainvoke({"messages": [HumanMessage(content=contenu)]})
        reponse = res["messages"][-1].content
        return {"messages": [AIMessage(content=reponse)], "reponse_finale": reponse}

    async def agent_garantie_node(state: SAVState) -> dict:
        last_user_msg = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )
        res = await agent_garantie_runner.ainvoke(
            {"messages": [HumanMessage(content=last_user_msg)]}
        )
        reponse = res["messages"][-1].content
        return {"messages": [AIMessage(content=reponse)], "reponse_finale": reponse}

    builder = StateGraph(SAVState)
    builder.add_node("orchestrateur", orchestrateur_node)
    builder.add_node("agent_documentaire", agent_documentaire_node)
    builder.add_node("agent_garantie", agent_garantie_node)

    builder.add_edge(START, "orchestrateur")
    builder.add_conditional_edges(
        "orchestrateur",
        route_orchestrateur,
        {
            "agent_documentaire": "agent_documentaire",
            "agent_garantie": "agent_garantie",
            "end": END,
        },
    )
    builder.add_edge("agent_documentaire", "orchestrateur")
    builder.add_edge("agent_garantie", "orchestrateur")

    return builder.compile()