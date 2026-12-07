import os
import sys
import uuid

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from dotenv import load_dotenv

load_dotenv()

# Falha cedo, com mensagem clara, se faltar alguma chave de API.
_faltando = [k for k in ("GOOGLE_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
if _faltando:
    sys.exit(f"Defina {', '.join(_faltando)} no arquivo .env antes de rodar.")

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


def _resposta_final(result) -> str:
    """Texto da última mensagem de um sub-agente (nunca vazio)."""
    texto = result["messages"][-1].text.strip()
    return texto or "O agente não retornou conteúdo."


# ---------------------------------------------------------------- Planejador
planejador_prompt = """Você é um planejador de pesquisas.
Você NÃO responde à pergunta do usuário: você apenas cria um plano de pesquisa.
Entregue um plano numerado, passo a passo, com:
- os tópicos/perguntas que precisam ser pesquisados;
- os tipos de fonte confiáveis a consultar;
- a estrutura sugerida para o texto final.
Seja claro e conciso. Responda somente com o plano."""

planejador_agente = create_agent(model=model, system_prompt=planejador_prompt, tools=[])


@tool
def planejar(request: str) -> str:
    """Cria um plano de pesquisa detalhado, passo a passo, para o pedido do usuário.
    Use isso PRIMEIRO, antes de qualquer pesquisa.

    Input: O pedido original do usuário (e, se o plano anterior foi rejeitado, o motivo da rejeição).
    Output: Um plano de pesquisa numerado.
    """
    result = planejador_agente.invoke({"messages": [{"role": "user", "content": request}]})
    return _resposta_final(result)


# --------------------------------------------------------------- Pesquisador
pesquisador_prompt = """Você é um pesquisador que busca informações relevantes e confiáveis.
Use a ferramenta de busca (Tavily) para encontrar as informações; não responda de memória.
Faça quantas buscas forem necessárias para cobrir o plano recebido.
Na resposta, apresente as informações encontradas de forma organizada e, ao final,
uma seção "Fontes" com o título e a URL COMPLETA de cada fonte usada."""

pesquisador_agente = create_agent(
    model=model,
    system_prompt=pesquisador_prompt,
    tools=[TavilySearch(max_results=3)],
)


@tool
def tool_pesquisador(request: str) -> str:
    """Pesquisa na web informações relevantes e confiáveis, seguindo o plano aprovado.
    Use isso depois de 'planejar' (e somente depois de o plano ser aprovado).

    Input: O pedido original do usuário seguido do plano COMPLETO retornado por 'planejar'. O pesquisador não vê a conversa.
    Output: As informações encontradas, com a lista de fontes (URLs).
    """
    result = pesquisador_agente.invoke({"messages": [{"role": "user", "content": request}]})
    return _resposta_final(result)


# ------------------------------------------------------------------- Redator
redator_prompt = """Você é um redator. A partir do material de pesquisa recebido, escreva um
texto final em português, em Markdown, claro, conciso e bem estruturado (título, seções).
Use somente as informações do material recebido; não invente dados.
Termine com uma seção "Fontes" listando TODAS as URLs do material recebido.
Responda somente com o texto."""

redator_agente = create_agent(model=model, system_prompt=redator_prompt, tools=[])


@tool
def redatando(request: str) -> str:
    """Redige o texto final a partir do resultado da pesquisa.
    Use isso depois de 'tool_pesquisador', para transformar a pesquisa em um texto claro, conciso e fácil de entender.

    Input: O pedido original do usuário, seguido do resultado COMPLETO retornado por 'tool_pesquisador', incluindo todas as fontes (links). O redator não vê a conversa, então tudo o que ele precisa deve estar neste texto.
    Output: Texto redigido com base na pesquisa, com a lista de fontes utilizadas.
    """
    result = redator_agente.invoke({"messages": [{"role": "user", "content": request}]})
    return _resposta_final(result)


# ------------------------------------------------------------------- Revisor
revisar_prompt = """Você é um revisor de textos. Corrija clareza, coesão, gramática e erros
do texto recebido, sem remover informações nem a seção "Fontes".
Responda SOMENTE com o texto revisado completo, em Markdown, sem comentários,
introduções ou sugestões extras."""

revisar_agente = create_agent(model=model, system_prompt=revisar_prompt, tools=[])


@tool
def revisar(texto: str) -> str:
    """Revisa o texto redigido, corrigindo clareza, coesão e erros.
    Use isso depois de 'redatando', para revisar o texto antes de entregá-lo ao usuário.

    Args:
        texto: O texto COMPLETO retornado por 'redatando', incluindo as fontes. Se houver pontos específicos a melhorar, inclua-os depois do texto. O revisor não vê a conversa.
    """
    result = revisar_agente.invoke({"messages": [{"role": "user", "content": texto}]})
    return _resposta_final(result)


# ---------------------------------------------------------------- Supervisor
Supervisor_prompt = (
    "Você é um supervisor de agentes e coordena a pesquisa pedida pelo usuário, "
    "chamando UMA ferramenta por vez, nesta ordem:\n"
    "1. 'planejar' com o pedido do usuário.\n"
    "2. 'tool_pesquisador' com o pedido do usuário e o plano completo. "
    "Se essa chamada for rejeitada, o plano não foi aprovado: chame 'planejar' de novo "
    "incluindo o motivo da rejeição e depois tente 'tool_pesquisador' outra vez.\n"
    "3. 'redatando' com o pedido do usuário e o resultado completo da pesquisa (com as fontes).\n"
    "4. 'revisar' passando o texto completo redigido no argumento 'texto'.\n"
    "Ao final, responda APENAS com o texto revisado, exatamente como retornado por 'revisar', "
    "sem comentários adicionais."
)


def _descricao_plano(tool_call, state, runtime) -> str:
    """Mostra o último plano gerado para o usuário aprovar antes da pesquisa."""
    plano = next(
        (m.text for m in reversed(state["messages"]) if m.type == "tool" and m.name == "planejar"),
        "(nenhum plano encontrado)",
    )
    return f"Plano proposto:\n\n{plano}\n\nAprove o plano para iniciar a pesquisa."


# A aprovação do plano acontece antes da pesquisa: o usuário vê o plano já gerado
# por 'planejar' e aprova (ou rejeita com feedback) a chamada a 'tool_pesquisador'.
# O HumanInTheLoopMiddleware precisa de um checkpointer para pausar e retomar.
agent_superviser = create_agent(
    model=model,
    system_prompt=Supervisor_prompt,
    tools=[planejar, tool_pesquisador, redatando, revisar],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "tool_pesquisador": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": _descricao_plano,
                }
            },
        )
    ],
    checkpointer=InMemorySaver(),
)


_chamadas_exibidas: set[str] = set()


def executar(entrada, config):
    """Roda o supervisor, mostrando as chamadas de ferramentas, e retorna as interrupções pendentes."""
    interrupcoes = []
    for update in agent_superviser.stream(entrada, config, stream_mode="updates"):
        for node, data in update.items():
            if node == "__interrupt__":
                interrupcoes.extend(data)
                continue
            for msg in (data or {}).get("messages", []):
                if msg.type == "ai" and msg.tool_calls:
                    for call in msg.tool_calls:
                        # Ao retomar após a aprovação, a mesma mensagem é reemitida.
                        if call["id"] in _chamadas_exibidas:
                            continue
                        _chamadas_exibidas.add(call["id"])
                        print(f"\nTool call: {call['name']}({call['args']})")
                elif msg.type == "tool":
                    print(f"Tool result ({msg.name}): {msg.text}")
                elif msg.type == "ai":
                    print(f"\n{msg.text}")
    return interrupcoes


def main() -> None:
    query = input("O que você quer pesquisar? ").strip()
    if not query:
        sys.exit("Nenhum tema informado.")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    interrupcoes = executar({"messages": [{"role": "user", "content": query}]}, config)
    while interrupcoes:
        decisoes = []
        for action in interrupcoes[0].value["action_requests"]:
            print(f"\n{action.get('description', action['name'])}")
            if input("Aprovar? (s/n) ").strip().lower().startswith("s"):
                decisoes.append({"type": "approve"})
            else:
                motivo = input("O que deve mudar? ").strip() or "O usuário rejeitou o plano."
                decisoes.append({"type": "reject", "message": motivo})
        interrupcoes = executar(Command(resume={"decisions": decisoes}), config)

    relatorio = agent_superviser.get_state(config).values["messages"][-1].text.strip()
    if not relatorio:
        sys.exit("O supervisor terminou sem gerar o relatório.")
    with open("relatorio.md", "w", encoding="utf-8") as f:
        f.write(relatorio + "\n")
    print("\nRelatório salvo em relatorio.md")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nExecução interrompida.")
