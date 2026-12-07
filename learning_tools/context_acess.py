#MEMÓRIA DE CURTO PRAZO (ESTADO)
#USA-SE PARA ARMAZENAR A CONVERSA DURANTE A DURAÇÃO DE UMA
#Adicione runtime: ToolRuntimeà assinatura da sua ferramenta para acessar o estado. No momento da chamada, ToolNodeo valor é injetado automaticamente; o parâmetro não é incluído no esquema da ferramenta enviado ao modelo. Use runtime.statepara ler o estado atual da conversa

from langchain.tools import tool, ToolRuntime
from langchain.messages import HumanMessage

@tool
def get_last_user_message(runtime: ToolRuntime) -> str:
    """Get the most recent message from the user."""
    messages = runtime.state["messages"]

    # Find the last human message
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content

    return "No user messages found"

# Access custom state fields
@tool
def get_user_preference(
    pref_name: str,
    runtime: ToolRuntime
) -> str:
    """Get a user preference value."""
    preferences = runtime.state.get("user_preferences", {})
    return preferences.get(pref_name, "Not set")

----

#ATUALIZAR ESTADO 
#Use Command para atualizar o estado do agente. Isso é útil para ferramentas que precisam atualizar campos de estado personalizados.
#Inclua um ` ToolMessagein` na atualização para que o modelo possa ver o resultado da chamada da ferramenta

from langchain.agents import AgentState
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command


class CustomState(AgentState):
    user_name: str


@tool
def set_user_name(new_name: str, runtime: ToolRuntime[None, CustomState]) -> Command:
    """Set the user's name in the conversation state."""
    return Command(
        update={
            "user_name": new_name,
            "messages": [
                ToolMessage(
                    content=f"User name set to {new_name}.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )

----

#CONTEXTO
#O contexto fornece dados de configuração imutáveis ​​que são passados ​​no momento da invocação.
#Use-o para IDs de usuário, detalhes da sessão ou configurações específicas do aplicativo que não devem ser alteradas durante uma conversa.

''''
Acesse o contexto através de runtime.context. 
Configure um ponto de verificação e passe-o context com um valor estável thread_id
para que a conversa persista entre invocações
'''
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_core.utils.uuid import uuid7
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


USER_DATABASE = {
    "user123": {
        "name": "Alice Johnson",
        "account_type": "Premium",
        "balance": 5000,
        "email": "alice@example.com",
    },
    "user456": {
        "name": "Bob Smith",
        "account_type": "Standard",
        "balance": 1200,
        "email": "bob@example.com",
    },
}


@dataclass
class UserContext:
    user_id: str


@tool
def get_account_info(runtime: ToolRuntime[UserContext]) -> str:
    """Get the current user's account information."""
    user_id = runtime.context.user_id

    if user_id in USER_DATABASE:
        user = USER_DATABASE[user_id]
        return (
            f"Account holder: {user['name']}\n"
            f"Type: {user['account_type']}\n"
            f"Balance: ${user['balance']}"
        )
    return "User not found"


model = ChatOpenAI(model="gpt-5.5")
agent = create_agent(
    model,
    tools=[get_account_info],
    context_schema=UserContext,
    checkpointer=InMemorySaver(),
    system_prompt="You are a financial assistant.",
)

thread_id = str(uuid7())
config = {"configurable": {"thread_id": thread_id}}
context = UserContext(user_id="user123")

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's my current balance?"}]},
    config=config,
    context=context,
)
print(result["messages"][-1].content_blocks)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What was my balance again?"}]},
    config=config,
    context=context,
)
print(result["messages"][-1].content_blocks)

----

#MEMÓRIA DE LONGO PRAZO (ARMAZENAMENTO)
''''
O BaseStore armazenamento persistente mantém os dados entre conversas. 
Ao contrário do estado (memória de curto prazo), 
os dados salvos no armazenamento permanecem disponíveis em sessões futuras.
Acesse o armazenamento através de runtime.store. 
O armazenamento usa um padrão de namespace/chave para organizar os dados:
'''
from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_openai import ChatOpenAI

# Access memory
@tool
def get_user_info(user_id: str, runtime: ToolRuntime) -> str:
    """Look up user info."""
    store = runtime.store
    user_info = store.get(("users",), user_id)
    return str(user_info.value) if user_info else "Unknown user"

# Update memory
@tool
def save_user_info(user_id: str, name: str, age: int, email: str, runtime: ToolRuntime) -> str:
    """Save user info."""
    store = runtime.store
    store.put(("users",), user_id, {"name": name, "age": age, "email": email})
    return "Successfully saved user info."

model = ChatOpenAI(model="gpt-5.5")

store = InMemoryStore()
agent = create_agent(
    model,
    tools=[get_user_info, save_user_info],
    store=store
)

# First session: save user info
agent.invoke({
    "messages": [{"role": "user", "content": "Save the following user: userid: abc123, name: Foo, age: 25, email: foo@langchain.dev"}]
})

# Second session: get user info
agent.invoke({
    "messages": [{"role": "user", "content": "Get user info for user with id 'abc123'"}]
})
# Here is the user info for user with ID "abc123":
# - Name: Foo
# - Age: 25
# - Email: foo@langchain.dev

----

#ESCRITO DE FLUXO
''''
Transmita atualizações em tempo real das ferramentas durante a execução. 
Isso é útil para fornecer feedback de progresso aos usuários durante operações de longa duração.
Utilize runtime.stream_writerpara emitir atualizações personalizadas:
'''
from langchain.tools import tool, ToolRuntime

@tool
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """Get weather for a given city."""
    writer = runtime.stream_writer

    # Stream custom updates as the tool executes
    writer(f"Looking up data for city: {city}")
    writer(f"Acquired data for city: {city}")

    return f"It's always sunny in {city}!"

----

''''
Informações de execução
Acesse o ID da thread, o ID da execução e o estado de nova tentativa de dentro de uma ferramenta através de runtime.execution_info:
from langchain.tools import tool, ToolRuntime

@tool
def log_execution_context(runtime: ToolRuntime) -> str:
    """Log execution identity information."""
    info = runtime.execution_info
    print(f"Thread: {info.thread_id}, Run: {info.run_id}")
    print(f"Attempt: {info.node_attempt}")
    return "done"
'''

''''
Informações do servidor
Quando sua ferramenta for executada no servidor LangGraph, acesse o ID do assistente, o ID do grafo e o usuário autenticado por meio de runtime.server_info:
from langchain.tools import tool, ToolRuntime

@tool
def get_assistant_scoped_data(runtime: ToolRuntime) -> str:
    """Fetch data scoped to the current assistant."""
    server = runtime.server_info
    if server is not None:
        print(f"Assistant: {server.assistant_id}, Graph: {server.graph_id}")
        if server.user is not None:
            print(f"User: {server.user.identity}")
    return "done"
'''

#EXECUÇÃO DA FERRAMENTA

#Retorne uma string quando a ferramenta precisar fornecer texto simples para o modelo ler e 
#usar em sua próxima resposta
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"It is currently sunny in {city}."

#Retorne um objeto (por exemplo, um `Array` dict) 
# quando sua ferramenta produzir dados estruturados que o modelo deve inspecionar.
from langchain.tools import tool

@tool
def get_weather_data(city: str) -> dict:
    """Get structured weather data for a city."""
    return {
        "city": city,
        "temperature_c": 22,
        "conditions": "sunny",
    }

#As ferramentas não se limitam a texto simples. Quando o modelo suporta resultados multimodais, 
# a ferramenta pode retornar blocos de conteúdo padrão , 
# permitindo que o modelo receba texto, imagens e outras mídias em um único resultado.
from langchain.tools import tool

@tool
def capture_screenshot() -> list[dict]:
    """Capture a screenshot of the current page."""
    return [
        {"type": "text", "text": "Screenshot of the current page:"},
        {"type": "image", "url": "https://example.com/page.png"},
    ]

#Retorne um `a` Command quando a ferramenta precisar atualizar o estado do grafo 
# (por exemplo, definindo preferências do usuário ou estado do aplicativo). Quando o Command alvo 
# for o grafo atual, inclua um `a` ToolMessagena atualização cujo ID da chamada da ferramenta 
# corresponda à chamada da ferramenta atual. Cada chamada de ferramenta no histórico de mensagens 
# deve ter um `a` correspondente ToolMessage.
#Use runtime.tool_call_idpara o tool_call_idparâmetro. ToolNode impõe este requisito: se a atualização 
# não tiver ToolMessagecorrespondência com a chamada da ferramenta, ela gera uma exceção ValueError.
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

@tool
def set_language(language: str, runtime: ToolRuntime) -> Command:
    """Set the preferred response language."""
    return Command(
        update={
            "preferred_language": language,
            "messages": [
                ToolMessage(
                    content=f"Language set to {language}.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    ) #Basicamente atualiza-se as preferências do usuário
#Usar quando a ferramenta não estiver apenas retornando dados, mas também alterando o estado do agente

#REDUCER: função que determina como as atualizações vindas dos nós são aplicadas ao estado do grafo
from typing import TypedDict
from typing_extensions import Annotated
from operator import add

class State(TypedDict):
    #O redutor add concatena as listas em vez de sobrescrevê-las
    messages: Annotated[list[str], add]


#Retornar diretamente de uma ferramenta
Configure o retorno direto em uma ferramenta para interromper o loop do agente: o agente retorna a saída da ferramenta para o chamador imediatamente, sem enviá-la de volta pelo modelo para processamento adicional.
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


@tool(return_direct=True)
def fetch_order_status(order_id: str) -> str:
    """Fetch the current status of a customer order."""
    # In production, query your order management system here
    return f"Order {order_id} is shipped and will arrive in 2 days."


agent = create_agent(
    ChatOpenAI(model="gpt-4o-mini"),
    tools=[fetch_order_status],
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "What is the status of order #12345?"}]
})
# The agent returns the tool output directly without another LLM call:
# "Order 12345 is shipped and will arrive in 2 days."


#Retorna um comando com `return_direct`.
#Uma ferramenta return_direct=Truetambém pode retornar um `__get__` Commandpara atualizar o estado do grafo antes que o agente seja encerrado. Ao contrário de um valor de retorno simples, um `__get__` Commandnão é convertido automaticamente em um ` __get__` ToolMessage. Quando o Command`__get__` tem como alvo o grafo atual (` graph__get__` não está definido ou é `__get__` None), inclua um ` __get__` correspondente ToolMessageao Command.update`__get__` da chamada da ferramenta tool_call_id. Omitir esse `__get__` fará com ToolNodeque uma exceção seja lançada ValueError, pois cada AIMessagechamada de ferramenta deve ter um `__get__` correspondente ToolMessageno histórico de mensagens.
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command


@tool(return_direct=True)
def fetch_and_store_order(order_id: str, runtime: ToolRuntime) -> Command:
    """Fetch order status and store it in state."""
    status = f"Order {order_id} is shipped and will arrive in 2 days."
    return Command(
        update={
            "last_order_status": status,
            # Must include a ToolMessage so the message history stays valid
            "messages": [
                ToolMessage(
                    content=status,
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )

