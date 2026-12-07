from langchain.agents import create_agent,  AgentState
from pydantic import BaseModel
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.utils.uuid import uuid7
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware, MemoryMiddleware, SkillsMiddleware, SummarizationMiddleware
from langchain.agents.middleware import ModelRetryMiddleware, ToolRetryMiddleware, PIIMiddleware

class MyState(AgentState): #Estrutura de estado do agente que será mantida entre as chamadas
    user_id: str
    call_count: int

class Answer(BaseModel): #Saída estruturada do agente
    summary: str
    confidence: float

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

backend = StateBackend()

agent = create_agent(
    model=model,
    system_prompt="You are an agent that provides answers to user questions.",
    response_format=Answer,
    state_schema=MyState, 
    checkpointer=InMemorySaver(),
    middleware=[
        FilesystemMiddleware(backend=backend), #Para o agente executar tarefas de forma assíncrona e manter o estado entre as chamadas
        SummarizationMiddleware(model=model, backend=backend),
        MemoryMiddleware(backend=backend, sources=["./AGENTS.md"]),
        SkillsMiddleware(backend=backend, sources=["./AGENTS.md"]), #Gerenciamento de contexto e habilidades do agente, permitindo que ele aprenda e se adapte com base nas interações anteriores
        ModelRetryMiddleware(max_retries=2),
        ToolRetryMiddleware(max_retries=2),#Usados para lidar com falhas temporárias na comunicação com o modelo ou ferramentas externas, garantindo maior robustez nas respostas do agente
        PIIMiddleware("email"), #Usado para detectar e mascarar informações pessoais identificáveis (PII) nas respostas do agente, garantindo a privacidade do usuário
    ],
)

config = {"configurable": {"thread_id": str(uuid7())}}
result = agent.invoke({"messages": [{"role": "user", "content": "Summarize AI Trends"}]})
result["structured_response"]