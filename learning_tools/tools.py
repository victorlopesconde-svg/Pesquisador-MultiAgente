from langchain.tools import tool

#Forma padrão e básica de chamada de TOOLS:
@tool("db_search", description="Search about DataBase") #custom name and description
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return f"Found {limit} results for '{query}'"

#DEFINIÇÃO DE ESQUEMA AVANÇADO: defina entradas complexas
from pydantic import Field, BaseModel
from typing import Literal

class WeatherInput(BaseModel):
    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius",
        description="Temperature unit preference"
    )
    include_forecast: bool = Field(
        default=False,
        description="Include 5-day forecast"
    )

@tool(args_schema=WeatherInput)
def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
    """Get current weather and optional forecast."""
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result

#Para retornar chamadas de erros personalizadas ou tentar novamente chamadas de ferramentas com falha
from collections.abc import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest


@wrap_tool_call
def handle_tool_errors(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    """Convert tool exceptions into ToolMessages the model can handle."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({e})",
            tool_call_id=request.tool_call["id"],
        )


agent = create_agent(
    model="google_genai:gemini-3.6-flash",
    tools=[],
    middleware=[handle_tool_errors],
)

#Injeção de Estado: As ferramentas acessam o estado do grafo por meio de ToolRuntime
from langchain.tools import tool, ToolRuntime

@tool
def get_message_count(runtime: ToolRuntime) -> str:
    """Get the number of messages in the conversation."""
    messages = runtime.state["messages"]
    return f"There are {len(messages)} messages."


#SELEÇÃO DINÂMICA DE FERRAMENTAS: seleciona as ferramentas conforme o estado do agente e para a ocasião específica
'''São muitas formas, então depois olho na documentação.'''


#FERRAMENTAS SERVIDORES MCP: Em vez de criar uma ferramenta manualmente, você se conecta a um servidor MCP 
# e adapta as ferramentas que ele anuncia para o formato de ferramentas LangChain, prontas para serem 
# repassadas a um agente como qualquer outra ferramenta.

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

async with MCPAdapter("https://example.com/mcp") as adapter:
    tools = await adapter.list_tools()
    agent = create_agent("claude-sonnet-4-6", tools)