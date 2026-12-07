from langchain.chat_models import init_chat_model
from langchain.tools import tool
import os 
from pydantic import BaseModel, Field
from langchain_core.callbacks import UsageMetadataCallbackHandler 

class Movie(BaseModel):
    title: str = Field(description='The title of the movie')
    year: int = Field(description='The year the movie was released')
    director: str = Field(description='The director of the movie')
    rating: float = Field(description='The movie`s rating out of 10')

custom_profile = {
    "max_input_tokens": 100_000,
    "tool_calling": True,
    "structured_output": True
}

#Se quiser que o perfil seja atualizado
new_profile = model.profile | {"key": "value"}
model.model_copy(update={"profile": new_profile})

model_with_structure = model.with_structure_output(Movie, include_raw=True) #include_raw faz a contagem dos tokens
response = model_with_structure.invoke("Provide details about the movie Inception")
print(response)

os.environ["GOOGLE_API_KEY"] = "your_api_key_here"

callback = UsageMetadataCallbackHandler()

model = init_chat_model(
    "google_genai:gemini-3.6-flash",
    temperature=0.7,
    timeout=30,
    max_retries=2,
    max_tokens=1000,
    thinking_level='low', #Esforço
    reasoning_effort='high', #Esforço
)

#Chamadas de ferramentas de fluxo, raciocinio e outros conteúdos
for chunk in model.stream("What color is the sky?"):
    for block in chunk.content_blocks:
        if block["type"] == "reasoning" and (reasoning := block.get("reasoning")):
            print(f"Reasoning: {reasoning}")
        elif block["type"] == "tool_call_chunk":
            print(f"Tool call chunk: {block}")
        elif block["type"] == "text":
            print(block["text"])
        else:
            ...

#Tranmissão básica de texto
for chunk in model.stream("What color is the sky?"):
    print(chunk.text, end="|", flush=True)

@tool
def get_weather(location: str) -> str:
    "Get the weather at a location"
    return f"It's sunny in {location}"

model_with_tools = model.bind_tools([get_weather]) #Chamada de Ferramenta

response = model.invoke(
    "Tell me a joke",
    config={
        "callbacks": [callback], #Para rastrearmos os tokens utilizados
        "run_name": "joke_generation", #Usamos config e esses metadados para configurações adicionais
        "tags": ["humor", "demo"],
    }
)

'''
Uso de Ferramenta do lado do servidor:
tool = {"type": "web_search"}
model_with_tools = model.bind_tools([tool])
response = ...
print(response.content_blocks)
'''

#Batch é usado para agrupar um conjunto de solicitações independentes para um modelo pode melhorar significativamente o desempenho e reduzir custos
'''responses = modelos.batch([ #Use batc_as_completed() Se você quiser receber a saída de cada entrada individual à medida que ela for sendo gerada
    "What color is the sky?",
    "What is the capital of France?",
    "What is the largest mammal on Earth?"
])

for response in responses:
    print(response)''' #Agrupar um conjunto de solicitações independentes para um modelo pode melhorar significativamente o desempenho e reduzir custos, já que o processamento pode ser feito em paralelo

'''modelos.batch(
    list_of_inputs,
    config={
        'max_concurrency': 5 #Limite de chamadas paralelas
    }
)'''

'''
Exceções de modelo:
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import ModelTimeoutError

model = init_chat_model("openai:gpt-5.6-luna", timeout=0.0001)

try:
    response = model.invoke("Hello")
except ModelTimeoutError:
    print("caught")
Tipos de ErroL\:
ModelAuthenticationError— Chave de API ausente, inválida ou expirada (não é possível tentar novamente)
ModelPermissionDeniedError— credenciais sem permissão (não é possível tentar novamente)
ModelInvalidRequestError— o provedor rejeita a solicitação (não é possível tentar novamente)
ModelNotFoundError— Modelo solicitado não encontrado (não é possível tentar novamente)
ModelRateLimitError— Limite de taxa do provedor excedido (tentativa permitida)
ModelAPIError— falha no servidor do provedor (possibilidade de nova tentativa)
ModelConnectionError— Não foi possível contatar o provedor (tentativa e erro)
ModelTimeoutError— tempo limite da solicitação (possibilidade de nova tentativa)
ContextOverflowError— a entrada excede o limite do contexto do modelo (não é possível repetir)
'''