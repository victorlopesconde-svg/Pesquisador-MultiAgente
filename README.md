# Pesquisador Multiagente com LangChain

Sistema multiagente em Python que pesquisa um tema na web e entrega um relatório em Markdown com fontes. Um **supervisor** coordena sub-agentes especializados, e você aprova (ou rejeita) o plano de pesquisa antes de qualquer busca ser feita (*human-in-the-loop*).

Construído com [LangChain](https://python.langchain.com/), [LangGraph](https://langchain-ai.github.io/langgraph/), Gemini 2.5 Flash e [Tavily](https://tavily.com/).

## Como funciona

```
Usuário ──► Supervisor
              │
              ├─ 1. planejar         → cria o plano de pesquisa
              │        ▼
              │   [ aprovação humana: aprovar / rejeitar com feedback ]
              │        ▼
              ├─ 2. tool_pesquisador → busca na web (Tavily) seguindo o plano
              ├─ 3. redatando        → escreve o texto final em Markdown
              └─ 4. revisar          → corrige clareza, coesão e gramática
                       ▼
                  relatorio.md
```

| Agente | Função |
| --- | --- |
| **Supervisor** | Orquestra os sub-agentes, chamando uma ferramenta por vez, na ordem acima. |
| **Planejador** | Gera um plano numerado de pesquisa; não responde à pergunta. |
| **Pesquisador** | Usa o Tavily para buscar informações e lista as URLs das fontes. |
| **Redator** | Escreve o texto com base apenas no material pesquisado. |
| **Revisor** | Revisa o texto sem remover informações nem a seção "Fontes". |

Se você rejeitar o plano, informe o que deve mudar: o supervisor pede um novo plano ao planejador incluindo o seu feedback.

## Requisitos

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Chave de API do [Google AI Studio](https://aistudio.google.com/apikey) (Gemini)
- Chave de API do [Tavily](https://app.tavily.com/)

## Instalação

```bash
git clone <url-do-repositorio>
cd "Pesquisador Multiagente LangChain"
uv sync
```

Crie um arquivo `.env` na raiz do projeto:

```env
GOOGLE_API_KEY=sua_chave_google
TAVILY_API_KEY=sua_chave_tavily
```

## Uso

```bash
uv run multi.py
```

1. Informe o tema da pesquisa.
2. Leia o plano proposto e responda `s` para aprovar ou `n` para rejeitar (e diga o que deve mudar).
3. Aguarde a pesquisa, a redação e a revisão.
4. O relatório final é salvo em `relatorio.md`.

## Estrutura do projeto

| Caminho | Descrição |
| --- | --- |
| `multi.py` | Sistema multiagente principal (supervisor + sub-agentes). |
| `relatorio.md` | Exemplo de relatório gerado. |
| `learning_agents.py/` | Estudos: delegação, saída estruturada e streaming. |
| `learning_models/` | Estudos: modelos, multimodal, seleção dinâmica e tool calls. |
| `learning_tools/` | Estudos: criação de ferramentas e acesso a contexto. |
| `learning_messages/` | Estudos: mensagens no LangChain. |

## Tecnologias

- LangChain (`create_agent`, `HumanInTheLoopMiddleware`)
- LangGraph (checkpointer em memória)
- Gemini 2.5 Flash (`langchain-google-genai`)
- Tavily (`langchain-tavily`)
- `python-dotenv`
# Pesquisador-MultiAgente
