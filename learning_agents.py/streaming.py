from langchain.messages import AIMessage, HumanMessage

stream = agent.stream_events({"messages": [{"role": "user", "content": "Search for AI news and summarize the latest trends."}]}, version="v3",)

for snapshot in stream.values:
    latest_message = snapshot["messages"][-1]
    if latest_message.content:
        if isinstance(latest_message, HumanMessage):
            print(f"User: {latest_message.content}")
        elif isinstance(latest_message, AIMessage):
            print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        print(f"Calling tools: {[tc['name']for tc in latest_message.tool_calls]}")

#Streaming é para exibir mensagens intermediárias e a atividade da ferramenta à medida que acontecem
