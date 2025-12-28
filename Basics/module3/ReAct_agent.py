from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini")


@tool
def multiply(a: int, b: int) -> int:
    """
    Use this tool to multiply two integers together.
    Do not use this for addition or division.
    """
    print(a * b)
    return a * b


tools = [multiply]
upd_model = model.bind_tools(tools)


def agent(state: MessagesState):
    response = upd_model.invoke(state["messages"])
    return {"messages": [response]}


workflow = StateGraph(MessagesState)

workflow.add_node("agent", agent)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent",
                               tools_condition)
workflow.add_edge("tools", "agent")

app = workflow.compile()

final_state = app.invoke({"messages": [("user", "What is 42 times 9?")]})

print(final_state["messages"][-1].content)

