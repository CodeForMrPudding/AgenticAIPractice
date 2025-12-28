from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.memory import MemorySaver

model = ChatOpenAI(model="gpt-4o-mini")

memory = MemorySaver()


@tool
def send_email(recipient: str, body: str):
    print("Email sent")


tools = [send_email]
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

app = workflow.compile(checkpointer=memory, interrupt_before=["tools"])

config = {"configurable": {"thread_id": "1"}}
app.invoke({"messages": [("user", "Send an email to boss@company.com saying I quit.")]}, config=config)

curr_state = app.get_state(config=config)
last_message = curr_state.values["messages"][-1]
if last_message.tool_calls:
    print("--- GRAPH PAUSED FOR APPROVAL ---")
    app.invoke(None, config=config)

