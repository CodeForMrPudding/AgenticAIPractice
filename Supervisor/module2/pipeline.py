from langchain_core.messages import SystemMessage
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState
from langchain_openai import ChatOpenAI
from langgraph.types import Command

model = ChatOpenAI(model="gpt-4o-mini")


def planner(state: MessagesState):
    role = SystemMessage(content="You are a code planner that will respond with steps required to write python "
                                 "code for the requirements mentioned by the user. The plan will be a comment plan for "
                                 "python code. Absolutely do not generate any code only the plan.")
    response = model.invoke([role] + state["messages"])
    return Command(
        update={"messages": [response]},
        goto="coder"
    )


def coder(state: MessagesState):
    role = SystemMessage(content="You are a coder that will implement python code based on the plan provided. Respond "
                                 "with only the completed code and nothing else.")
    response = model.invoke([role] + state["messages"])
    return Command(
        update={"messages": [response]},
        goto="tester"
    )


def tester(state: MessagesState):
    print("PASSED")
    return Command(
        goto=END
    )


workflow = StateGraph(MessagesState)

workflow.add_node("planner", planner)
workflow.add_node("coder", coder)
workflow.add_node("tester", tester)

workflow.set_entry_point("planner")

app = workflow.compile()
app.invoke({"messages": [("user", "Write a simple hello world function.")]})
