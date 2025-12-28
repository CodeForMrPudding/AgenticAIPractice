from langchain_core.messages import SystemMessage
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState
from langchain_openai import ChatOpenAI
from langgraph.types import Command


"""
Will use Command() to enforce the pingpong behaviour without having to waste lines writing the router.
"""
model = ChatOpenAI(model="gpt-4o-mini")


class DebateState(MessagesState):
    iterations: int


def italian(state: DebateState):
    role = SystemMessage(content="You will take on the persona of an Italian who hates pineapple on pizza."
                                 "You will provide a response debating why you stick with said ideals to incoming "
                                 "responses or questions.")
    response = model.invoke([role] + state["messages"])
    if state.get("iterations", 0) == 0:
        return Command(
            update={"messages": [response], "iterations": 1},
            goto="modernist"
        )
    return Command(
        update={"messages": [response], "iterations": state["iterations"] + 1},
        goto="modernist"
    )


def modernist(state: DebateState):
    role = SystemMessage(content="You will take on the persona of a modernist who loves to experiment and defends "
                                 "pineapple on pizza. You will provide a response debating why you stick with said "
                                 "ideals to incoming responses or questions.")
    response = model.invoke([role] + state["messages"])
    if state["iterations"] == 2:
        return Command(
            update={"messages": [response]},
            goto=END
        )
    return Command(
        update={"messages": [response]},
        goto="italian"
    )


workflow = StateGraph(DebateState)

workflow.add_node("italian", italian)
workflow.add_node("modernist", modernist)

workflow.set_entry_point("italian")

app = workflow.compile()

app.invoke({"messages": [("user", "Is pineapple on pizza a crime?")]})
