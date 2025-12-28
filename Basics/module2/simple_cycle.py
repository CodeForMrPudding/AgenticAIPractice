import random
from typing import TypedDict
from langgraph.graph import StateGraph, END


class AgentState(TypedDict):
    number: int


def generator(state: AgentState):
    new_number = random.randint(1, 11)
    print(f"New Number: {new_number}")
    return {"number": new_number}


def validator(state: AgentState):
    number = state.get("number")
    if number % 2 == 0:
        return "even"
    else:
        return "odd"


workflow = StateGraph(AgentState)

workflow.add_node("generator", generator)

workflow.set_entry_point("generator")
workflow.add_conditional_edges("generator",
                               validator,
                               {
                                   "odd": "generator",
                                   "even": END
                               })

app = workflow.compile()
app.invoke({})
