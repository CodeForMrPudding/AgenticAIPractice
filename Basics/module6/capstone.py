from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.constants import END
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, MessagesState

model = ChatOpenAI(model="gpt-4o-mini")

memory = MemorySaver()


class CriticState(MessagesState):
    draft: str
    critique: str
    iterations: int


def write_essay(state: CriticState):
    if state["iterations"] != 0:
        role = SystemMessage(content="You are an essay generator that generates essays based on the critic's critique.")
        response = model.invoke([role] + state["messages"])
        return {"messages": [response], "draft": response.content, "iterations": state["iterations"] + 1}
    else:
        response = model.invoke(state["messages"])
        return {"messages": [response], "draft": response.content, "iterations": state["iterations"] + 1}


def critic(state: CriticState):
    if state["iterations"] > 1:
        curr_critique = HumanMessage(content="Perfect.", name="critic")
        return {"messages": [curr_critique], "critique": "Perfect."}
    else:
        curr_critique = HumanMessage(content="Too short. Add more detail.", name="critic")
        return {"messages": [curr_critique], "critique": "Too short. Add more detail."}


def router(state: CriticState):
    if state["iterations"] > 1:
        final_draft = state["draft"]
        total_iterations = state["iterations"]
        print(f"Final draft: {final_draft}, Total iterations: {total_iterations}")
        return END
    return "write_essay"


if __name__ == "__main__":
    workflow = StateGraph(CriticState)

    workflow.add_node("write_essay", write_essay)
    workflow.add_node("critic", critic)

    workflow.set_entry_point("write_essay")
    workflow.add_edge("write_essay", "critic")
    workflow.add_conditional_edges("critic",
                                   router)

    app = workflow.compile(checkpointer=memory)
    app.invoke({"messages": [("user", "Generate an essay on \"Why is Python great.\"")], "iterations": 0})



