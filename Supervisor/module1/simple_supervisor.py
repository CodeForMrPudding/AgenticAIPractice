from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langgraph.constants import END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, MessagesState
from langchain_openai import ChatOpenAI
from typing import Literal
from langchain_core.pydantic_v1 import BaseModel, Field

model = ChatOpenAI(model="gpt-4o")


class Route(BaseModel):
    next: Literal["Multiply_Agent", "Poem_Agent", "FINISH"]
    instructions: str = Field(description="The specific instruction for the worker.")


class CompleteState(MessagesState):
    next: str
    instructions: HumanMessage


supervisor_system_prompt = ("You are a supervisor tasked with managing a conversation between the "
                            "following workers: [Multiply_Agent, Poem_Agent]. "
                            "Given the following user request, respond with the next worker to act and its "
                            "instructions."
                            "Each worker will perform a task and respond with their results and status. "
                            "Once one worker is done, respond with the next worker to act and its "
                            "instructions."
                            "Repeat the same process until all work required is completed and only then respond with "
                            "FINISH.")
supervisor_prompt = ChatPromptTemplate([("system", supervisor_system_prompt),
                                        MessagesPlaceholder(variable_name="messages")])
supervisor_chain = supervisor_prompt | model.with_structured_output(Route)


def supervisor(state: CompleteState):
    response = supervisor_chain.invoke(state)
    instruct = HumanMessage(content=response.instructions, name="Supervisor")
    return {"next": response.next, "instructions": instruct}


@tool
def multiply(a: int, b: int) -> int:
    return a * b


tools = [multiply]
mult_model = model.bind_tools(tools)


def mult_agent(state: CompleteState):
    response = mult_model.invoke(state["messages"] + [state["instructions"]])
    return {"messages": [response]}


mult_workflow = StateGraph(CompleteState)

mult_workflow.add_node("mult_agent", mult_agent)
mult_workflow.add_node("tools", ToolNode(tools))

mult_workflow.set_entry_point("mult_agent")
mult_workflow.add_conditional_edges("mult_agent", tools_condition)
mult_workflow.add_edge("tools", "mult_agent")

mult_app = mult_workflow.compile()


def invoke_mult_workflow(state: CompleteState):
    response = mult_app.invoke(state)
    return {"messages": [response["messages"][-1]]}


def poet_agent(state: CompleteState):
    role = SystemMessage(content="You are a poet that writes poems based on the Supervisor's instructions.")
    response = model.invoke([role] + state["messages"] + [state["instructions"]])
    return {"messages": [response]}


full_workflow = StateGraph(CompleteState)

full_workflow.add_node("supervisor", supervisor)
full_workflow.add_node("multiply", invoke_mult_workflow)
full_workflow.add_node("poet", poet_agent)

full_workflow.set_entry_point("supervisor")
full_workflow.add_conditional_edges("supervisor",
                                    lambda x: x["next"],
                                    {
                                        "Multiply_Agent": "multiply",
                                        "Poem_Agent": "poet",
                                        "FINISH": END
                                    })
full_workflow.add_edge("multiply", "supervisor")
full_workflow.add_edge("poet", "supervisor")

app = full_workflow.compile()
app.invoke({"messages": [("user", "What is 3 times 6 and write a poem about fire.")]})
