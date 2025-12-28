from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from typing import List
import networkx as nx
from langchain_text_splitters import RecursiveCharacterTextSplitter

model = ChatOllama(model="llama3.1")


class Edge(BaseModel):
    source: str = Field(description="The starting entity(Subject).")
    relation: str = Field(description="The relationship between the subject and target.")
    target: str = Field(description="The target entity(Object).")


class KnowledgeGraph(BaseModel):
    edges: List[Edge]


def format_doc(document):
    return "\n\n".join([doc.page_content for doc in document])


loader = TextLoader("World War II Era.md", encoding="utf-8")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(separators=[r"(?<=\.)"], is_separator_regex=True,
                                          chunk_size=1, chunk_overlap=0)
split = splitter.split_documents(docs)
formatted_splits = [format_doc([doc]) for doc in split]
prompt = ChatPromptTemplate.from_messages([("user", "Respond with relations in the following "
                                                    "format: source which is the starting entity or subject,"
                                                    "relation or the relationship between the subject and the final "
                                                    "target, and finally the target from the following context: "
                                                    "{context}")])

edge_chain = prompt | model.with_structured_output(KnowledgeGraph)

relations = []
for doc in formatted_splits:
    response = edge_chain.invoke({"context": doc})
    relations += response.edges


print(relations)

graph = nx.DiGraph()

for node in relations:
    if not node:
        continue
    graph.add_edge(node.source, node.target, label=node.relation)

print(graph.number_of_nodes())
print(graph.number_of_edges())
