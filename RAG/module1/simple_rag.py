from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama  # Added ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Setup (Same as before)
loader = TextLoader("Part 1 - Pytorch Graph Architecture.md", encoding="utf-8")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split = splitter.split_documents(docs)
vector_db = InMemoryVectorStore.from_documents(
    documents=split,
    embedding=OllamaEmbeddings(model="nomic-embed-text")
)
retriever = vector_db.as_retriever()

# --- THE NEW PART (GENERATION) ---

# 2. The LLM
# You can swap this for ChatOpenAI if you prefer
llm = ChatOllama(model="llama3.1")

# 3. The Prompt
# We must explicitly tell the LLM: "Here is context, use it."
template = """Answer the question based ONLY on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)


# 4. The Chain (LCEL)
# RunnablePassthrough() simply passes the user's question to the "question" slot.
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])


chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
)

# 5. Invoke the Chain (Not the retriever)
result = chain.invoke("What is a tensor?")
print(result)
