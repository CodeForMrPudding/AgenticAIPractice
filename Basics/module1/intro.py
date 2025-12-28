from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful assistant that will explain the user input by "
                                                      "translating {topic} into the persona of {style}."),
                                           ("user", "{input}")])
parser = StrOutputParser()

chain = prompt | model | parser

result_phd = chain.invoke({
    "topic": "English",
    "style": "PhD researcher",
    "input": "Riemann sequence"
})
result_kid = chain.invoke({
    "topic": "English",
    "style": "5 year old",
    "input": "Riemann sequence"
})

print(result_phd)
print(result_kid)
