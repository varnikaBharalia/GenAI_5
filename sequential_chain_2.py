#Steps :- topic from user  --> send this to llm with prompt that we need detailed report --> again from this detailed prompt we want that to send it to llm to get summary of this report --> finally give this summary to user



from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

prompt1 = PromptTemplate(
    template = 'Generate a detalied report about {topic}',
    input_variables= ['topic']     
)

prompt2 = PromptTemplate(
    template = 'Generate a 5 pointer summary of the following report: {report}',
    input_variables= ['report']     
)

parser = StrOutputParser()

chain = prompt1 | llm | parser | prompt2 | llm | parser

result = chain.invoke({'topic' : 'Unemployment in india'})
print(result)

chain.get_graph().print_ascii()