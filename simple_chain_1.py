#  Step-1 : Prompt from user
#  Step-2 : response from llm 
#  Step-3 : give output to user

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. model 
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

#2. Prompt creation 
prompt = PromptTemplate(
    template = "Generate 5 interesting facts about {topic}",
    input_variables= ['topic']
)

#3. Parser creation 
parser = StrOutputParser()

#4. Creation of chain (lcl :- ____)

chain = prompt | llm | parser
result = chain.invoke({'topic' : 'cricket'})
print(result)

# 5. WE CAN ALSO VISULATISE IUT CHAIN ALSO : -  functiion that we can use here is get_graph()

chain.get_graph().print_ascii()