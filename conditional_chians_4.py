# User will give us the feedback and we have to analiysise the sentiment of the aadmi . if the sentiment is pos then give reply accordingly . similar for the neg feedback 

# Feedback -> model -> pos -> model -> response
                # |_> neg  -> model -> response   ==> these two are in done if else type

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableBranch , RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel , Field 
from typing import Literal

load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment : Literal['positive' , 'negative'] = Field(description='Give the sentiment of the feedback.')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text  into positive and negavive \n : {feedback} \n {format_instructions}',
    input_variables=['feedback'],
    partial_variables={'format_instructions' :parser2.get_format_instructions }

)

classifier_chain = prompt1 | model | parser2

# print(classifier_chain.invoke({'feedback' : 'This is the terrible phone'}))

# result = classifier_chain.invoke({'feedback' : 'This is a bad phone'}).sentiment

# print(result)


prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n : {feedback} \n',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to thsi negative feedback \n : {feedback} \n',
    input_variables=['feedback']
)

brach_chain = RunnableBranch(
    # we send multiple tupples here in this
    # (condition , chain1) and defult chain --> like that 
    (lambda x : x.sentiment == 'positive' , prompt2 | model |parser),
    (lambda x : x.sentiment == 'negative' , prompt3 | model |parser),
    # lambda x: "Could not find sentiment"   
    RunnableLambda(lambda x: "Could not find sentiment")  
)

chain = classifier_chain | brach_chain
answer = chain.invoke({'feedback':'This is a nice phone'})
print(answer)