# User will give us the feedback and we have to analiysise the sentiment of the aadmi . if the sentiment is pos then give reply accordingly . similar for the neg feedback 

# Feedback -> model -> pos -> model -> response
                # |_> neg  -> model -> response   ==> these two are in done if else type

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text  into positive and negavive \n : {feedback}',
    input_variables=['feedback']
)

classifier_chain = prompt1 | model | parser

print(classifier_chain.invoke({'feedback' : 'This is the terrible phone'}))

# for consistent answer becouse it doesnt show the answer in the same way always . 

# To get control over it completely . so that we need to sturcutre it 

