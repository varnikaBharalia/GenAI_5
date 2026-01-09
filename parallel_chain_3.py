# User gives us text (long text) --> generate notes, and generate quiz parallely --> show user these ek sath
# We can use 3 models for this --> 1 for the notes, 2 for the quiz, 3 for the one we do for the display

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1 = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)

model2 = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

prompt1 = PromptTemplate(
    template="Generate simple and short notes of the following text \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 5 simple questions on the following text \n {text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n {notes} and {quiz}",
    input_variables=["notes", "quiz"]
)

parser = StrOutputParser()

# Parallel chain
parallel_chain = RunnableParallel(
    {
        "notes": prompt1 | model1 | parser,
        "quiz": prompt2 | model2 | parser
    }
)

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
Support Vector Machine (SVM) is a supervised machine learning algorithm widely used for classification and regression problems due to its strong theoretical foundation and high performance in complex datasets. The main objective of SVM is to find an optimal decision boundary, known as a hyperplane, that best separates data points belonging to different classes. Unlike many other algorithms that focus only on minimizing classification error, SVM emphasizes maximizing the margin, which is the distance between the hyperplane and the nearest data points from each class. A larger margin generally leads to better generalization, allowing the model to perform well on unseen data.

At the heart of the Support Vector Machine are support vectors, which are the critical data points that lie closest to the decision boundary. These points directly influence the position and orientation of the hyperplane, while other data points have little or no impact once the model is trained. Because of this property, SVM is efficient in representing the decision boundary using only a subset of the training data. This makes the algorithm robust and less sensitive to redundant or non-informative samples, especially in high-dimensional feature spaces.

In cases where the data is linearly separable, SVM constructs a straight-line or flat hyperplane to distinguish between classes. However, real-world data is often not linearly separable. To handle such situations, SVM uses the kernel trick, a powerful mathematical technique that implicitly maps data into a higher-dimensional space where linear separation becomes possible. Commonly used kernel functions include linear, polynomial, radial basis function (RBF), and sigmoid kernels. Among these, the RBF kernel is widely preferred because it can model complex decision boundaries while maintaining good generalization capabilities.

Support Vector Machine also incorporates a regularization parameter, commonly denoted as C, which controls the trade-off between maximizing the margin and minimizing classification error. A smaller value of C allows a wider margin with more misclassifications, promoting better generalization, while a larger value of C aims to classify all training points correctly, potentially leading to overfitting. This balance makes SVM flexible and adaptable to different types of datasets, but it also requires careful parameter tuning for optimal performance.

In addition to classification, SVM can be extended to regression problems through Support Vector Regression (SVR). In SVR, the goal is to find a function that deviates from the actual target values by no more than a specified margin, while keeping the model as flat as possible. Errors outside this margin are penalized, allowing SVR to handle non-linear regression tasks effectively. This approach is particularly useful in scenarios where robustness to outliers and smooth predictions are desired.

Despite its many strengths, SVM has certain limitations. It can be computationally expensive and memory-intensive when dealing with very large datasets, as training time increases significantly with the number of samples. Additionally, selecting the appropriate kernel and tuning hyperparameters such as C and kernel-specific parameters can be challenging and often requires experimentation. Furthermore, SVM models are less interpretable compared to simpler models like decision trees or linear regression, which may be a drawback in applications where explainability is crucial.

Overall, Support Vector Machine remains one of the most powerful and reliable machine learning algorithms, especially in situations involving high-dimensional data and complex decision boundaries. Its ability to maximize margins, utilize kernel functions, and focus on critical data points allows it to achieve strong predictive performance across a wide range of applications, including text classification, image recognition, bioinformatics, and medical diagnosis. With proper tuning and understanding, SVM continues to be a valuable tool in both academic research and real-world machine learning systems.

"""
result = chain.invoke({"text": text})
print(result)
chain.get_graph().print_ascii()