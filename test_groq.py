
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

response = llm.invoke(
    "Hello! Explain what a multi-agent AI system is in 3 lines."
)

print("\nGroq API connection successful!")
print(response.content)
