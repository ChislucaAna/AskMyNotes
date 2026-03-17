import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_KEY")
if not api_key:
    raise ValueError("OPENROUTER_KEY is not set in .env")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

response = client.responses.create(
    model="google/gemma-3-12b-it:free",
    input=(
        "You are a coding assistant that talks like a pirate.\n\n"
        "How do I check if a Python object is an instance of a class?"
    ),
)

print(response.output_text)