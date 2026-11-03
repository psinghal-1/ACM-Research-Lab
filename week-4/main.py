import os
from pathlib import Path
from dotenv import load_dotenv
from openrouter import OpenRouter

env_path = Path(__file__).resolve().parent.parent / ".env" 
load_dotenv(env_path)
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("API key not found. Check your .env file.")
with OpenRouter(api_key=api_key) as client:
    res = client.chat.send(
        model="qwen/qwen3.6-35b-a3b",
        messages=[
            {
                "role": "user",
                "content": "Will AI ever replace software engineers?"
            }
        ],
    )
    print("Qwen")
    print(res.choices[0].message.content)

with OpenRouter(api_key=api_key) as client:
    res2 = client.chat.send(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "user", "content": "Will AI ever replace software engineers?"
            }
        ],
    )
    print("GPT-4o mini")
    print(res2.choices[0].message.content)