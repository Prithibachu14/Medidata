# Step 1: Install dependencies
#!pip install transformers streamlit fastapi uvicorn nest-asyncio pyngrok --quiet

# Step 2: Import libraries
import nest_asyncio
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
from pyngrok import ngrok
import threading
import requests
import streamlit as st
import time

nest_asyncio.apply()

# Step 3: Load the IBM Granite model pipeline
print("Loading IBM Granite model... This might take a while.")
pipe = pipeline("text-generation", model="ibm-granite/granite-3.2-2b-instruct")
print("Model loaded!")

# Step 4: Define FastAPI app with an endpoint for generation
app = FastAPI()

class Message(BaseModel):
    role: str
    content: str

@app.post("/generate/")
async def generate_text(messages: list[Message]):
    # Convert list of Message to dicts
    input_messages = [{"role": m.role, "content": m.content} for m in messages]
    result = pipe(input_messages)
    return {"generated_text": result[0]['generated_text']}

# Step 5: Run FastAPI app in a background thread with ngrok
def run_api():
    uvicorn.run(app, host="0.0.0.0", port=8000)

# Open ngrok tunnel
public_url = ngrok.connect(8000)
print(f"FastAPI public URL: {public_url}")

threading.Thread(target=run_api, daemon=True).start()

# Wait a few seconds to make sure FastAPI is up
time.sleep(5)

# Step 6: Create Streamlit app in a string (to save as app.py)
streamlit_code = '''
import streamlit as st
import requests

st.title("Drug Interaction & Dosage NLP Assistant")

user_input = st.text_area("Enter drug-related text (e.g., medication names, dosages, etc.):")

if st.button("Analyze"):
    if not user_input.strip():
        st.warning("Please enter some text!")
    else:
        messages = [{"role": "user", "content": user_input}]
        # Replace this with your ngrok FastAPI URL
        api_url = "{api_url}/generate/"
        try:
            response = requests.post(api_url, json=messages)
            if response.status_code == 200:
                data = response.json()
                st.subheader("NLP Model Output:")
                st.write(data['generated_text'])
            else:
                st.error(f"API error: {response.status_code}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")
'''.format(api_url=public_url)

# Step 7: Save the Streamlit app to file
with open("app.py", "w") as f:
    f.write(streamlit_code)

print("Streamlit app saved as app.py")

# Step 8: Run Streamlit app in background
import subprocess

print("Starting Streamlit app...")

# Run Streamlit in background (will continue running)
subprocess.Popen(["streamlit", "run", "app.py"])

print("Streamlit app is running. Click on the URL printed below to open it:")
print(f"Streamlit URL via ngrok: {ngrok.connect(8501)}")