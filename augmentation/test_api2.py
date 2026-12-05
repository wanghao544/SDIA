from openai import OpenAI

api_key = "sk-A3koDX7SZXtfqLaZ956pmEGBghYIcCBWJBkhpfkjBr8HO0Lx"
api_base = "https://sg.uiuiapi.com/v1"
client = OpenAI(api_key=api_key, base_url=api_base)

completion = client.chat.completions.create(
  model="gpt-4o",
  stream=True,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ]
)

for chunk in completion:
  print(chunk.choices[0].delta)