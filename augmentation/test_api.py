from openai import OpenAI

# ===== 1. 填你的中转信息 =====
BASE_URL = "https://sg.uiuiapi.com/v1"   # 或 http://twob.pp.ua/v1
API_KEY = "sk-A3koDX7SZXtfqLaZ956pmEGBghYIcCBWJBkhpfkjBr8HO0Lx"                     # 换成你的 Key

# ===== 2. 初始化客户端 =====
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

# ===== 3. 发送一个最普通的对话 =====
response = client.chat.completions.create(
    model="gpt-3.5-turbo",   # 先用最稳的模型测试
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, can you hear me?"}
    ],
    temperature=0.7,
    stream=False
)

# ===== 4. 打印结果 =====
print(response.choices[0].message.content)
