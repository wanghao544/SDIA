"""
UIUI API 连接测试脚本
用于测试 UIUI API 是否能正常调用
"""

import requests
import os
import json
import sys

# 设置输出编码为 UTF-8（解决 Windows 终端编码问题）
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ================== 配置 ==================
# UIUI API 配置
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://sg.uiuiapi.com/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "sk-YtaNUx163XfVOiTZYbKbWD5OTl3n9L1G9EyjBy5qPJJGtuPr")

# 代理配置（如果需要）
PROXY = {
    "http": "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897",
}

# 构建 API URL
def build_api_url(base_url):
    """根据 BASE_URL 构建完整的 API URL"""
    base_url = base_url.rstrip('/')
    
    if '/chat/completions' in base_url:
        return base_url
    
    if base_url.endswith('/v1'):
        return f"{base_url}/chat/completions"
    
    return f"{base_url}/v1/chat/completions"

API_URL = build_api_url(BASE_URL)

# ================== 测试函数 ==================
def test_uiuiapi():
    """测试 UIUI API 连接"""
    print("=" * 60)
    print("UIUI API 连接测试")
    print("=" * 60)
    
    print(f"\n配置信息:")
    print(f"  BASE_URL: {BASE_URL}")
    print(f"  API URL: {API_URL}")
    print(f"  API Key: {API_KEY[:15]}...{API_KEY[-8:] if len(API_KEY) > 23 else '***'} (长度: {len(API_KEY)})")
    
    # 检查 API Key 格式
    if not API_KEY.startswith('sk-'):
        print(f"  [警告] API Key 应该以 'sk-' 开头")
    if len(API_KEY) < 20:
        print(f"  [警告] API Key 长度过短，可能不完整")
    
    if PROXY:
        print(f"  代理: {PROXY}")
    else:
        print(f"  代理: 未使用")
    
    # 准备请求数据
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": "deepseek-chat",  # 使用 DeepSeek 模型
        "messages": [
            {
                "role": "system",
                "content": "你是一个有帮助的助手。"
            },
            {
                "role": "user",
                "content": "你好！请用一句话介绍你自己。"
            }
        ]
    }
    
    print(f"\n请求数据:")
    print(f"  模型: {data['model']}")
    print(f"  消息数量: {len(data['messages'])}")
    
    # 发送请求
    print(f"\n正在发送请求...")
    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=data,
            proxies=PROXY,
            timeout=30
        )
        
        print(f"响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n[成功] API 调用成功！")
            print(f"\n响应内容:")
            print("-" * 60)
            
            if 'choices' in result and len(result['choices']) > 0:
                message = result['choices'][0]['message']['content']
                print(f"助手回复: {message}")
            
            if 'usage' in result:
                usage = result['usage']
                print(f"\n使用情况:")
                print(f"  提示词 tokens: {usage.get('prompt_tokens', 0)}")
                print(f"  完成 tokens: {usage.get('completion_tokens', 0)}")
                print(f"  总计 tokens: {usage.get('total_tokens', 0)}")
            
            print("-" * 60)
            return True
            
        else:
            print(f"\n[失败] API 调用失败")
            print(f"HTTP 状态码: {response.status_code}")
            
            # 尝试解析错误响应
            try:
                error_data = response.json()
                print(f"错误详情: {json.dumps(error_data, ensure_ascii=False, indent=2)}")
            except:
                print(f"错误信息: {response.text[:500]}")
            
            if response.status_code == 401:
                print("\n[401 错误] API Key 认证失败")
                print("可能的原因:")
                print("  1. API Key 无效或已过期")
                print("  2. API Key 格式不正确（应该以 sk- 开头）")
                print("  3. API Key 没有权限访问该模型")
                print("  4. 请检查 UIUI API 账户状态和余额")
                print("  5. 确认使用的是 UIUI API 的 API Key，不是 OpenAI 的")
            elif response.status_code == 429:
                print("\n[429 错误] 请求频率过高")
                print("可能的原因:")
                print("  1. 请求频率过高，请稍后重试")
                print("  2. 账户余额不足")
            elif response.status_code == 404:
                print("\n[404 错误] API URL 不正确")
                print("可能的原因:")
                print("  1. API URL 不正确")
                print("  2. 请检查 BASE_URL 配置")
                print("  3. 确认使用的是正确的 UIUI API 地址")
            
            return False
            
    except requests.exceptions.ProxyError as e:
        print(f"\n[错误] 代理连接失败: {e}")
        print("\n请检查:")
        print("  1. Clash Verge 是否正在运行")
        print("  2. 代理端口是否为 7897")
        return False
        
    except requests.exceptions.ConnectionError as e:
        print(f"\n[错误] 连接失败: {e}")
        print("\n请检查:")
        print("  1. 网络连接是否正常")
        print("  2. BASE_URL 是否正确")
        print("  3. 是否需要使用代理")
        return False
        
    except requests.exceptions.Timeout:
        print(f"\n[错误] 请求超时")
        print("请稍后重试或检查网络连接")
        return False
        
    except Exception as e:
        print(f"\n[错误] 发生错误: {e}")
        import traceback
        print(f"详细错误: {traceback.format_exc()}")
        return False


# ================== 主程序 ==================
if __name__ == "__main__":
    success = test_uiuiapi()
    
    print("\n" + "=" * 60)
    if success:
        print("测试完成: [成功]")
        print("\n提示: UIUI API 连接正常，可以在主脚本中使用")
    else:
        print("测试完成: [失败]")
        print("\n提示: 请检查配置后重试")
        print("\n常见问题排查:")
        print("  1. 确认 API Key 是 UIUI API 的，不是 OpenAI 的")
        print("  2. 检查 API Key 是否有效（登录 UIUI API 网站查看）")
        print("  3. 确认账户有足够余额")
        print("  4. 尝试使用 UIUI API 副站: https://api1.uiuiapi.com/v1")
    print("=" * 60)

