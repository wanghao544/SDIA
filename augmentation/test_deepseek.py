"""
简单的 DeepSeek API 测试脚本
用于快速测试 DeepSeek 是否能正常调用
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
# DeepSeek API 配置（使用环境变量或默认值）
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-dd8f6e42ab2c4dfb81823469b569fdba")

# 如果没有配置 API Key，尝试使用 OPENAI_API_KEY（兼容性）
if not API_KEY:
    API_KEY = os.environ.get("OPENAI_API_KEY", "")

# 代理配置（如果需要）
PROXY = {
    "http": "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897",
} if os.environ.get("USE_PROXY", "").lower() == "true" else None

# ================== 测试函数 ==================
def test_deepseek():
    """测试 DeepSeek API 连接"""
    print("=" * 60)
    print("DeepSeek API 连接测试")
    print("=" * 60)
    
    # 检查 API Key
    if not API_KEY:
        print("\n[错误] 未找到 API Key")
        print("请设置环境变量:")
        print("  set DEEPSEEK_API_KEY=your_api_key")
        print("或者")
        print("  set OPENAI_API_KEY=your_api_key")
        return False
    
    print(f"\n配置信息:")
    print(f"  BASE_URL: {BASE_URL}")
    print(f"  API Key: {API_KEY[:15]}...{API_KEY[-8:] if len(API_KEY) > 23 else '***'}")
    print(f"  代理: {'已启用' if PROXY else '未使用'}")
    
    # 准备请求
    api_url = f"{BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    data = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "user",
                "content": "你好，请回复'测试成功'来确认连接正常。"
            }
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    print(f"\n正在发送测试请求...")
    print(f"  模型: {data['model']}")
    print(f"  请求内容: {data['messages'][0]['content']}")
    
    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=data,
            proxies=PROXY,
            timeout=30
        )
        
        print(f"\n响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n[✓] 测试成功！")
            print("-" * 60)
            
            if 'choices' in result and len(result['choices']) > 0:
                message = result['choices'][0]['message']['content']
                print(f"DeepSeek 回复: {message}")
            
            if 'usage' in result:
                usage = result['usage']
                print(f"\nToken 使用情况:")
                print(f"  提示词: {usage.get('prompt_tokens', 0)}")
                print(f"  完成: {usage.get('completion_tokens', 0)}")
                print(f"  总计: {usage.get('total_tokens', 0)}")
            
            print("-" * 60)
            return True
        else:
            print(f"\n[✗] 测试失败")
            print(f"HTTP 状态码: {response.status_code}")
            
            try:
                error_data = response.json()
                error_msg = error_data.get('error', {}).get('message', '未知错误')
                print(f"错误信息: {error_msg}")
            except:
                print(f"响应内容: {response.text[:200]}")
            
            return False
            
    except requests.exceptions.ProxyError as e:
        print(f"\n[✗] 代理连接失败: {e}")
        print("提示: 请检查代理设置或设置 USE_PROXY=false")
        return False
        
    except requests.exceptions.ConnectionError as e:
        print(f"\n[✗] 连接失败: {e}")
        print("提示: 请检查网络连接和 BASE_URL 配置")
        return False
        
    except requests.exceptions.Timeout:
        print(f"\n[✗] 请求超时")
        return False
        
    except Exception as e:
        print(f"\n[✗] 发生错误: {e}")
        import traceback
        print(f"详细错误:\n{traceback.format_exc()}")
        return False


# ================== 主程序 ==================
if __name__ == "__main__":
    success = test_deepseek()
    
    print("\n" + "=" * 60)
    if success:
        print("测试结果: [成功] DeepSeek API 可用 ✓")
    else:
        print("测试结果: [失败] 请检查配置后重试")
        print("\n常见问题:")
        print("  1. 确认 API Key 是否正确")
        print("  2. 检查 BASE_URL 是否正确（默认: https://api.deepseek.com/v1）")
        print("  3. 确认账户有足够余额")
        print("  4. 如需使用代理，设置 USE_PROXY=true")
    print("=" * 60)

