"""
基于原作者代码的文本增强脚本（支持 OpenAI API 和 UIUI API）
将每个句子重述为 1 个不同版本，保留情感词、网络用语和语气
支持多线程并行处理，同时保持输出顺序不变

支持的 API 服务：
1. OpenAI 官方 API: https://api.openai.com
2. UIUI API 主站（支持多种格式）:
   - https://sg.uiuiapi.com
   - https://sg.uiuiapi.com/v1
   - https://sg.uiuiapi.com/v1/chat/completions
3. UIUI API 副站（支持多种格式）:
   - https://api1.uiuiapi.com
   - https://api1.uiuiapi.com/v1
   - https://api1.uiuiapi.com/v1/chat/completions

配置方法：
- 方法1: 修改代码中的 BASE_URL 变量（第 37 行）
- 方法2: 设置环境变量: set OPENAI_BASE_URL=https://sg.uiuiapi.com/v1
- 方法3: 设置环境变量: set OPENAI_BASE_URL=https://sg.uiuiapi.com（代码会自动添加 /v1/chat/completions）

注意：代码会自动处理不同的 BASE_URL 格式，无需手动添加 /v1 或 /chat/completions
"""

import numpy as np
import pandas as pd
import requests
import re
import time
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ================== 配置 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

# OpenAI GPT API 配置
# 优先从环境变量读取 API Key（更安全），如果没有则使用下面的默认值
API_KEY = os.environ.get("OPENAI_API_KEY", "sk-vRZd2jkXu4t6KMKdRni01Z00VLTzF89aSVj5oPaeqL2m5zdb")

# API 基础地址配置（支持 UIUI API 或其他兼容 OpenAI 的 API 服务）
# 根据 UIUI API 文档，支持以下格式：
# - https://sg.uiuiapi.com
# - https://sg.uiuiapi.com/v1
# - https://sg.uiuiapi.com/v1/chat/completions
# 选项1: 使用 OpenAI 官方 API
# BASE_URL = "https://api.openai.com"
# 选项2: 使用 UIUI API 主站（推荐）
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://sg.uiuiapi.com/v1")
# 选项3: 使用 UIUI API 副站（如果主站不可用，可以切换）
# BASE_URL = "https://api1.uiuiapi.com/v1"

# 构建完整的 API URL（自动处理不同的 BASE_URL 格式）
def build_api_url(base_url):
    """根据 BASE_URL 构建完整的 API URL"""
    base_url = base_url.rstrip('/')  # 移除末尾的斜杠
    
    # 如果已经包含 /chat/completions，直接返回
    if '/chat/completions' in base_url:
        return base_url
    
    # 如果包含 /v1，直接添加 /chat/completions
    if base_url.endswith('/v1'):
        return f"{base_url}/chat/completions"
    
    # 如果只是域名，添加 /v1/chat/completions
    return f"{base_url}/v1/chat/completions"

API_URL = build_api_url(BASE_URL)
MODEL_NAME = "gpt-4o-mini"  # 或 "gpt-4o", "gpt-3.5-turbo"

# 代理配置（如果需要通过代理访问 OpenAI API）
# 方式1: 直接设置代理（已根据 Clash Verge 配置设置为 7897 端口）
PROXY = {
    "http": "http://127.0.0.1:7897",   # HTTP 代理地址（Clash Verge 端口）
    "https": "http://127.0.0.1:7897",  # HTTPS 代理地址（Clash Verge 端口）
}
# 方式2: 从环境变量读取（如果设置了 HTTP_PROXY 或 HTTPS_PROXY 环境变量）
# 如果上面的 PROXY 已设置，环境变量将被忽略

# 尝试从环境变量读取代理设置
if not PROXY:
    http_proxy = os.environ.get('HTTP_PROXY') or os.environ.get('http_proxy')
    https_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    if http_proxy or https_proxy:
        PROXY = {
            "http": http_proxy or https_proxy,
            "https": https_proxy or http_proxy,
        }
        print(f"检测到环境变量代理设置: {PROXY}")

# 输入输出路径（请根据实际情况修改）
INPUT_CSV = os.path.join(BASE_DIR, "D:/work_vqa/data/csv/test_csv/test_clean.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "D:/work_vqa/data/csv8_txt_baseline/test/test_aug.csv")

# 并行线程数（OpenAI GPT API 有速率限制，建议值：10-20）
# 可根据网络和 API 响应情况调整
NUM_WORKERS = 20


def get_chat_completion(text):
    """
    调用 OpenAI GPT API 进行文本重述（使用新的 Prompt，保留情感词）
    """
    url = API_URL
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    # 新的 Prompt（保留情感词、网络用语、语气）
    system_prompt = """You are a STRICT rephraser for meme text augmentation.

GOAL: Rephrase the sentence ONLY by changing sentence structure or word order, 
while preserving emotion, slang, sarcasm tone, and offensiveness.

EXAMPLE:
Input: "I will find you and I will thank you lol"
Good: "I'll find you and thank you lol" ✅
Bad: "I will locate you and express my gratitude" ❌

STEP 1) CLEAN:
- Remove URLs (http://, https://, www., and anything that looks like a link)
- Remove usernames/handles (e.g., @name, u/name)
Do NOT remove any other content.

STEP 2) REPHRASE (PRESERVE ALL WORDS):
- Do NOT replace any content word with synonyms or more formal words.
- Keep ALL emotion words EXACTLY as they appear (e.g., love, hate, thank, fail, 
  stupid, amazing, racist, etc.).
- Keep ALL internet slang EXACTLY as they appear (e.g., lol, lmao, haha, wtf, 
  rofl, emojis).
- Keep profanity/offensive words EXACTLY as they appear.
- Keep the original tone (sarcastic/angry/funny). Do NOT formalize.

ALLOWED changes:
- Reorder words/clauses.
- Move slang tokens (lol/haha) to different positions.
- Change punctuation/casing.
- Use contractions ONLY if they do not change meaning (e.g., "I will" -> "I'll").

FORBIDDEN:
- Any synonym / paraphrase / softening (e.g., "thank" -> "express my gratitude", 
  "fail" -> "unsuccessful", "racist" -> "racially prejudiced")
- Deleting emotion/slang/offensive tokens
- Adding new content words not present in the cleaned input

SELF-CHECK:
- Ensure every important emotion/slang/offensive token from the cleaned input 
  still appears exactly.
- If you cannot follow all rules, output the cleaned original sentence unchanged.

OUTPUT: Return 1 rephrased sentence. It must preserve all emotion words, slang, and tone. Return ONLY the sentence, no explanations."""

    data = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"Rephrase this sentence into 1 form: {text.lower()}"
            }
        ],
        "temperature": 0.7
    }

    try:
        # 使用代理（如果已配置）
        response = requests.post(url, headers=headers, json=data, timeout=30, proxies=PROXY)
        if response.status_code == 200:
            return response.json()
        else:
            # 返回详细的错误信息用于调试
            error_detail = response.text[:500] if response.text else "无响应内容"
            if response.status_code == 401:
                return {
                    "error": f"HTTP 401 - API Key 认证失败",
                    "detail": "API Key 无效、已过期或没有权限。请检查:",
                    "suggestions": [
                        "1. 确认 API Key 是否正确（以 sk- 开头）",
                        "2. 检查 API Key 是否已过期",
                        "3. 确认 API Key 是否有权限访问 gpt-4o-mini 模型",
                        "4. 在 OpenAI 官网检查 API Key 状态和余额",
                        "5. 建议使用环境变量设置 API Key: set OPENAI_API_KEY=你的密钥"
                    ],
                    "response_text": error_detail
                }
            elif response.status_code == 429:
                return {
                    "error": f"HTTP 429 - 请求频率过高",
                    "detail": "API 调用频率超限，请稍后重试或降低并发数",
                    "response_text": error_detail
                }
            else:
                return {
                    "error": f"HTTP {response.status_code}",
                    "detail": error_detail
                }
    except Exception as e:
        return {"error": str(e)}


def extract_bullet_points(text):
    """
    提取带数字编号的句子
    """
    bullet_points = re.findall(r'\d+\.\s*(.+)', text)
    return bullet_points


def extract_lines(input_string):
    """
    提取非空行
    """
    lines_list = input_string.split("\n")
    return [item.strip() for item in lines_list if item.strip()]


def test_proxy_connection(proxy_config):
    """
    测试代理连接是否可用
    """
    if not proxy_config:
        return True, "未使用代理"
    
    try:
        # 尝试通过代理访问一个简单的网站来测试代理连接
        test_url = "http://www.google.com"
        response = requests.get(test_url, proxies=proxy_config, timeout=5)
        return True, "代理连接成功"
    except requests.exceptions.ProxyError as e:
        return False, f"代理连接失败: 无法连接到代理服务器。请确保 Clash 正在运行且 HTTP 代理端口为 7890"
    except requests.exceptions.ConnectTimeout:
        return False, f"代理连接超时: 代理服务器无响应。请检查 Clash 是否正常运行"
    except Exception as e:
        # 如果连接失败但不一定是代理问题（可能是网络问题），也返回成功
        # 因为至少代理服务器是可达的
        if "proxy" in str(e).lower() or "10061" in str(e) or "积极拒绝" in str(e):
            return False, f"代理连接失败: {str(e)}。请检查 Clash 是否正在运行"
        return True, "代理服务器可达（但测试网站可能无法访问）"


def process_single_row(i, row, text_col):
    """
    处理单行数据（用于多线程）
    返回: (原始索引, 是否成功, 结果数据列表, 消息)
    """
    sent = str(row[text_col])

    # 跳过空值
    if pd.isna(row[text_col]) or sent.lower() == 'nan' or not sent.strip():
        return (i, False, None, "空文本")

    # 调用 API 进行文本重述
    result = get_chat_completion(sent)

    if result and 'error' not in result:
        try:
            res = result['choices'][0]['message']['content']

            # 尝试提取重述句子（只提取第一条）
            rephrased_sentences = extract_bullet_points(res)

            if len(rephrased_sentences) == 0:
                rephrased_sentences = extract_lines(res)

            if len(rephrased_sentences) >= 1:
                # 只使用第一条重述句子
                rephr_sent = rephrased_sentences[0].strip()

                # 准备结果数据
                # 使用原始的image_name
                original_image_name = str(row['image_name'])

                result_rows = [[
                    i,  # 全局索引（等于原始索引，因为只有1条）
                    i,  # 原始索引
                    original_image_name,  # 使用原始image_name
                    sent,  # 原始文本
                    rephr_sent,  # 重述文本（只有1条）
                    row.get('humour', ''),
                    row.get('sarcasm', ''),
                    row.get('offensive', ''),
                    row.get('motivational', ''),
                    row.get('overall_sentiment', ''),
                    original_image_name  # augmented_image_name（与image_name相同）
                ]]
                return (i, True, result_rows, "成功")
            else:
                return (i, False, None, "无法提取重述文本")
        except Exception as e:
            return (i, False, None, f"解析错误: {e}")
    else:
        error_msg = result.get('error', '未知错误') if result else "API 返回为空"
        return (i, False, None, f"API 调用失败: {error_msg}")


# ================== 主程序 ==================
if __name__ == "__main__":
    # 读取数据
    print(f"读取数据: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, encoding='utf-8-sig')
    print(f"总数据量: {len(df)} 条")

    # 确定文本列名（优先使用 text_cleaned，否则使用 text_corrected）
    if 'text_cleaned' in df.columns:
        text_col = 'text_cleaned'
    elif 'text_corrected' in df.columns:
        text_col = 'text_corrected'
    else:
        raise ValueError("CSV 文件中找不到 text_cleaned 或 text_corrected 列")

    print(f"使用文本列: {text_col}")
    print(f"并行线程数: {NUM_WORKERS}")

    # 如果使用代理，先测试代理连接
    if PROXY:
        print(f"\n测试代理连接...")
        print(f"代理配置: {PROXY}")
        proxy_ok, proxy_msg = test_proxy_connection(PROXY)
        if not proxy_ok:
            print(f"✗ {proxy_msg}")
            print("\n代理连接失败，请检查:")
            print("  1. Clash Verge 是否正在运行？")
            print("  2. Clash Verge 的 HTTP 代理端口是否为 7897？")
            print("  3. Clash Verge 设置中是否开启了 HTTP 代理？")
            print("  4. 防火墙是否阻止了连接？")
            print("\n解决方法:")
            print("  - 打开 Clash Verge 客户端，确保它正在运行")
            print("  - 在 Clash Verge 设置中确认 HTTP 代理端口为 7897")
            print("  - 如果端口不同，请修改代码中的 PROXY 配置")
            exit(1)
        else:
            print(f"✓ {proxy_msg}")
    
    # 测试 API 连接
    print(f"\n测试 API 连接...")
    print(f"API 服务: {BASE_URL}")
    print(f"使用模型: {MODEL_NAME}")
    print(f"API URL: {API_URL}")
    if not PROXY:
        print("未使用代理（如需代理，请设置 PROXY 变量或环境变量 HTTP_PROXY/HTTPS_PROXY）")
    test_result = get_chat_completion("test")
    if test_result and 'error' not in test_result:
        print("✓ API 连接成功")
    else:
        error_msg = test_result.get('error', '未知错误') if test_result else "API 返回为空"
        print(f"✗ API 连接失败: {error_msg}")
        
        # 显示详细的错误信息
        if isinstance(test_result, dict) and "detail" in test_result:
            print(f"\n详细错误: {test_result.get('detail', '')}")
            if "suggestions" in test_result:
                print("\n建议:")
                for suggestion in test_result["suggestions"]:
                    print(f"  {suggestion}")
            if "response_text" in test_result and test_result["response_text"]:
                print(f"\nAPI 响应详情: {test_result['response_text'][:300]}")
        
        print("\n请检查以下事项:")
        if PROXY and ("proxy" in error_msg.lower() or "10061" in error_msg or "积极拒绝" in error_msg):
            print("  ⚠️  代理连接问题（最常见）:")
            print("     1. Clash Verge 是否正在运行？")
            print("     2. Clash Verge 的 HTTP 代理端口是否为 7897？")
            print("     3. Clash Verge 设置中是否开启了 HTTP 代理？")
            print("     4. 如果 Clash Verge 使用其他端口，请修改代码中的 PROXY 配置")
        
        # HTTP 401 特殊处理
        if "401" in error_msg or "API Key" in error_msg:
            print("  ⚠️  API Key 认证失败（HTTP 401）:")
            print("     1. 检查 API Key 是否正确（当前使用的 Key 以 sk- 开头）")
            print("     2. 访问 https://platform.openai.com/api-keys 检查 API Key 状态")
            print("     3. 确认 API Key 是否有足够的余额")
            print("     4. 检查 API Key 是否被禁用或过期")
            print("     5. 建议使用环境变量设置新的 API Key:")
            print("        PowerShell: $env:OPENAI_API_KEY='你的新密钥'")
            print("        CMD: set OPENAI_API_KEY=你的新密钥")
        
        print("  1. API Key 是否正确")
        print("  2. 网络连接是否正常")
        print("  3. 代理服务器是否正常工作")
        if not PROXY:
            print("  4. 是否需要配置代理（在中国大陆访问 OpenAI API 通常需要代理）")
            print("     代理配置方法:")
            print("     - 方法1: 在代码中设置 PROXY 变量（取消注释并填写代理地址）")
            print("     - 方法2: 设置环境变量 HTTP_PROXY 或 HTTPS_PROXY")
            print("       例如: set HTTP_PROXY=http://127.0.0.1:7897")
            print("       或在 PowerShell: $env:HTTP_PROXY='http://127.0.0.1:7897'")
        exit(1)

    # 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # 写入 CSV 表头
    column_names = ['i', 'orig_ind', 'image_name', 'original_text', 'rephrased_text',
                   'humour', 'sarcasm', 'offensive', 'motivational', 'overall_sentiment', 'augmented_image_name']

    with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(column_names)

    # 使用字典存储结果，key 为原始索引，value 为结果数据
    results_dict = {}
    not_done = []
    error_details = {}  # 存储详细错误信息

    print(f"开始并行处理...")

    # 使用多线程并行处理
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # 提交所有任务
        futures = {executor.submit(process_single_row, i, row, text_col): i
                   for i, row in df.iterrows()}

        # 使用 tqdm 显示进度条
        for future in tqdm(as_completed(futures), total=len(futures), desc="处理进度"):
            idx = futures[future]
            try:
                i, success, result_rows, msg = future.result()

                if success and result_rows:
                    results_dict[i] = result_rows
                else:
                    not_done.append(i)
                    error_details[i] = msg
                    # 每10个失败打印一次，避免输出过多
                    if len(not_done) <= 10 or len(not_done) % 10 == 0:
                        print(f"\n[失败] 索引 {i}: {msg}")
            except Exception as e:
                not_done.append(idx)
                error_details[idx] = f"异常: {e}"
                print(f"\n[异常] 索引 {idx}: {e}")

    # 按原始索引顺序写入结果（保证输出顺序不变）
    print(f"\n按顺序写入结果...")
    with open(OUTPUT_CSV, mode='a', newline='', encoding='utf-8-sig') as csv_file:
        writer = csv.writer(csv_file)
        for i in sorted(results_dict.keys()):
            for row in results_dict[i]:
                writer.writerow(row)

    print(f"\n处理完成!")
    total = len(results_dict) + len(not_done)
    success_count = len(results_dict)
    fail_count = len(not_done)
    error_rate = (fail_count / total * 100) if total > 0 else 0

    print(f"成功: {success_count} 条")
    print(f"失败: {fail_count} 条")
    print(f"错误率: {error_rate:.2f}%")

    if not_done:
        print(f"\n失败的索引 (前20个): {sorted(not_done)[:20]}{'...' if len(not_done) > 20 else ''}")
        # 统计错误类型
        error_types = {}
        for idx in sorted(not_done)[:20]:
            if idx in error_details:
                error_msg = error_details[idx]
                error_type = error_msg.split(':')[0] if ':' in error_msg else error_msg
                error_types[error_type] = error_types.get(error_type, 0) + 1
        if error_types:
            print(f"\n错误类型统计:")
            for err_type, count in error_types.items():
                print(f"  {err_type}: {count} 次")

    print(f"\n输出文件: {OUTPUT_CSV}")

    # 如果全部失败，给出提示
    if success_count == 0 and total > 0:
        print(f"\n⚠️  警告: 所有请求都失败了！")
        print(f"请检查:")
        print(f"  1. API Key 是否正确")
        print(f"  2. 网络连接是否正常")
        print(f"  3. OpenAI GPT API 服务是否可用")
        if error_details:
            print(f"\n示例错误信息: {list(error_details.values())[0]}")
