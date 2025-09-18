from openai import OpenAI
import json
import os
import requests
from typing import Dict, List, Any

api_key="<api_key>"
url = "<url>"  # API端点

# 提示词模板 - 您可以根据需要修改
product_prompt = """
你是一名顶尖的心理咨询专家和AI训练师。你的任务是根据给定的心理咨询问答对，生成回答的推理过程。

原始的心理咨询回答包含用尖括号括起来的策略标注，共有7种策略，定义如下：
1.  **重述 (Restatement)**: 转述或反映求助者的陈述，以示理解和共情。
2.  **解释 (Interpretation)**: 为潜在问题、模式或动机提供心理学视角的洞察和解释。
3.  **指导 (Direct Guidance)**: 提供具体、可行的建议、方法或行动计划。
4.  **自我表露 (Self-disclosure)**: 在合适且有益的情况下，分享咨询师相关的个人经历或想法（需匿名化处理）。
5.  **认可与安慰 (A&R)**: 提供情感验证、积极鼓励或给予信心。
6.  **信息 (Information)**: 提供基于心理学的事实、理论或资源（如书籍、概念）。
7.  **其他 (Others)**: 不属于以上任何一类（如寒暄、管理性对话）。

给定一个心理咨询的问题和你专业的回复，请生成你在给出这个回复时的分析链条。
可以包含以下内容：
1. 对用户的核心问题和情绪进行简要总结。
2. 你选择使用什么策略，给用户回复什么。只需要概括而简略地描述回复内容。
例如：我应该通过认可与安慰，通过共情语言快速建立信任关系，缓解用户的孤立感，让用户感受到被理解和支持。

请**全部使用中文输出**，**不要包含任何英文内容**，**不要包含任何英文内容**，**不要包含任何英文内容**。
请直接以纯文本输出详细的分析过程。不要包含任何markdown格式和序号
"""

# 新的统一指令 - 您可以根据需要修改
new_instruction = """
你是一名富有同情心和专业素养的心理咨询师，拥有心理学博士学位。
用户输入是其在匿名论坛上发布的寻求心理帮助的帖子。请你首先分析用户的核心问题与情绪，规划需要使用的支持策略，
然后生成一个温暖、专业、详尽的长篇回复来帮助用户。

请你在回复中综合运用多种支持策略，包括：
- 重述：转述或反映求助者的陈述，以示理解。
- 解释：为潜在问题提供心理学视角的洞察和解释。
- 指导：提供具体、可行的建议或行动计划。
- 自我表露：在适当时机分享相关的个人经历或想法（需匿名化）。
- 认可与安慰：提供情感验证、鼓励和支持。
- 信息：提供有益的心理健康事实或资源。

请你生成纯粹自然、流畅的咨询师回复。
"""

def remove_angle_brackets(text: str) -> str:
    """移除文本中所有的尖括号标记"""
    import re
    # 移除 <标记> 格式的内容
    cleaned_text = re.sub(r'<[^>]*>', '', text)
    return cleaned_text.strip()

def call_llm_for_thinking_chain(input_text: str, output_text: str) -> str:
    """调用LLM生成思维链"""
    question = f"""
    心理咨询问题：
    {input_text} 
    专业回复：
    {output_text} 
    """
    try:
        payload = {
            "model": "deepseek-v3.1",  
            "messages": [
                {"role": "system", "content": product_prompt}, 
                {"role": "user", "content": question},  
            ],
        }
        headers = {
            "Accept": "application/json",
            "Authorization": api_key,  
            "User-Agent": "DMXAPI/1.0.0",
            "Content-Type": "application/json",
        }

        # 发送请求
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        content = json.loads(response.text)
        text = content['choices'][0]['message']['content']
        return text
        
    except Exception as e:
        print(f"API调用出错: {e}")
        return ""

def process_dataset():
    """处理数据集"""
    # 输入文件路径
    input_file = "<input_file_path>"
    # 输出文件路径
    output_file = "<output_file_path>"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"输入文件不存在: {input_file}")
        return
    
    # 读取原数据集
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"成功加载数据集，共 {len(dataset)} 条记录")
    except Exception as e:
        print(f"读取数据集失败: {e}")
        return
    
    # 处理每条记录
    expanded_dataset = []
    
    for i, item in enumerate(dataset):
        print(f"\n正在处理第 {i+1}/{len(dataset)} 条记录...")
        print(f"\ninput:\n{item['input']}")  
        print(f"output:\n{item['output']}")  

        # 获取思维链
        thinking_chain = call_llm_for_thinking_chain(item["input"], item["output"])
        print(f"CoT: \n{thinking_chain}")
        
        # 创建新的记录
        new_item = {
            "instruction": new_instruction,
            "input": item["input"],
            "output": f"<think>\n{thinking_chain}\n</think>\n\n{remove_angle_brackets(item['output'])}",
            "system": item.get("system", ""),
            "history": item.get("history", [])
        }
        
        expanded_dataset.append(new_item)
        
        # 每10条记录保存一次（防止程序中断丢失进度）
        if (i + 1) % 10 == 0:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(expanded_dataset, f, ensure_ascii=False, indent=2)
            print(f"保存到: {output_file}")

    # 保存最终结果
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(expanded_dataset, f, ensure_ascii=False, indent=2)
        print(f"扩充完成！结果已保存到: {output_file}")
        print(f"共处理 {len(expanded_dataset)} 条记录")
    except Exception as e:
        print(f"保存文件失败: {e}")

if __name__ == "__main__":
    process_dataset()
