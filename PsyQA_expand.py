import json
import os
import requests
from typing import Dict,Tuple
import re

api_key="<api_key>"
url = "<url>"  # API端点

# 生成孪生条目的提示词模板
twin_generation_prompt = """
你是一名心理咨询领域的专家。请根据给定的心理咨询问答对，生成一个内容相似但表达方式不同的孪生问答对。
问答对包括三部分：用户的问题内容、咨询师的回复策略、咨询师的专业回复
要求：
1. 保持原问题的核心心理问题和情感困扰不变。不能新增、删除或扭曲任何核心心理支持信息、策略和建议。
2. 用不同的表达方式、词汇和句式重新描述问题。你可以以下方式创造多样性：
    1. 词汇替换，使用同义词、近义词（如：“难过” -> “沮丧”、“烦恼”）。
    2. 句式调整：改变句子结构（如：主动改被动、长句拆分、短句合并）。
    3. 表达微调：调整连接词和过渡语，让行文更流畅。
3. 咨询师回复的策略和内容需要根据新的问题进行调整，但需要保留原始回复所运用的心理咨询策略及其逻辑顺序。
4. 确保生成的内容自然、流畅，符合真实的心理咨询场景。
5. 全部使用中文输出，全部使用中文输出，全部使用中文输出。

请以JSON格式返回结果：
{
  "input": "重新表述的心理咨询问题",
  "think": "对应的回复策略",
  "output": "对应的专业回复"
}
"""

def extract_thinking_and_response(output: str) -> Tuple[str, str]:
    """从output中提取思维链和回复部分"""
    # 使用正则表达式提取<think>标签内的内容
    think_pattern = r'<think>(.*?)</think>'
    match = re.search(think_pattern, output, re.DOTALL)
    
    if match:
        thinking_chain = match.group(1).strip()
        # 移除<think></think>部分，获取纯回复
        response = re.sub(think_pattern, '', output, flags=re.DOTALL).strip()
        return thinking_chain, response
    else:
        # 如果没有找到<think>标签，返回空思维链和原输出
        return "", output

def call_llm_for_twin_generation(original_input: str, original_think: str, original_output: str) -> Dict[str, str]:
    """调用LLM生成孪生条目"""
    question = f"""
    原始心理咨询问题：
    {original_input}
    原始回复策略：
    {original_think}
    原始专业回复：
    {original_output}
    """
    
    try:
        payload = {
            "model": "deepseek-v3.1",  
            "messages": [
                {"role": "system", "content": twin_generation_prompt}, 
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
        
        # 尝试解析JSON
        try:
            # 提取JSON部分
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                twin_data = json.loads(json_match.group())
                return twin_data
            else:
                print(f"无法提取JSON格式，原始回复: {text}")
                return {"input": "", "output": ""}
        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}, 原始回复: {text}")
            return {"input": "", "output": ""}
        
    except Exception as e:
        print(f"API调用出错: {e}")
        return {"input": "", "output": ""}

def process_dataset():
    """处理数据集并生成扩充版本"""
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
    n = 0
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                expanded_dataset = json.load(f)
            n = len(expanded_dataset)
            print(f"检测到已有输出文件，已完成 {n} 条，将从第 {n+1} 条开始继续处理")
        except Exception as e:
            print(f"读取输出文件失败（将从头开始处理）: {e}")
            expanded_dataset = []
            n = 0
    
    for i, item in enumerate(dataset[n:], start=n):
        print(f"\n正在处理第 {i+1}/{len(dataset)} 条记录...")
        print(f"原始input: {item['input'][:100]}...")  # 只显示前100个字符
        print(f"原始output: {item['output'][:100]}...")  # 只显示前100个字符

        # 添加原始条目
        expanded_dataset.append(item)
        
        # 生成孪生条目
        original_think, original_response = extract_thinking_and_response(item["output"])
        twin_data = call_llm_for_twin_generation(item["input"], original_think, original_response)

        if twin_data["input"] and twin_data["think"] and twin_data["output"]:
            # 创建孪生条目
            twin_item = {
                "instruction": item["instruction"],
                "input": twin_data["input"],
                "output": f"<think>\n{twin_data['think']}\n</think>\n{twin_data['output']}",
                "system": item.get("system", ""),
                "history": item.get("history", [])
            }
            
            expanded_dataset.append(twin_item)
            print(f"生成孪生条目成功")
            print(f"孪生input: {twin_data['input'][:100]}...")  # 只显示前100个字符
            print(f"孪生think: {twin_data['think'][:100]}...")  # 只显示前100个字符
            print(f"孪生output: {twin_data['output'][:100]}...")  # 只显示前100个字符
        else:
            print(f"生成孪生条目失败")
        
        # 每10条记录保存一次（防止程序中断丢失进度）
        if (i + 1) % 10 == 0:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(expanded_dataset, f, ensure_ascii=False, indent=2)
            print(f"已保存进度到: {output_file}")

    # 保存最终结果
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(expanded_dataset, f, ensure_ascii=False, indent=2)
        print(f"\n扩充完成！结果已保存到: {output_file}")
        print(f"原始条目: {len(dataset)} 条")
        print(f"扩充后条目: {len(expanded_dataset)} 条")
        print(f"新增条目: {len(expanded_dataset) - len(dataset)} 条")
    except Exception as e:
        print(f"保存文件失败: {e}")

if __name__ == "__main__":
    process_dataset()