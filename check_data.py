import json

# 检查语料库
print("检查语料库文件:")
with open('data/raw/medical_corpus.json', 'r', encoding='utf-8') as f:
    corpus = json.load(f)

print(f"1. 数据类型: {type(corpus)}")
print(f"2. 数据长度: {len(corpus) if isinstance(corpus, list) else '不是列表'}")

if isinstance(corpus, list) and len(corpus) > 0:
    first = corpus[0]
    print(f"3. 第一个元素类型: {type(first)}")
    print(f"4. 第一个元素的键: {list(first.keys())}")
    
    # 获取内容
    content = first.get('content', str(first))
    print(f"5. 内容长度: {len(content)} 字符")
    print(f"6. 是HTML吗? {'是' if content.strip().startswith('<') else '否'}")
    print(f"7. 内容预览: {content[:200]}...")

# 检查问题集
print("\n检查问题集文件:")
with open('data/raw/medical_questions.json', 'r', encoding='utf-8') as f:
    questions = json.load(f)

print(f"1. 问题数量: {len(questions)}")
if len(questions) > 0:
    first_q = questions[0]
    print(f"2. 问题字段: {list(first_q.keys())}")
    print(f"3. 示例问题: {first_q.get('question', '')}")
    print(f"4. 示例答案: {first_q.get('answer', '')[:100]}...")