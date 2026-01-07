"""
自适应数据处理器 - 处理不同格式的医疗数据
"""
import json
from pathlib import Path
from typing import Dict, List, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalDataProcessor:
    """医疗数据处理器，支持多种格式"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        
    def process_corpus(self) -> List[Dict[str, Any]]:
        """
        处理语料库，转换为统一格式
        
        Returns:
            标准化的文档列表
        """
        corpus_path = self.raw_dir / "medical_corpus.json"
        
        with open(corpus_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"原始数据类型: {type(data)}")
        print(f"原始数据键: {list(data.keys())[:5] if isinstance(data, dict) else '不是字典'}")
        
        # 根据数据类型处理
        if isinstance(data, dict):
            # 情况1: 字典的字典 {doc_id: {content: ...}}
            return self._process_dict_corpus(data)
        elif isinstance(data, list):
            # 情况2: 直接是列表 [{content: ...}]
            return self._process_list_corpus(data)
        else:
            logger.error(f"未知的数据类型: {type(data)}")
            return []
    
    def _process_dict_corpus(self, data: Dict) -> List[Dict[str, Any]]:
        """处理字典格式的语料库"""
        documents = []
        
        # 检查字典值类型
        first_value = list(data.values())[0]
        print(f"字典值类型: {type(first_value)}")
        
        if isinstance(first_value, dict):
            # 格式: {doc_id: {content: ...}}
            for doc_id, doc_content in data.items():
                # 创建标准化文档
                standardized_doc = {
                    "id": doc_id,
                    "content": doc_content.get("content", str(doc_content)),
                    "title": doc_content.get("title", f"文档_{doc_id}"),
                    "source": doc_content.get("source", "unknown")
                }
                documents.append(standardized_doc)
        else:
            # 格式: {doc_id: "content text"}
            for doc_id, content in data.items():
                standardized_doc = {
                    "id": doc_id,
                    "content": str(content),
                    "title": f"文档_{doc_id}",
                    "source": "unknown"
                }
                documents.append(standardized_doc)
        
        print(f"从字典转换出 {len(documents)} 个文档")
        return documents
    
    def _process_list_corpus(self, data: List) -> List[Dict[str, Any]]:
        """处理列表格式的语料库"""
        documents = []
        
        for i, item in enumerate(data):
            if isinstance(item, dict):
                doc = {
                    "id": item.get("id", f"doc_{i}"),
                    "content": item.get("content", str(item)),
                    "title": item.get("title", f"文档_{i}"),
                    "source": item.get("source", "unknown")
                }
            else:
                doc = {
                    "id": f"doc_{i}",
                    "content": str(item),
                    "title": f"文档_{i}",
                    "source": "unknown"
                }
            documents.append(doc)
        
        print(f"从列表转换出 {len(documents)} 个文档")
        return documents
    
    def process_questions(self) -> List[Dict[str, Any]]:
        """处理问题集"""
        questions_path = self.raw_dir / "medical_questions.json"
        
        with open(questions_path, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        
        print(f"问题集类型: {type(questions)}")
        print(f"问题数量: {len(questions)}")
        
        # 检查是否需要翻译（如果是英文）
        english_questions = [q for q in questions[:10] if self._is_english(q.get('question', ''))]
        if english_questions:
            print(f"检测到英文问题（前10个中有{len(english_questions)}个英文）")
            print("提示：你的实验要求中文问题，可能需要翻译或使用中文数据")
        
        return questions
    
    def _is_english(self, text: str) -> bool:
        """简单判断是否为英文"""
        if not text:
            return False
        # 简单检查：如果大部分字符是ASCII，认为是英文
        english_chars = sum(1 for c in text if ord(c) < 128)
        return english_chars / len(text) > 0.8
    
    def create_chinese_sample(self, num_docs=5, num_questions=10):
        """创建中文样本数据（用于实验展示）"""
        chinese_docs = [
            {
                "id": f"chinese_doc_{i}",
                "title": f"中文医疗文档_{i}",
                "content": f"""
                <html>
                <body>
                <h1>糖尿病诊疗指南</h1>
                <p>糖尿病是一种慢性疾病，主要特征是血糖水平持续升高。</p>
                <h2>症状</h2>
                <ul>
                    <li>多饮、多尿</li>
                    <li>体重下降</li>
                    <li>视力模糊</li>
                </ul>
                <h2>治疗</h2>
                <p>治疗方法包括药物治疗、饮食控制和运动。</p>
                </body>
                </html>
                """,
                "source": "中文模拟数据"
            } for i in range(num_docs)
        ]
        
        chinese_questions = [
            {
                "id": f"chinese_q_{i}",
                "question": ["糖尿病的症状有哪些？", "如何预防高血压？", "心脏病的危险因素有哪些？"][i % 3],
                "answer": "请参考相关医疗文档获取详细信息。",
                "source": "中文模拟问题"
            } for i in range(num_questions)
        ]
        
        # 保存中文样本
        output_dir = self.data_dir / "processed" / "chinese"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / "chinese_corpus.json", 'w', encoding='utf-8') as f:
            json.dump(chinese_docs, f, ensure_ascii=False, indent=2)
        
        with open(output_dir / "chinese_questions.json", 'w', encoding='utf-8') as f:
            json.dump(chinese_questions, f, ensure_ascii=False, indent=2)
        
        print(f"中文样本数据已保存到: {output_dir}")
        return chinese_docs, chinese_questions
    
    def analyze_data(self):
        """分析数据并生成报告"""
        print("=" * 60)
        print("医疗数据分析报告")
        print("=" * 60)
        
        # 处理语料库
        print("\n1. 语料库分析:")
        corpus = self.process_corpus()
        print(f"   标准化文档数: {len(corpus)}")
        if corpus:
            first_doc = corpus[0]
            content = first_doc.get('content', '')
            print(f"   文档格式: {'HTML' if content.strip().startswith('<') else '纯文本'}")
            print(f"   内容预览: {content[:150]}...")
        
        # 处理问题集
        print("\n2. 问题集分析:")
        questions = self.process_questions()
        print(f"   问题总数: {len(questions)}")
        if questions:
            print(f"   示例问题: {questions[0].get('question', '')}")
            print(f"   语言: {'英文' if self._is_english(questions[0].get('question', '')) else '中文'}")
        
        # 创建中文样本
        print("\n3. 创建中文样本数据:")
        chinese_docs, chinese_questions = self.create_chinese_sample()
        print(f"   中文文档: {len(chinese_docs)} 个")
        print(f"   中文问题: {len(chinese_questions)} 个")
        
        print("\n" + "=" * 60)
        print("分析完成")
        print("=" * 60)
        
        return {
            "original_corpus": corpus,
            "original_questions": questions,
            "chinese_corpus": chinese_docs,
            "chinese_questions": chinese_questions
        }

def main():
    processor = MedicalDataProcessor()
    processor.analyze_data()

if __name__ == "__main__":
    main()