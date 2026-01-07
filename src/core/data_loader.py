"""
数据加载模块 - 加载和验证医疗数据集
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Any
from loguru import logger
import pandas as pd

class MedicalDataLoader:
    """医疗数据加载器"""
    
    def __init__(self, data_dir: str = "data"):
        """
        初始化数据加载器
        
        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # 确保目录存在
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # 文件路径
        self.corpus_path = self.raw_dir / "medical_corpus.json"
        self.questions_path = self.raw_dir / "medical_questions.json"
        
        logger.info(f"数据加载器初始化完成，目录: {self.data_dir}")
    
    def load_corpus(self) -> List[Dict[str, Any]]:
        """
        加载医疗语料库
        
        Returns:
            医疗文档列表
        """
        if not self.corpus_path.exists():
            logger.error(f"语料库文件不存在: {self.corpus_path}")
            return []
        
        try:
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                corpus = json.load(f)
            
            logger.info(f"加载语料库成功: {len(corpus)} 个文档")
            
            # 验证数据格式
            self._validate_corpus_format(corpus)
            
            return corpus
            
        except Exception as e:
            logger.error(f"加载语料库失败: {e}")
            return []
    
    def load_questions(self) -> List[Dict[str, Any]]:
        """
        加载医疗问题集
        
        Returns:
            医疗问题列表
        """
        if not self.questions_path.exists():
            logger.error(f"问题集文件不存在: {self.questions_path}")
            return []
        
        try:
            with open(self.questions_path, 'r', encoding='utf-8') as f:
                questions = json.load(f)
            
            logger.info(f"加载问题集成功: {len(questions)} 个问题")
            
            # 验证数据格式
            self._validate_questions_format(questions)
            
            return questions
            
        except Exception as e:
            logger.error(f"加载问题集失败: {e}")
            return []
    
    def _validate_corpus_format(self, corpus: List[Dict]) -> bool:
        """验证语料库格式"""
        if not corpus:
            logger.warning("语料库为空")
            return False
        
        required_keys = ['id', 'content']
        first_doc = corpus[0]
        
        missing_keys = [key for key in required_keys if key not in first_doc]
        if missing_keys:
            logger.warning(f"语料库可能缺少字段: {missing_keys}")
            logger.info(f"实际字段: {list(first_doc.keys())}")
        
        # 检查内容类型
        if 'content' in first_doc:
            content = first_doc['content']
            is_html = isinstance(content, str) and content.strip().startswith('<')
            logger.info(f"内容格式: {'HTML' if is_html else '纯文本'}")
        
        return True
    
    def _validate_questions_format(self, questions: List[Dict]) -> bool:
        """验证问题集格式"""
        if not questions:
            logger.warning("问题集为空")
            return False
        
        first_question = questions[0]
        logger.info(f"问题字段: {list(first_question.keys())}")
        
        # 检查是否有答案字段
        has_answer = 'answer' in first_question or 'answers' in first_question
        logger.info(f"包含答案: {'是' if has_answer else '否'}")
        
        return True
    
    def get_corpus_stats(self) -> Dict[str, Any]:
        """获取语料库统计信息"""
        corpus = self.load_corpus()
        if not corpus:
            return {}
        
        stats = {
            "total_documents": len(corpus),
            "sample_document": {
                "id": corpus[0].get('id', 'unknown'),
                "title": corpus[0].get('title', '无标题'),
                "content_length": len(str(corpus[0].get('content', ''))),
                "fields": list(corpus[0].keys())
            }
        }
        
        # 计算内容长度统计
        content_lengths = [len(str(doc.get('content', ''))) for doc in corpus]
        if content_lengths:
            stats.update({
                "avg_content_length": sum(content_lengths) / len(content_lengths),
                "max_content_length": max(content_lengths),
                "min_content_length": min(content_lengths),
                "total_characters": sum(content_lengths)
            })
        
        return stats
    
    def get_questions_stats(self) -> Dict[str, Any]:
        """获取问题集统计信息"""
        questions = self.load_questions()
        if not questions:
            return {}
        
        stats = {
            "total_questions": len(questions),
            "sample_question": {
                "id": questions[0].get('id', 'unknown'),
                "question": questions[0].get('question', '')[:100] + "...",
                "fields": list(questions[0].keys())
            }
        }
        
        # 计算问题长度统计
        question_lengths = [len(str(q.get('question', ''))) for q in questions]
        if question_lengths:
            stats.update({
                "avg_question_length": sum(question_lengths) / len(question_lengths),
                "max_question_length": max(question_lengths),
                "min_question_length": min(question_lengths)
            })
        
        return stats
    
    def save_sample(self, sample_size: int = 10) -> str:
        """
        保存样本数据用于测试
        
        Args:
            sample_size: 样本大小
            
        Returns:
            样本文件路径
        """
        corpus = self.load_corpus()[:sample_size]
        questions = self.load_questions()[:sample_size]
        
        sample_data = {
            "corpus": corpus,
            "questions": questions,
            "metadata": {
                "corpus_sample_size": len(corpus),
                "questions_sample_size": len(questions),
                "total_corpus": len(self.load_corpus()),
                "total_questions": len(self.load_questions())
            }
        }
        
        sample_path = self.processed_dir / f"sample_{sample_size}.json"
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        
        logger.success(f"样本数据已保存: {sample_path}")
        return str(sample_path)

def test_data_loader():
    """测试数据加载器"""
    print("=" * 60)
    print("医疗数据加载器测试")
    print("=" * 60)
    
    loader = MedicalDataLoader()
    
    print("\n1. 加载语料库...")
    corpus = loader.load_corpus()
    print(f"   加载文档数: {len(corpus)}")
    
    if corpus:
        print(f"   第一个文档ID: {corpus[0].get('id', 'unknown')}")
        content_preview = str(corpus[0].get('content', ''))[:150]
        print(f"   内容预览: {content_preview}...")
    
    print("\n2. 加载问题集...")
    questions = loader.load_questions()
    print(f"   加载问题数: {len(questions)}")
    
    if questions:
        print(f"   第一个问题: {questions[0].get('question', '')}")
    
    print("\n3. 统计信息:")
    corpus_stats = loader.get_corpus_stats()
    if corpus_stats:
        print(f"   语料库: {corpus_stats.get('total_documents', 0)} 个文档")
        print(f"   总字符数: {corpus_stats.get('total_characters', 0):,}")
    
    questions_stats = loader.get_questions_stats()
    if questions_stats:
        print(f"   问题集: {questions_stats.get('total_questions', 0)} 个问题")
    
    print("\n4. 保存样本数据...")
    sample_path = loader.save_sample(5)
    print(f"   样本保存到: {sample_path}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    test_data_loader()