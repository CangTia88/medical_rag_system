"""
医疗语料库处理器 - 处理medical.json的长文本
"""
import json
import re
from typing import List, Dict, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalCorpusProcessor:
    """医疗语料库处理器"""
    
    def __init__(self, min_chunk_size=100, max_chunk_size=500):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        # 医疗章节模式
        self.chapter_patterns = [
            r'第[一二三四五六七八九十]+章\s+',
            r'Chapter\s+\d+\s*',
            r'\d+\s+[A-Z][a-z]+',  # 如 "2 Testing for"
            r'[A-Z][a-z]+\s+[A-Z][a-z]+'  # 如 "Basal cell"
        ]
        
        # 医疗主题关键词
        self.medical_keywords = [
            'cancer', 'treatment', 'diagnosis', 'symptoms', 'risk factors',
            'therapy', 'surgery', 'medication', 'prevention'
        ]
    
    def load_medical_corpus(self, file_path: str) -> str:
        """
        加载医疗语料库
        
        Args:
            file_path: medical.json文件路径
            
        Returns:
            context文本内容
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            corpus_name = data.get('corpus_name', 'Unknown')
            context = data.get('context', '')
            
            logger.info(f"加载语料库: {corpus_name}")
            logger.info(f"文本长度: {len(context):,} 字符")
            
            return context
            
        except Exception as e:
            logger.error(f"加载语料库失败: {e}")
            return ""
    
    def split_by_chapters(self, text: str) -> List[str]:
        """
        按章节分割文本
        
        Args:
            text: 输入文本
            
        Returns:
            章节列表
        """
        # 尝试按数字+标题模式分割
        patterns = [
            r'(\d+\s+[A-Z][a-zA-Z\s]+(?:\n|$))',  # "2 Testing for"
            r'(Chapter\s+\d+\s*[A-Z][a-zA-Z\s]*(?:\n|$))',  # "Chapter 2 Testing"
            r'([A-Z][a-z]+\s+[A-Z][a-z]+\s+[A-Z][a-z]+(?:\n|$))',  # "Basal cell skin"
        ]
        
        for pattern in patterns:
            chapters = re.split(pattern, text)
            if len(chapters) > 1:
                # 合并标题和内容
                merged_chapters = []
                for i in range(0, len(chapters)-1, 2):
                    if i+1 < len(chapters):
                        merged = (chapters[i] + chapters[i+1]).strip()
                        if merged:
                            merged_chapters.append(merged)
                
                if len(merged_chapters) > 1:
                    logger.info(f"按模式分割出 {len(merged_chapters)} 个章节")
                    return merged_chapters
        
        # 如果无法按章节分割，按段落分割
        return self.split_by_paragraphs(text)
    
    def split_by_paragraphs(self, text: str) -> List[str]:
        """
        按段落分割文本
        
        Args:
            text: 输入文本
            
        Returns:
            段落列表
        """
        # 按双换行符分割
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        logger.info(f"按段落分割出 {len(paragraphs)} 个段落")
        return paragraphs
    
    def create_documents_from_chunks(self, chunks: List[str], source_file: str) -> List[Dict[str, Any]]:
        """
        从文本块创建文档
        
        Args:
            chunks: 文本块列表
            source_file: 源文件路径
            
        Returns:
            文档列表
        """
        documents = []
        
        for i, chunk in enumerate(chunks):
            if len(chunk) < self.min_chunk_size:
                continue
                
            # 提取标题（第一个句子或前50个字符）
            title = self.extract_title(chunk)
            
            # 提取关键词
            keywords = self.extract_keywords(chunk)
            
            # 创建文档
            doc = {
                "id": f"medical_doc_{i:04d}",
                "title": title,
                "content": chunk,
                "source": source_file,
                "topic": self.detect_topic(chunk),
                "char_count": len(chunk),
                "word_count": len(chunk.split()),
                "keywords": keywords,
                "is_english": self.is_english(chunk),
                "has_medical_content": self.has_medical_content(chunk)
            }
            
            documents.append(doc)
            
            if (i + 1) % 50 == 0:
                logger.info(f"已创建 {i + 1} 个文档")
        
        return documents
    
    def extract_title(self, text: str, max_length=50) -> str:
        """从文本提取标题"""
        # 取第一行或前max_length个字符
        lines = text.strip().split('\n')
        for line in lines:
            line = line.strip()
            if line and len(line) > 10:
                return line[:max_length]
        
        # 如果没有合适的行，取前max_length个字符
        return text[:max_length].strip()
    
    def extract_keywords(self, text: str, max_keywords=5) -> List[str]:
        """提取关键词"""
        # 简单实现：找出现频率高的医疗相关词汇
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        
        # 过滤常见词
        stop_words = {'this', 'that', 'with', 'from', 'have', 'what', 'when', 'where'}
        medical_words = [w for w in words if w not in stop_words]
        
        # 统计频率
        from collections import Counter
        word_counts = Counter(medical_words)
        
        # 返回最常见的几个词
        return [word for word, count in word_counts.most_common(max_keywords)]
    
    def detect_topic(self, text: str) -> str:
        """检测主题"""
        text_lower = text.lower()
        
        topics = {
            'cancer': ['cancer', 'carcinoma', 'tumor', 'oncology'],
            'skin': ['skin', 'dermatology', 'melanoma', 'basal cell'],
            'treatment': ['treatment', 'therapy', 'surgery', 'medication'],
            'diagnosis': ['diagnosis', 'testing', 'biopsy', 'imaging'],
            'symptoms': ['symptoms', 'signs', 'clinical'],
            'prevention': ['prevention', 'risk factors', 'screening']
        }
        
        for topic, keywords in topics.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return topic
        
        return 'general medical'
    
    def is_english(self, text: str) -> bool:
        """判断是否为英文"""
        if not text:
            return False
        english_chars = sum(1 for c in text if ord(c) < 128)
        return english_chars / len(text) > 0.8
    
    def has_medical_content(self, text: str) -> bool:
        """判断是否有医疗内容"""
        text_lower = text.lower()
        medical_terms = ['patient', 'doctor', 'treatment', 'diagnosis', 'symptom', 
                        'disease', 'clinical', 'medical', 'health', 'care']
        
        return any(term in text_lower for term in medical_terms)
    
    def process_corpus(self, input_path: str, output_dir: str = "data/processed") -> Dict[str, Any]:
        """
        处理整个语料库
        
        Args:
            input_path: 输入文件路径
            output_dir: 输出目录
            
        Returns:
            处理结果统计
        """
        print("=" * 60)
        print("医疗语料库处理")
        print("=" * 60)
        
        # 加载语料库
        print("1. 加载语料库...")
        context = self.load_medical_corpus(input_path)
        if not context:
            print("❌ 语料库加载失败")
            return {}
        
        print(f"   文本长度: {len(context):,} 字符")
        
        # 分割文本
        print("2. 分割文本...")
        chunks = self.split_by_chapters(context)
        if not chunks:
            chunks = self.split_by_paragraphs(context)
        
        print(f"   分割出 {len(chunks)} 个文本块")
        
        # 过滤太短的块
        filtered_chunks = [c for c in chunks if len(c) >= self.min_chunk_size]
        print(f"   过滤后: {len(filtered_chunks)} 个有效块")
        
        # 创建文档
        print("3. 创建文档...")
        documents = self.create_documents_from_chunks(filtered_chunks, input_path)
        
        print(f"   创建了 {len(documents)} 个文档")
        if documents:
            print(f"   示例文档标题: {documents[0]['title']}")
            print(f"   示例文档大小: {documents[0]['char_count']} 字符")
            print(f"   主题分布:")
            from collections import Counter
            topics = Counter([doc['topic'] for doc in documents])
            for topic, count in topics.most_common(5):
                print(f"     {topic}: {count} 个文档")
        
        # 保存结果
        print("4. 保存结果...")
        output_path = Path(output_dir) / "medical_corpus_processed"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存文档
        docs_file = output_path / "documents.json"
        with open(docs_file, 'w', encoding='utf-8') as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)
        
        print(f"   文档已保存到: {docs_file}")
        
        # 保存统计信息
        stats = {
            "total_documents": len(documents),
            "total_characters": sum(doc['char_count'] for doc in documents),
            "avg_chars_per_doc": sum(doc['char_count'] for doc in documents) / len(documents) if documents else 0,
            "topic_distribution": dict(Counter([doc['topic'] for doc in documents])),
            "source_file": input_path,
            "processing_date": "2024-01-01"
        }
        
        stats_file = output_path / "statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        print(f"   统计信息已保存到: {stats_file}")
        
        print("\n" + "=" * 60)
        print("处理完成！")
        print("=" * 60)
        
        return {
            "documents": documents,
            "statistics": stats,
            "output_dir": str(output_path)
        }

def main():
    """主函数"""
    processor = MedicalCorpusProcessor(min_chunk_size=50, max_chunk_size=1000)
    
    # 处理医疗语料库
    input_path = r"C:\Users\KangW\Desktop\GraphRAG-Benchmark-main\Datasets\Corpus\medical.json"
    result = processor.process_corpus(input_path)
    
    # 显示摘要
    if result:
        stats = result.get("statistics", {})
        print("\n处理摘要:")
        print(f"• 总文档数: {stats.get('total_documents', 0)}")
        print(f"• 总字符数: {stats.get('total_characters', 0):,}")
        print(f"• 平均每文档: {stats.get('avg_chars_per_doc', 0):.0f} 字符")
        
        print("• 主题分布:")
        for topic, count in stats.get('topic_distribution', {}).items():
            print(f"  {topic}: {count}")

if __name__ == "__main__":
    main()