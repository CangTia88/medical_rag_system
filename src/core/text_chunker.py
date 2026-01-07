"""
中文文本分块器 - 专门处理中文医疗文本
"""
import re
from typing import List, Dict, Any
from dataclasses import dataclass

@dataclass
class TextChunk:
    """文本块数据类"""
    id: str
    text: str
    metadata: Dict[str, Any]
    start_idx: int = 0
    end_idx: int = 0

class ChineseTextChunker:
    """中文文本分块器"""
    
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        """
        初始化分块器
        
        Args:
            chunk_size: 块大小（字符数）
            chunk_overlap: 块重叠大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # 中文句子分割模式
        self.sentence_pattern = re.compile(r'[。！？；\n]+')
        
        # 中文标点
        self.chinese_punctuation = '。！？；：，、（）"「」『』【】《》'
    
    def split_sentences(self, text: str) -> List[str]:
        """
        中文句子分割
        
        Args:
            text: 中文文本
            
        Returns:
            句子列表
        """
        if not text:
            return []
        
        # 使用中文标点分割句子
        parts = re.split(f'([{re.escape(self.chinese_punctuation)}])', text)
        
        sentences = []
        current_sentence = []
        
        for part in parts:
            if part in self.chinese_punctuation:
                if current_sentence:
                    current_sentence.append(part)
                    sentence = ''.join(current_sentence).strip()
                    if sentence:
                        sentences.append(sentence)
                    current_sentence = []
            else:
                current_sentence.append(part)
        
        # 处理最后一句
        if current_sentence:
            sentence = ''.join(current_sentence).strip()
            if sentence:
                sentences.append(sentence)
        
        return sentences
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[TextChunk]:
        """
        分块文本
        
        Args:
            text: 输入文本
            metadata: 元数据
            
        Returns:
            文本块列表
        """
        if not text:
            return []
        
        # 分割成句子
        sentences = self.split_sentences(text)
        if len(sentences) <= 1:
            # 如果只有一个句子，直接返回
            return [TextChunk(
                id="chunk_0",
                text=text,
                metadata=metadata or {},
                start_idx=0,
                end_idx=len(text)
            )]
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_id = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            # 如果当前块加上新句子超过块大小，并且当前块不为空
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # 保存当前块
                chunk_text = ''.join(current_chunk)
                chunks.append(TextChunk(
                    id=f"chunk_{chunk_id}",
                    text=chunk_text,
                    metadata={
                        **(metadata or {}),
                        "sentence_start": i - len(current_chunk),
                        "sentence_end": i - 1,
                        "total_sentences": len(sentences)
                    },
                    start_idx=len(''.join(sentences[:i-len(current_chunk)])),
                    end_idx=len(''.join(sentences[:i]))
                ))
                chunk_id += 1
                
                # 保留重叠部分
                overlap_sentences = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # 添加最后一块
        if current_chunk:
            chunk_text = ''.join(current_chunk)
            chunks.append(TextChunk(
                id=f"chunk_{chunk_id}",
                text=chunk_text,
                metadata={
                    **(metadata or {}),
                    "sentence_start": len(sentences) - len(current_chunk),
                    "sentence_end": len(sentences) - 1,
                    "total_sentences": len(sentences)
                },
                start_idx=len(''.join(sentences[:len(sentences)-len(current_chunk)])),
                end_idx=len(text)
            ))
        
        return chunks
    
    def chunk_documents(self, documents: List[Dict]) -> Dict[str, Any]:
        """
        批量分块文档
        
        Args:
            documents: 文档列表（包含clean_text字段）
            
        Returns:
            分块结果和统计信息
        """
        all_chunks = []
        stats = {
            "total_documents": len(documents),
            "total_chunks": 0,
            "chunks_per_doc": [],
            "avg_chunk_size": 0,
            "chunk_size_distribution": []
        }
        
        for doc_idx, doc in enumerate(documents):
            try:
                text = doc.get('clean_text', '')
                if not text:
                    continue
                
                # 准备元数据
                metadata = {
                    "doc_id": doc.get('id', f'doc_{doc_idx}'),
                    "doc_title": doc.get('title', ''),
                    "source": doc.get('source', 'unknown'),
                    "is_html": doc.get('is_html', False)
                }
                
                # 分块
                chunks = self.chunk_text(text, metadata)
                
                # 为每个块添加文档信息
                for chunk_idx, chunk in enumerate(chunks):
                    chunk.metadata['chunk_idx'] = chunk_idx
                    chunk.metadata['total_chunks_in_doc'] = len(chunks)
                    
                    all_chunks.append({
                        "id": f"{metadata['doc_id']}_chunk_{chunk_idx}",
                        "text": chunk.text,
                        "metadata": chunk.metadata,
                        "start_idx": chunk.start_idx,
                        "end_idx": chunk.end_idx,
                        "char_count": len(chunk.text)
                    })
                
                stats["total_chunks"] += len(chunks)
                stats["chunks_per_doc"].append(len(chunks))
                stats["chunk_size_distribution"].extend([len(c.text) for c in chunks])
                
                if (doc_idx + 1) % 10 == 0:
                    print(f"已处理 {doc_idx + 1}/{len(documents)} 个文档")
                    
            except Exception as e:
                print(f"处理文档 {doc_idx} 时出错: {e}")
                continue
        
        # 计算统计信息
        if stats["total_chunks"] > 0:
            stats["avg_chunk_size"] = sum(stats["chunk_size_distribution"]) / stats["total_chunks"]
            stats["max_chunk_size"] = max(stats["chunk_size_distribution"])
            stats["min_chunk_size"] = min(stats["chunk_size_distribution"])
        
        if stats["chunks_per_doc"]:
            stats["avg_chunks_per_doc"] = sum(stats["chunks_per_doc"]) / len(stats["chunks_per_doc"])
        
        result = {
            "chunks": all_chunks,
            "stats": stats,
            "config": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap
            }
        }
        
        return result

def test_chunker():
    """测试分块器"""
    print("中文文本分块器测试")
    print("=" * 50)
    
    import json
    
    # 加载处理后的文档
    try:
        with open('data/processed/html_processed/processed_docs.json', 'r', encoding='utf-8') as f:
            processed_docs = json.load(f)
        
        print(f"加载 {len(processed_docs)} 个处理后的文档")
        
        # 初始化分块器
        chunker = ChineseTextChunker(chunk_size=150, chunk_overlap=30)
        
        # 分块文档
        print("分块处理中...")
        result = chunker.chunk_documents(processed_docs)
        
        chunks = result["chunks"]
        stats = result["stats"]
        
        print(f"\n分块结果:")
        print(f"总文档数: {stats['total_documents']}")
        print(f"总块数: {stats['total_chunks']}")
        print(f"平均每文档块数: {stats.get('avg_chunks_per_doc', 0):.1f}")
        print(f"平均块大小: {stats.get('avg_chunk_size', 0):.1f} 字符")
        print(f"最大块: {stats.get('max_chunk_size', 0)} 字符")
        print(f"最小块: {stats.get('min_chunk_size', 0)} 字符")
        
        # 显示示例块
        if chunks:
            print(f"\n示例块 (前3个):")
            for i, chunk in enumerate(chunks[:3]):
                print(f"{i+1}. ID: {chunk['id']}")
                print(f"   大小: {chunk['char_count']} 字符")
                print(f"   文本: {chunk['text'][:80]}...")
                print()
        
        # 保存分块结果
        output_path = 'data/processed/chunks/text_chunks.json'
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"分块结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"测试错误: {e}")

if __name__ == "__main__":
    from pathlib import Path
    test_chunker()