"""
医疗文本分割器 - 将大文档分割成适合RAG的小块
"""
import re
from typing import List, Dict, Any
import json
from pathlib import Path

class MedicalTextSplitter:
    """医疗文本分割器"""
    
    def __init__(self, chunk_size=300, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # 医疗文本分割模式
        self.split_patterns = [
            r'\.\s+',           # 句子结束
            r'\n\s*\n',         # 空行
            r'[!?]\s+',         # 感叹号/问号
            r';\s+',            # 分号
            r',\s+(?=[A-Z])',   # 逗号后跟大写（可能是新句子）
        ]
    
    def split_into_sentences(self, text: str) -> List[str]:
        """分割成句子"""
        # 简单的句子分割
        sentences = []
        current = []
        current_len = 0
        
        # 按标点分割
        parts = re.split(r'([.!?;]\s+)', text)
        
        for i in range(0, len(parts)-1, 2):
            if i+1 < len(parts):
                sentence = parts[i] + parts[i+1]
                if sentence.strip():
                    sentences.append(sentence.strip())
        
        return sentences
    
    def split_into_chunks(self, text: str, metadata: Dict = None) -> List[Dict[str, Any]]:
        """
        分割文本成块
        
        Args:
            text: 输入文本
            metadata: 元数据
            
        Returns:
            文本块列表
        """
        if not text:
            return []
        
        # 先分割成句子
        sentences = self.split_into_sentences(text)
        if not sentences:
            return []
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_id = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            # 如果当前块加上新句子超过块大小
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # 保存当前块
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    "id": f"chunk_{chunk_id}",
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                    "metadata": {
                        **(metadata or {}),
                        "sentence_start": i - len(current_chunk),
                        "sentence_end": i - 1,
                        "total_sentences": len(sentences)
                    }
                })
                chunk_id += 1
                
                # 保留重叠部分
                overlap_count = min(self.chunk_overlap // 20, len(current_chunk))  # 估计重叠句子数
                current_chunk = current_chunk[-overlap_count:] + [sentence]
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # 添加最后一块
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": chunk_text,
                "char_count": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "metadata": {
                    **(metadata or {}),
                    "sentence_start": len(sentences) - len(current_chunk),
                    "sentence_end": len(sentences) - 1,
                    "total_sentences": len(sentences)
                }
            })
        
        return chunks
    
    def split_documents(self, documents: List[Dict]) -> Dict[str, Any]:
        """
        分割文档集合
        
        Args:
            documents: 文档列表
            
        Returns:
            分块结果
        """
        all_chunks = []
        stats = {
            "total_original_docs": len(documents),
            "total_chunks": 0,
            "avg_chunk_size": 0,
            "chunks_per_doc": []
        }
        
        for doc_idx, doc in enumerate(documents):
            try:
                content = doc.get('content', '')
                if not content:
                    continue
                
                # 准备元数据
                metadata = {
                    "doc_id": doc.get('id', f'doc_{doc_idx}'),
                    "doc_title": doc.get('title', ''),
                    "topic": doc.get('topic', 'unknown'),
                    "source": doc.get('source', '')
                }
                
                # 分割文档
                chunks = self.split_into_chunks(content, metadata)
                
                # 为每个块添加文档信息
                for chunk_idx, chunk in enumerate(chunks):
                    chunk['metadata']['chunk_idx'] = chunk_idx
                    chunk['metadata']['total_chunks_in_doc'] = len(chunks)
                    chunk['id'] = f"{metadata['doc_id']}_chunk_{chunk_idx}"
                    
                    all_chunks.append(chunk)
                
                stats["total_chunks"] += len(chunks)
                stats["chunks_per_doc"].append(len(chunks))
                
                if (doc_idx + 1) % 10 == 0:
                    print(f"已处理 {doc_idx + 1}/{len(documents)} 个文档")
                    
            except Exception as e:
                print(f"处理文档 {doc_idx} 时出错: {e}")
                continue
        
        # 计算统计
        if all_chunks:
            total_chars = sum(chunk['char_count'] for chunk in all_chunks)
            stats["avg_chunk_size"] = total_chars / len(all_chunks)
            stats["max_chunk_size"] = max(chunk['char_count'] for chunk in all_chunks)
            stats["min_chunk_size"] = min(chunk['char_count'] for chunk in all_chunks)
        
        return {
            "chunks": all_chunks,
            "statistics": stats,
            "config": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap
            }
        }

def main():
    """主函数：分割医疗文档"""
    print("医疗文本分割器")
    print("=" * 50)
    
    # 加载之前处理的大文档
    input_file = "data/processed/medical_corpus_processed/documents.json"
    
    if not Path(input_file).exists():
        print(f"输入文件不存在: {input_file}")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    
    print(f"加载 {len(documents)} 个大文档")
    
    # 显示原始文档大小
    print("\n原始文档大小:")
    for i, doc in enumerate(documents[:3]):
        print(f"  文档{i}: {doc.get('title', '无标题')[:30]}... - {doc['char_count']:,}字符")
    
    # 初始化分割器
    splitter = MedicalTextSplitter(chunk_size=400, chunk_overlap=80)
    
    # 分割文档
    print("\n分割文档中...")
    result = splitter.split_documents(documents)
    
    chunks = result["chunks"]
    stats = result["statistics"]
    
    print(f"\n分割结果:")
    print(f"  原始文档数: {stats['total_original_docs']}")
    print(f"  生成块数: {stats['total_chunks']}")
    print(f"  平均每文档块数: {sum(stats['chunks_per_doc'])/len(stats['chunks_per_doc']):.1f}")
    print(f"  平均块大小: {stats['avg_chunk_size']:.0f} 字符")
    print(f"  最大块: {stats['max_chunk_size']} 字符")
    print(f"  最小块: {stats['min_chunk_size']} 字符")
    
    # 显示示例块
    if chunks:
        print(f"\n示例块 (前3个):")
        for i, chunk in enumerate(chunks[:3]):
            print(f"  {i+1}. ID: {chunk['id']}")
            print(f"     大小: {chunk['char_count']} 字符")
            print(f"     文本: {chunk['text'][:80]}...")
            print()
    
    # 保存结果
    output_dir = Path("data/processed/medical_chunks")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "medical_chunks.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"分块结果已保存到: {output_file}")
    
    # 也保存纯文本块（供后续处理）
    chunks_simple = []
    for chunk in chunks:
        chunks_simple.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"]
        })
    
    simple_file = output_dir / "chunks_simple.json"
    with open(simple_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_simple, f, ensure_ascii=False, indent=2)
    
    print(f"简化版块已保存到: {simple_file}")

if __name__ == "__main__":
    main()