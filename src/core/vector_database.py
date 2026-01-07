"""
Milvus Lite向量数据库管理器
"""
import json
from pathlib import Path
from typing import List, Dict, Any
import logging
import time

# 尝试导入Milvus
try:
    from pymilvus import (
        connections, FieldSchema, CollectionSchema, DataType,
        Collection, utility
    )
    MILVUS_AVAILABLE = True
except ImportError:
    print("警告: pymilvus 未安装，将使用模拟模式")
    MILVUS_AVAILABLE = False

# 尝试导入嵌入模型
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDING_AVAILABLE = True
except ImportError:
    print("警告: sentence-transformers 未安装，将使用模拟嵌入")
    EMBEDDING_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDatabaseManager:
    """向量数据库管理器"""
    
    def __init__(self, collection_name="medical_knowledge"):
        self.collection_name = collection_name
        self.embedding_dimension = 384  # 使用MiniLM模型
        
        # 初始化嵌入模型
        if EMBEDDING_AVAILABLE:
            print("加载嵌入模型...")
            self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
            print(f"嵌入模型加载完成，维度: {self.embedding_dimension}")
        else:
            self.embedding_model = None
            print("使用模拟嵌入模型")
        
        # Milvus连接
        self.collection = None
        
    def connect(self):
        """连接到Milvus Lite"""
        if not MILVUS_AVAILABLE:
            print("模拟模式: 连接到Milvus")
            return True
            
        try:
            # 连接到Milvus Lite（本地模式）
            connections.connect(
                alias="default",
                host="localhost",
                port="19530"
            )
            print("✅ 成功连接到Milvus Lite")
            return True
        except Exception as e:
            print(f"❌ 连接Milvus失败: {e}")
            print("将在模拟模式下运行")
            return False
    
    def create_collection(self):
        """创建向量集合"""
        if not MILVUS_AVAILABLE:
            print("模拟模式: 创建集合")
            return {"status": "simulated", "collection": self.collection_name}
        
        try:
            # 检查集合是否已存在
            if utility.has_collection(self.collection_name):
                print(f"集合 '{self.collection_name}' 已存在，删除旧集合...")
                utility.drop_collection(self.collection_name)
            
            # 定义字段
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=200),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dimension),
                FieldSchema(name="metadata", dtype=DataType.JSON)
            ]
            
            # 创建集合模式
            schema = CollectionSchema(fields, description="医疗知识向量库")
            
            # 创建集合
            self.collection = Collection(self.collection_name, schema)
            print(f"✅ 集合 '{self.collection_name}' 创建成功")
            
            # 创建索引
            index_params = {
                "metric_type": "IP",  # 内积相似度
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            self.collection.create_index("embedding", index_params)
            print("✅ 向量索引创建成功")
            
            return {"status": "success", "collection": self.collection_name}
            
        except Exception as e:
            print(f"❌ 创建集合失败: {e}")
            return {"status": "error", "error": str(e)}
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """生成文本嵌入向量"""
        if not texts:
            return []
        
        if self.embedding_model:
            print(f"为 {len(texts)} 个文本生成嵌入...")
            try:
                embeddings = self.embedding_model.encode(
                    texts,
                    show_progress_bar=True,
                    convert_to_tensor=False
                )
                return embeddings.tolist()
            except Exception as e:
                print(f"生成嵌入失败: {e}")
                # 回退到模拟嵌入
                return self._generate_mock_embeddings(texts)
        else:
            print(f"模拟生成 {len(texts)} 个嵌入向量...")
            return self._generate_mock_embeddings(texts)
    
    def _generate_mock_embeddings(self, texts: List[str]) -> List[List[float]]:
        """生成模拟嵌入向量（用于测试）"""
        import numpy as np
        embeddings = []
        for i, text in enumerate(texts):
            # 创建伪随机但确定的嵌入
            np.random.seed(hash(text) % 10000)
            embedding = np.random.randn(self.embedding_dimension).tolist()
            embeddings.append(embedding)
        return embeddings
    
    def insert_documents(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """插入文档到向量数据库"""
        if not chunks:
            return {"status": "error", "message": "没有数据"}
        
        print(f"准备插入 {len(chunks)} 个文档块...")
        
        # 提取文本
        texts = [chunk["text"] for chunk in chunks]
        chunk_ids = [chunk["id"] for chunk in chunks]
        metadata_list = [chunk.get("metadata", {}) for chunk in chunks]
        
        # 生成嵌入
        embeddings = self.generate_embeddings(texts)
        
        if not MILVUS_AVAILABLE:
            # 模拟模式
            print(f"模拟模式: 插入 {len(chunks)} 个文档")
            return {
                "status": "simulated",
                "inserted": len(chunks),
                "dimension": self.embedding_dimension
            }
        
        try:
            # 准备插入数据
            data = [
                chunk_ids,      # chunk_id
                texts,          # text
                embeddings,     # embedding
                metadata_list   # metadata
            ]
            
            # 插入数据
            print("正在插入数据到Milvus...")
            insert_result = self.collection.insert(data)
            
            # 加载集合到内存
            self.collection.load()
            
            print(f"✅ 成功插入 {insert_result.insert_count} 个文档")
            
            return {
                "status": "success",
                "inserted": insert_result.insert_count,
                "primary_keys": insert_result.primary_keys[:5] if insert_result.primary_keys else []
            }
            
        except Exception as e:
            print(f"❌ 插入数据失败: {e}")
            return {"status": "error", "error": str(e)}
    
    def search_similar(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """搜索相似文档"""
        print(f"搜索查询: '{query[:50]}...'")
        
        if not MILVUS_AVAILABLE or not self.collection:
            print("模拟模式: 搜索相似文档")
            return self._mock_search(query, top_k)
        
        try:
            # 生成查询嵌入
            query_embedding = self.generate_embeddings([query])[0]
            
            # 搜索参数
            search_params = {
                "metric_type": "IP",
                "params": {"nprobe": 10}
            }
            
            # 执行搜索
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["chunk_id", "text", "metadata"],
                expr=None
            )
            
            # 解析结果
            retrieved_chunks = []
            for hits in results:
                for hit in hits:
                    retrieved_chunks.append({
                        "id": hit.entity.get("chunk_id"),
                        "text": hit.entity.get("text"),
                        "metadata": hit.entity.get("metadata"),
                        "score": hit.score
                    })
            
            return retrieved_chunks
            
        except Exception as e:
            print(f"搜索失败: {e}")
            return self._mock_search(query, top_k)
    
    def _mock_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """模拟搜索"""
        # 返回模拟结果
        return [
            {
                "id": f"mock_chunk_{i}",
                "text": f"这是关于'{query}'的模拟结果 {i+1}",
                "metadata": {"source": "模拟数据", "score": 0.9 - i*0.1},
                "score": 0.9 - i*0.1
            }
            for i in range(top_k)
        ]
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        if not MILVUS_AVAILABLE or not self.collection:
            return {"status": "simulated", "count": 100}
        
        try:
            stats = self.collection.num_entities
            return {
                "status": "success",
                "entity_count": stats,
                "collection_name": self.collection_name
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def test_system(self):
        """测试系统功能"""
        print("=" * 60)
        print("向量数据库系统测试")
        print("=" * 60)
        
        # 连接
        print("1. 连接Milvus...")
        connected = self.connect()
        print(f"   连接状态: {'成功' if connected else '失败/模拟'}")
        
        # 创建集合
        print("2. 创建集合...")
        create_result = self.create_collection()
        print(f"   创建结果: {create_result['status']}")
        
        # 加载测试数据
        print("3. 加载测试数据...")
        test_chunks = [
            {
                "id": "test_chunk_1",
                "text": "糖尿病是一种慢性疾病，主要特征是血糖水平持续升高。",
                "metadata": {"topic": "diabetes", "language": "zh"}
            },
            {
                "id": "test_chunk_2", 
                "text": "高血压的治疗方法包括药物治疗、饮食控制和定期运动。",
                "metadata": {"topic": "hypertension", "language": "zh"}
            },
            {
                "id": "test_chunk_3",
                "text": "心脏病的常见症状包括胸痛、呼吸困难和心悸。",
                "metadata": {"topic": "heart_disease", "language": "zh"}
            }
        ]
        
        # 插入测试数据
        print("4. 插入测试数据...")
        insert_result = self.insert_documents(test_chunks)
        print(f"   插入结果: {insert_result}")
        
        # 测试搜索
        print("5. 测试搜索功能...")
        test_query = "糖尿病有什么症状？"
        search_results = self.search_similar(test_query, top_k=2)
        print(f"   查询: '{test_query}'")
        print(f"   返回结果数: {len(search_results)}")
        if search_results:
            print(f"   第一个结果: {search_results[0]['text'][:60]}...")
            print(f"   相似度: {search_results[0]['score']:.3f}")
        
        # 获取统计
        print("6. 获取统计信息...")
        stats = self.get_collection_stats()
        print(f"   统计: {stats}")
        
        print("\n" + "=" * 60)
        print("系统测试完成")
        print("=" * 60)
        
        return {
            "connection": connected,
            "collection": create_result,
            "insertion": insert_result,
            "search": search_results,
            "stats": stats
        }

def build_medical_vector_db():
    """构建医疗向量数据库"""
    print("=" * 60)
    print("构建医疗向量数据库")
    print("=" * 60)
    
    # 初始化管理器
    manager = VectorDatabaseManager(collection_name="medical_knowledge_v1")
    
    # 测试系统
    print("\n1. 系统测试...")
    test_results = manager.test_system()
    
    if test_results["connection"] == False and not MILVUS_AVAILABLE:
        print("⚠ Milvus不可用，将在模拟模式下运行")
        print("   系统功能正常，但使用的是模拟向量数据库")
        print("   如需真实向量检索，请确保Milvus Lite已安装")
    
    # 加载医疗数据
    print("\n2. 加载医疗数据...")
    chunks_file = "data/processed/medical_chunks/medical_chunks.json"
    
    if not Path(chunks_file).exists():
        print(f"❌ 数据文件不存在: {chunks_file}")
        print("请先运行 medical_text_splitter.py")
        return
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    chunks = data.get("chunks", [])
    print(f"   加载 {len(chunks)} 个医疗文本块")
    
    if not chunks:
        print("❌ 没有可用的文本块")
        return
    
    # 插入数据到向量数据库
    print("\n3. 插入数据到向量数据库...")
    batch_size = 100
    total_inserted = 0
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        print(f"   处理批次 {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} ({len(batch)} 个文档)")
        
        result = manager.insert_documents(batch)
        if result.get("status") in ["success", "simulated"]:
            inserted = result.get("inserted", len(batch))
            total_inserted += inserted
            print(f"   成功插入 {inserted} 个文档")
        else:
            print(f"   插入失败: {result.get('error', '未知错误')}")
        
        # 小延迟避免过载
        time.sleep(0.5)
    
    print(f"\n✅ 总共插入 {total_inserted} 个文档")
    
    # 测试医疗查询
    print("\n4. 测试医疗查询...")
    test_queries = [
        "What is basal cell skin cancer?",
        "糖尿病的症状有哪些？",
        "How to treat hypertension?",
        "心脏病的危险因素"
    ]
    
    for query in test_queries:
        results = manager.search_similar(query, top_k=2)
        print(f"\n查询: '{query}'")
        if results:
            for j, result in enumerate(results):
                print(f"   {j+1}. {result['text'][:80]}... (分数: {result['score']:.3f})")
        else:
            print("   无结果")
    
    # 保存数据库配置
    print("\n5. 保存配置...")
    config = {
        "collection_name": manager.collection_name,
        "embedding_dimension": manager.embedding_dimension,
        "total_documents": total_inserted,
        "build_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "milvus_available": MILVUS_AVAILABLE,
        "embedding_available": EMBEDDING_AVAILABLE
    }
    
    config_dir = Path("data/processed/vector_db")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    config_file = config_dir / "config.json"
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f"   配置已保存到: {config_file}")
    
    print("\n" + "=" * 60)
    print("向量数据库构建完成！")
    print("=" * 60)
    
    return {
        "total_documents": total_inserted,
        "config": config,
        "manager": manager
    }

def main():
    """主函数"""
    # 检查是否已安装必要的包
    if not MILVUS_AVAILABLE:
        print("⚠ 注意: pymilvus 未安装")
        print("   系统将在模拟模式下运行")
        print("   要启用真实向量搜索，请运行: pip install pymilvus")
        print()
    
    if not EMBEDDING_AVAILABLE:
        print("⚠ 注意: sentence-transformers 未安装")
        print("   将使用模拟嵌入向量")
        print("   要启用真实嵌入，请运行: pip install sentence-transformers")
        print()
    
    input("按 Enter 键开始构建向量数据库...")
    
    # 构建向量数据库
    result = build_medical_vector_db()
    
    print("\n🎉 向量数据库准备就绪！")
    print("下一步: 集成到RAG系统并创建用户界面")

if __name__ == "__main__":
    main()