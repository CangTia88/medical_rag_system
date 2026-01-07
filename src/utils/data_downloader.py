"""
数据下载模块 - 从GitHub下载医疗数据集
"""
import os
import json
import requests
from pathlib import Path
from loguru import logger
import time

class DataDownloader:
    """数据下载器，从GitHub下载医疗数据集"""
    
    def __init__(self, base_dir="data"):
        """
        初始化下载器
        
        Args:
            base_dir: 基础数据目录
        """
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        
        # 创建目录
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # GitHub仓库信息
        self.github_base = "https://raw.githubusercontent.com/GraphRAG-Bench/GraphRAG-Benchmark/main"
        self.dataset_urls = {
            "medical_corpus": f"{self.github_base}/Datasets/语料库/medical.json",
            "medical_questions": f"{self.github_base}/Datasets/问题/medical_questions.json",
            # 如果需要其他数据集可以添加
        }
        
        logger.info(f"数据下载器初始化完成，数据将保存到: {self.base_dir}")
    
    def download_file(self, url, output_path, max_retries=3):
        """
        下载单个文件
        
        Args:
            url: 文件URL
            output_path: 输出路径
            max_retries: 最大重试次数
            
        Returns:
            bool: 是否下载成功
        """
        for attempt in range(max_retries):
            try:
                logger.info(f"下载文件: {url}")
                logger.info(f"保存到: {output_path}")
                
                response = requests.get(url, timeout=30)
                response.raise_for_status()  # 检查HTTP错误
                
                # 保存文件
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(response.json(), f, ensure_ascii=False, indent=2)
                
                file_size = os.path.getsize(output_path)
                logger.success(f"下载成功！文件大小: {file_size/1024:.2f} KB")
                return True
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"下载失败 (尝试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)  # 等待后重试
                continue
            except Exception as e:
                logger.error(f"未知错误: {e}")
                return False
        
        logger.error(f"下载失败，已达最大重试次数: {max_retries}")
        return False
    
    def download_all(self):
        """
        下载所有医疗数据集
        
        Returns:
            dict: 下载结果统计
        """
        results = {}
        
        for name, url in self.dataset_urls.items():
            # 确定输出文件名
            if "corpus" in name:
                output_file = self.raw_dir / "medical_corpus.json"
            elif "questions" in name:
                output_file = self.raw_dir / "medical_questions.json"
            else:
                output_file = self.raw_dir / f"{name}.json"
            
            # 如果文件已存在，跳过
            if output_file.exists():
                logger.info(f"文件已存在，跳过: {output_file}")
                results[name] = {"status": "skipped", "path": str(output_file)}
                continue
            
            # 下载文件
            success = self.download_file(url, output_file)
            
            if success:
                results[name] = {"status": "success", "path": str(output_file)}
            else:
                results[name] = {"status": "failed", "path": str(output_file)}
        
        return results
    
    def validate_data(self):
        """
        验证下载的数据
        
        Returns:
            dict: 验证结果
        """
        validation_results = {}
        
        # 检查语料库文件
        corpus_path = self.raw_dir / "medical_corpus.json"
        if corpus_path.exists():
            try:
                with open(corpus_path, 'r', encoding='utf-8') as f:
                    corpus_data = json.load(f)
                
                validation_results["corpus"] = {
                    "exists": True,
                    "size_mb": os.path.getsize(corpus_path) / (1024 * 1024),
                    "item_count": len(corpus_data) if isinstance(corpus_data, list) else "unknown",
                    "sample_keys": list(corpus_data[0].keys()) if corpus_data and isinstance(corpus_data, list) else []
                }
                logger.info(f"语料库: {len(corpus_data)} 个文档")
                
            except Exception as e:
                validation_results["corpus"] = {"exists": True, "error": str(e)}
                logger.error(f"语料库验证失败: {e}")
        else:
            validation_results["corpus"] = {"exists": False}
            logger.warning("语料库文件不存在")
        
        # 检查问题文件
        questions_path = self.raw_dir / "medical_questions.json"
        if questions_path.exists():
            try:
                with open(questions_path, 'r', encoding='utf-8') as f:
                    questions_data = json.load(f)
                
                validation_results["questions"] = {
                    "exists": True,
                    "size_mb": os.path.getsize(questions_path) / (1024 * 1024),
                    "item_count": len(questions_data) if isinstance(questions_data, list) else "unknown",
                    "sample_question": questions_data[0].get('question', '')[:100] + "..." if questions_data and isinstance(questions_data, list) else ""
                }
                logger.info(f"问题集: {len(questions_data)} 个问题")
                
            except Exception as e:
                validation_results["questions"] = {"exists": True, "error": str(e)}
                logger.error(f"问题集验证失败: {e}")
        else:
            validation_results["questions"] = {"exists": False}
            logger.warning("问题集文件不存在")
        
        return validation_results
    
    def create_sample_data(self, sample_size=5):
        """
        创建样本数据用于测试
        
        Args:
            sample_size: 样本大小
            
        Returns:
            dict: 样本数据
        """
        sample_data = {"corpus": [], "questions": []}
        
        # 语料库样本
        corpus_path = self.raw_dir / "medical_corpus.json"
        if corpus_path.exists():
            try:
                with open(corpus_path, 'r', encoding='utf-8') as f:
                    corpus_data = json.load(f)
                
                if isinstance(corpus_data, list):
                    sample_data["corpus"] = corpus_data[:sample_size]
                    logger.info(f"创建了 {len(sample_data['corpus'])} 个语料库样本")
            except Exception as e:
                logger.error(f"创建语料库样本失败: {e}")
        
        # 问题样本
        questions_path = self.raw_dir / "medical_questions.json"
        if questions_path.exists():
            try:
                with open(questions_path, 'r', encoding='utf-8') as f:
                    questions_data = json.load(f)
                
                if isinstance(questions_data, list):
                    sample_data["questions"] = questions_data[:sample_size]
                    logger.info(f"创建了 {len(sample_data['questions'])} 个问题样本")
            except Exception as e:
                logger.error(f"创建问题样本失败: {e}")
        
        # 保存样本数据
        sample_path = self.processed_dir / "sample_data.json"
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        
        logger.success(f"样本数据已保存到: {sample_path}")
        return sample_data

def main():
    """主函数：下载并验证数据"""
    print("=" * 50)
    print("医疗RAG系统 - 数据下载工具")
    print("=" * 50)
    
    # 初始化下载器
    downloader = DataDownloader()
    
    # 下载数据
    print("\n1. 正在下载数据...")
    results = downloader.download_all()
    
    print("\n2. 下载结果:")
    for name, result in results.items():
        status = result['status']
        path = result['path']
        print(f"   {name}: {status} -> {path}")
    
    # 验证数据
    print("\n3. 验证数据...")
    validation = downloader.validate_data()
    
    print("\n4. 验证结果:")
    for data_type, info in validation.items():
        if info.get('exists'):
            print(f"   {data_type}: ✓ 存在")
            if 'item_count' in info:
                print(f"       文档数: {info['item_count']}")
            if 'sample_keys' in info:
                print(f"       字段: {info['sample_keys']}")
        else:
            print(f"   {data_type}: ✗ 不存在")
    
    # 创建样本数据
    print("\n5. 创建样本数据...")
    sample_data = downloader.create_sample_data()
    
    print("\n" + "=" * 50)
    print("数据准备完成！")
    print("=" * 50)
    
    return validation

if __name__ == "__main__":
    main()