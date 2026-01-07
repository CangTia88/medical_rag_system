"""
改进版数据下载器 - 增加超时和错误处理
"""
import os
import json
import requests
from pathlib import Path
import time
import socket

class DataDownloaderV2:
    def __init__(self):
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置更长的超时时间
        socket.setdefaulttimeout(30)
        
    def test_connection(self):
        """测试网络连接"""
        test_urls = [
            "https://raw.githubusercontent.com",
            "https://github.com"
        ]
        
        for url in test_urls:
            try:
                print(f"测试连接: {url}")
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    print(f"  ✓ {url} 可访问")
                    return True
            except Exception as e:
                print(f"  ✗ {url} 连接失败: {e}")
        
        return False
    
    def download_with_proxy(self, url, output_path):
        """使用requests下载，支持可能的代理"""
        try:
            # 尝试不同的配置
            session = requests.Session()
            
            # 设置请求头
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            print(f"下载: {url}")
            print(f"保存到: {output_path}")
            
            response = session.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # 尝试解析JSON
            data = response.json()
            
            # 保存文件
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            print(f"✓ 下载成功！文件大小: {os.path.getsize(output_path)/1024:.2f} KB")
            return True
            
        except requests.exceptions.Timeout:
            print("✗ 连接超时")
        except requests.exceptions.ConnectionError:
            print("✗ 连接错误")
        except json.JSONDecodeError:
            print("✗ JSON解析错误")
        except Exception as e:
            print(f"✗ 下载失败: {e}")
        
        return False
    
    def download_medical_data(self):
        """下载医疗数据集"""
        urls = {
            "corpus": "https://raw.githubusercontent.com/GraphRAG-Bench/GraphRAG-Benchmark/main/Datasets/%E8%AF%AD%E6%96%99%E5%BA%93/medical.json",
            "questions": "https://raw.githubusercontent.com/GraphRAG-Bench/GraphRAG-Benchmark/main/Datasets/%E9%97%AE%E9%A2%98/medical_questions.json"
        }
        
        print("=" * 60)
        print("医疗数据下载器 (VPN版本)")
        print("=" * 60)
        
        # 测试网络
        print("\n1. 测试网络连接...")
        if not self.test_connection():
            print("⚠ 网络连接测试失败，但继续尝试下载...")
        
        results = {}
        
        for name, url in urls.items():
            print(f"\n2. 下载{name}...")
            
            if name == "corpus":
                output_path = self.data_dir / "medical_corpus.json"
            else:
                output_path = self.data_dir / "medical_questions.json"
            
            # 如果文件已存在，询问是否覆盖
            if output_path.exists():
                print(f"文件已存在: {output_path}")
                overwrite = input("是否覆盖？(y/n): ").lower()
                if overwrite != 'y':
                    print("跳过下载")
                    results[name] = "skipped"
                    continue
            
            # 尝试下载
            success = False
            for attempt in range(3):  # 重试3次
                print(f"尝试 {attempt + 1}/3")
                if self.download_with_proxy(url, output_path):
                    success = True
                    results[name] = "success"
                    break
                time.sleep(2)  # 等待2秒后重试
            
            if not success:
                results[name] = "failed"
                print(f"✗ {name} 下载失败")
        
        # 显示结果
        print("\n" + "=" * 60)
        print("下载结果:")
        for name, result in results.items():
            status = "✓ 成功" if result == "success" else "✗ 失败" if result == "failed" else "⏭ 跳过"
            print(f"  {name}: {status}")
        
        return results

def main():
    downloader = DataDownloaderV2()
    downloader.download_medical_data()

if __name__ == "__main__":
    main()