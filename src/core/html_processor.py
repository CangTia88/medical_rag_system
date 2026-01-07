"""
HTML处理器 - 处理医疗HTML文档
"""
import re
from bs4 import BeautifulSoup
from typing import Dict, List, Any
import json
from pathlib import Path

class MedicalHTMLProcessor:
    def __init__(self):
        pass
    
    def clean_html(self, html_content: str) -> str:
        """清理HTML，提取纯文本"""
        if not html_content.strip().startswith('<'):
            return html_content.strip()
        
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # 移除脚本和样式
            for tag in soup(['script', 'style', 'noscript']):
                tag.decompose()
            
            # 获取文本
            text = soup.get_text(separator='\n', strip=True)
            
            # 清理文本
            text = re.sub(r'\n\s*\n+', '\n\n', text)
            return text.strip()
            
        except Exception as e:
            print(f"HTML处理错误: {e}")
            return html_content
    
    def extract_sections(self, html_content: str) -> Dict:
        """提取文档章节"""
        sections = {
            "title": "",
            "headings": [],
            "paragraphs": [],
            "lists": []
        }
        
        if not html_content.strip().startswith('<'):
            sections["paragraphs"] = [html_content.strip()]
            return sections
        
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # 提取标题
            title_tag = soup.find('title')
            if title_tag:
                sections["title"] = title_tag.get_text(strip=True)
            
            # 提取h1-h6标题
            for i in range(1, 7):
                for h in soup.find_all(f'h{i}'):
                    sections["headings"].append({
                        "level": i,
                        "text": h.get_text(strip=True)
                    })
            
            # 提取段落
            for p in soup.find_all('p'):
                text = p.get_text(strip=True)
                if text:
                    sections["paragraphs"].append(text)
            
            # 提取列表
            for ul in soup.find_all(['ul', 'ol']):
                items = [li.get_text(strip=True) for li in ul.find_all('li')]
                if items:
                    sections["lists"].append({
                        "type": ul.name,
                        "items": items
                    })
                    
        except Exception as e:
            print(f"提取章节错误: {e}")
        
        return sections
    
    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        """批量处理文档"""
        processed = []
        
        for doc in documents:
            try:
                content = doc.get('content', '')
                
                processed_doc = {
                    "id": doc.get('id', 'unknown'),
                    "title": doc.get('title', '无标题'),
                    "original_content": content[:200] + "..." if len(content) > 200 else content,
                    "clean_text": self.clean_html(content),
                    "sections": self.extract_sections(content),
                    "is_html": content.strip().startswith('<'),
                    "char_count": len(content)
                }
                
                processed.append(processed_doc)
                
            except Exception as e:
                print(f"处理文档出错: {e}")
                continue
        
        return processed

def main():
    print("医疗HTML处理器测试")
    print("=" * 50)
    
    # 加载中文数据
    try:
        with open('data/processed/chinese/chinese_corpus.json', 'r', encoding='utf-8') as f:
            docs = json.load(f)
        
        print(f"加载 {len(docs)} 个中文文档")
        
        # 初始化处理器
        processor = MedicalHTMLProcessor()
        
        # 处理文档
        print("处理文档中...")
        processed_docs = processor.process_documents(docs)
        
        print(f"成功处理 {len(processed_docs)} 个文档")
        
        # 显示结果
        if processed_docs:
            first = processed_docs[0]
            print(f"\n第一个文档结果:")
            print(f"标题: {first['title']}")
            print(f"是HTML: {first['is_html']}")
            print(f"字符数: {first['char_count']}")
            print(f"清理后文本长度: {len(first['clean_text'])}")
            print(f"章节数: {len(first['sections']['paragraphs'])}")
            print(f"清理后文本预览:")
            print(first['clean_text'][:200] + "...")
        
        # 保存结果
        output_path = Path('data/processed/html_processed')
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / 'processed_docs.json', 'w', encoding='utf-8') as f:
            json.dump(processed_docs, f, ensure_ascii=False, indent=2)
        
        print(f"\n结果已保存到: {output_path / 'processed_docs.json'}")
        
    except Exception as e:
        print(f"运行错误: {e}")

if __name__ == "__main__":
    main()
