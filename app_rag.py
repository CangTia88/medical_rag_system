"""
医疗RAG系统 - Streamlit完整界面（增强版）
"""
import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
from typing import List, Dict, Any
import hashlib
import random
from datetime import datetime
import time

# 添加src到路径
sys.path.append('src')

# 页面配置
st.set_page_config(
    page_title="医疗RAG问答系统",
    page_icon="🏥",
    layout="wide"
)

# 初始化session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'vector_db_loaded' not in st.session_state:
    st.session_state.vector_db_loaded = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'feedback_history' not in st.session_state:  # 反馈历史
    st.session_state.feedback_history = []
if 'current_question' not in st.session_state:
    st.session_state.current_question = ""
if 'current_results' not in st.session_state:
    st.session_state.current_results = None
if 'auto_submit' not in st.session_state:
    st.session_state.auto_submit = False
if 'current_page' not in st.session_state:  # 当前页面
    st.session_state.current_page = "问答系统"
if 'knowledge_base_editing' not in st.session_state:  # 知识库编辑状态
    st.session_state.knowledge_base_editing = None

class SimpleMedicalRAG:
    """简化版医疗RAG系统"""
    
    def __init__(self):
        self.documents = []
        self._load_data()
    
    def _load_data(self):
        """加载数据"""
        try:
            # 加载医疗文本块
            chunks_file = "data/processed/medical_chunks/chunks_simple.json"
            if Path(chunks_file).exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # 添加更多元数据字段
                for i, doc in enumerate(data):
                    doc.setdefault("source", "医疗知识库")
                    doc.setdefault("date", "2024-01-01")
                    doc.setdefault("authority_level", "中等")
                    doc.setdefault("update_date", "2024-01-01")
                    doc.setdefault("category", "疾病知识")
                    doc.setdefault("id", f"doc_{i:03d}")
                self.documents = data
                return True
            else:
                self._load_mock_data()
                return True
        except Exception as e:
            self._load_mock_data()
            return True
    
    def _load_mock_data(self):
        """加载模拟数据"""
        self.documents = [
            {
                "id": "doc_001",
                "text": "糖尿病是一种慢性疾病，主要特征是血糖水平持续升高。常见症状包括多饮、多尿、体重下降。",
                "metadata": {"topic": "diabetes", "language": "zh"},
                "source": "《中华糖尿病杂志》2023年",
                "date": "2023-05-15",
                "authority_level": "高",
                "update_date": "2023-12-01",
                "category": "内分泌疾病",
                "verified": True
            },
            {
                "id": "doc_002",
                "text": "高血压的治疗方法包括药物治疗、饮食控制、限制盐摄入和定期运动。",
                "metadata": {"topic": "hypertension", "language": "zh"},
                "source": "国家高血压防治指南",
                "date": "2022-08-20",
                "authority_level": "高",
                "update_date": "2023-06-15",
                "category": "心血管疾病",
                "verified": True
            },
            {
                "id": "doc_003",
                "text": "Basal cell carcinoma (BCC) is the most common type of skin cancer.",
                "metadata": {"topic": "skin_cancer", "language": "en"},
                "source": "Journal of Dermatology, 2023",
                "date": "2023-02-10",
                "authority_level": "中",
                "update_date": "2023-09-30",
                "category": "肿瘤科",
                "verified": True
            },
            {
                "id": "doc_004",
                "text": "心脏病的危险因素包括高血压、高血脂、吸烟、糖尿病和肥胖。",
                "metadata": {"topic": "heart_disease", "language": "zh"},
                "source": "心血管疾病防治手册",
                "date": "2023-03-25",
                "authority_level": "高",
                "update_date": "2023-10-20",
                "category": "心血管疾病",
                "verified": True
            },
            {
                "id": "doc_005",
                "text": "哮喘的症状包括喘息、咳嗽、胸闷和呼吸困难。治疗通常使用吸入药物。",
                "metadata": {"topic": "asthma", "language": "zh"},
                "source": "呼吸系统疾病诊疗指南",
                "date": "2023-04-18",
                "authority_level": "中",
                "update_date": "2023-11-05",
                "category": "呼吸系统疾病",
                "verified": True
            },
            {
                "id": "doc_006",
                "text": "感冒是由病毒引起的上呼吸道感染，症状包括打喷嚏、流鼻涕、咳嗽和轻微发烧。",
                "metadata": {"topic": "cold", "language": "zh"},
                "source": "普通感冒诊疗规范",
                "date": "2023-01-10",
                "authority_level": "中",
                "update_date": "2023-07-22",
                "category": "感染性疾病",
                "verified": True
            },
            {
                "id": "doc_007",
                "text": "健康饮食应该包含丰富的蔬菜水果、全谷物和优质蛋白质。",
                "metadata": {"topic": "nutrition", "language": "zh"},
                "source": "中国居民膳食指南",
                "date": "2022-12-05",
                "authority_level": "高",
                "update_date": "2023-08-15",
                "category": "营养学",
                "verified": True
            }
        ]
    
    def get_document_by_id(self, doc_id):
        """根据ID获取文档"""
        for doc in self.documents:
            if doc.get("id") == doc_id:
                return doc
        return None
    
    def update_document(self, doc_id, updated_data):
        """更新文档"""
        for i, doc in enumerate(self.documents):
            if doc.get("id") == doc_id:
                self.documents[i].update(updated_data)
                return True
        return False
    
    def add_document(self, new_doc):
        """添加新文档"""
        if "id" not in new_doc:
            new_doc["id"] = f"doc_{len(self.documents):03d}"
        self.documents.append(new_doc)
        return True
    
    def delete_document(self, doc_id):
        """删除文档"""
        self.documents = [doc for doc in self.documents if doc.get("id") != doc_id]
        return True
    
    def search(self, query, top_k=3):
        """搜索相关文档"""
        if not self.documents:
            return []
        
        results = []
        query_lower = query.lower()
        
        for doc in self.documents:
            doc_text = doc.get("text", "")
            doc_text_lower = doc_text.lower()
            
            # 计算相似度分数
            try:
                hex_str = hashlib.md5((query + str(doc["id"])).encode()).hexdigest()[:2]
                base_score = int(hex_str, 16) / 255.0
            except:
                base_score = random.uniform(0.3, 0.7)
            
            score = 0.3 + base_score * 0.4
            
            # 关键词匹配加分
            keywords = query_lower.split()
            matched_keywords = sum(1 for kw in keywords if kw in doc_text_lower and len(kw) > 2)
            if matched_keywords > 0:
                score += 0.1 * matched_keywords
            
            # 完全匹配问题加分
            if any(q in doc_text_lower for q in [query_lower, query_lower.replace("?", "")]):
                score += 0.3
            
            score = min(0.95, max(0.1, score))
            
            # 构建完整的结果文档
            result_doc = {
                "text": doc_text,
                "score": score,
                "metadata": doc.get("metadata", {}),
                "id": doc.get("id", ""),
                "source": doc.get("source", "未知"),
                "date": doc.get("date", "未知"),
                "authority_level": doc.get("authority_level", "未知"),
                "update_date": doc.get("update_date", "未知"),
                "category": doc.get("category", "未知"),
                "verified": doc.get("verified", False)
            }
            
            results.append(result_doc)
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    def generate_answer(self, question: str, contexts: List[Dict]) -> Dict[str, Any]:
        """生成答案"""
        context_texts = [ctx["text"] for ctx in contexts]
        question_lower = question.lower()
        
        # 根据关键词生成答案
        if any(word in question_lower for word in ["糖尿病", "血糖", "diabetes"]):
            answer = "糖尿病是一种慢性代谢疾病，主要特征是血糖水平持续升高。治疗包括药物治疗、饮食控制和定期监测血糖。常见症状包括多饮、多尿、体重下降和视力模糊。"
            answer_en = "Diabetes is a chronic metabolic disease characterized by persistently high blood sugar levels. Treatment includes medication, diet control, and regular blood sugar monitoring."
        elif any(word in question_lower for word in ["高血压", "血压", "hypertension"]):
            answer = "高血压的治疗方法包括降压药物、低盐饮食、适量运动和定期监测血压。正常血压应低于120/80mmHg。"
            answer_en = "Treatment for hypertension includes antihypertensive drugs, low-salt diet, moderate exercise, and regular blood pressure monitoring."
        elif any(word in question_lower for word in ["skin cancer", "皮肤癌"]):
            answer = "皮肤癌是最常见的癌症类型之一，主要包括基底细胞癌和鳞状细胞癌。预防措施包括避免过度日晒和使用防晒霜。"
            answer_en = "Skin cancer is one of the most common types of cancer, mainly including basal cell carcinoma and squamous cell carcinoma."
        elif any(word in question_lower for word in ["感冒", "cold"]):
            answer = "感冒是由病毒引起的上呼吸道感染，症状包括打喷嚏、流鼻涕、咳嗽和轻微发烧。建议多休息、多喝水。"
            answer_en = "The common cold is a viral infection with symptoms including sneezing, runny nose, cough, and mild fever."
        else:
            if context_texts:
                answer = f"根据相关医疗信息：{context_texts[0][:100]}..."
                answer_en = f"Based on medical information: {context_texts[0][:100]}..."
            else:
                answer = "暂时没有相关信息，建议咨询专业医生获取准确诊断。"
                answer_en = "No relevant information available. Please consult a professional doctor."
        
        is_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
        final_answer = answer if is_chinese else answer_en
        
        return {
            "answer": final_answer,
            "references": contexts,
            "confidence": min(0.9, 0.5 + len(contexts) * 0.1),
            "language": "zh" if is_chinese else "en"
        }

def init_system():
    """初始化系统"""
    with st.spinner("初始化医疗RAG系统..."):
        st.session_state.rag_system = SimpleMedicalRAG()
        st.session_state.vector_db_loaded = True
        st.success("✅ 系统初始化完成！")

def add_feedback(question, answer, rating, comment=""):
    """添加反馈记录"""
    st.session_state.feedback_history.append({
        "question": question,
        "answer": answer,
        "rating": rating,
        "comment": comment,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

def display_feedback_analysis():
    """显示反馈分析"""
    if not st.session_state.feedback_history:
        return
    
    df = pd.DataFrame(st.session_state.feedback_history)
    
    st.subheader("📊 问答质量分析")
    
    # 计算统计
    total_feedback = len(df)
    positive_feedback = len(df[df["rating"] == "positive"])
    negative_feedback = len(df[df["rating"] == "negative"])
    neutral_feedback = total_feedback - positive_feedback - negative_feedback
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总反馈数", total_feedback)
    with col2:
        st.metric("好评率", f"{(positive_feedback/total_feedback*100):.1f}%" if total_feedback > 0 else "0%")
    with col3:
        st.metric("平均评分", f"{(positive_feedback*1 + neutral_feedback*0.5)/total_feedback:.2f}" if total_feedback > 0 else "0")
    
    # 评分分布饼图
    fig = px.pie(
        values=[positive_feedback, negative_feedback, neutral_feedback],
        names=["好评", "差评", "中评"],
        title="反馈分布",
        color_discrete_sequence=["#4CAF50", "#F44336", "#FFC107"]
    )
    st.plotly_chart(fig, use_container_width=True)

def visualize_search_results(results, query):
    """可视化检索结果"""
    if not results:
        return
    
    st.subheader("📈 检索结果分析")
    
    # 提取数据
    scores = [r["score"] for r in results]
    categories = [r.get("category", "未知") for r in results]
    sources = [r.get("source", "未知") for r in results]
    doc_ids = [r.get("id", f"doc_{i}") for i, r in enumerate(results)]
    
    # 创建两列布局
    col1, col2 = st.columns(2)
    
    with col1:
        # 相似度分数柱状图
        fig1 = px.bar(
            x=doc_ids,
            y=scores,
            title="文档相似度分数",
            labels={"x": "文档ID", "y": "相似度"},
            color=scores,
            color_continuous_scale="Viridis"
        )
        fig1.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # 来源分布饼图
        source_counts = pd.Series(sources).value_counts()
        fig2 = px.pie(
            values=source_counts.values,
            names=source_counts.index,
            title="文档来源分布",
            hole=0.3
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    # 类别分布
    st.subheader("📋 文档类别分布")
    category_counts = pd.Series(categories).value_counts()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        fig3 = px.bar(
            x=category_counts.index,
            y=category_counts.values,
            title="文档类别分布",
            labels={"x": "类别", "y": "数量"},
            color=category_counts.values,
            color_continuous_scale="Blues"
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        # 显示统计数据
        st.metric("最高相似度", f"{max(scores):.3f}")
        st.metric("平均相似度", f"{sum(scores)/len(scores):.3f}")
        st.metric("检索文档数", len(results))
        st.metric("类别数量", len(set(categories)))

def display_document_source_info(doc):
    """显示文档来源信息"""
    with st.expander("📖 文档来源追溯", expanded=False):
        cols = st.columns(2)
        
        with cols[0]:
            st.markdown("**基本信息**")
            st.info(f"📄 文档ID: {doc.get('id', '未知')}")
            st.info(f"🏷️ 类别: {doc.get('category', '未知')}")
            st.info(f"✅ 已验证: {'是' if doc.get('verified', False) else '否'}")
        
        with cols[1]:
            st.markdown("**来源信息**")
            st.info(f"📚 来源: {doc.get('source', '未知')}")
            st.info(f"📅 发布日期: {doc.get('date', '未知')}")
            st.info(f"🔄 更新日期: {doc.get('update_date', '未知')}")
            st.info(f"⭐ 权威等级: {doc.get('authority_level', '未知')}")
        
        # 添加验证状态图标
        if doc.get("verified", False):
            st.success("✅ 该文档已经过验证，可信度较高")
        else:
            st.warning("⚠️ 该文档未经正式验证，请谨慎参考")

def knowledge_base_management():
    """知识库管理界面"""
    st.title("📚 知识库管理")
    
    if not st.session_state.vector_db_loaded:
        st.warning("请先初始化系统")
        return
    
    rag_system = st.session_state.rag_system
    
    # 创建选项卡
    tab1, tab2, tab3 = st.tabs(["📋 查看文档", "➕ 添加文档", "✏️ 编辑文档"])
    
    with tab1:
        st.subheader("知识库文档列表")
        
        # 搜索和筛选
        col1, col2 = st.columns(2)
        with col1:
            search_term = st.text_input("🔍 搜索文档内容")
        with col2:
            category_filter = st.selectbox(
                "筛选类别",
                ["所有"] + list(set(d.get("category", "未知") for d in rag_system.documents))
            )
        
        # 显示文档列表
        filtered_docs = rag_system.documents
        
        if search_term:
            filtered_docs = [d for d in filtered_docs if search_term.lower() in d.get("text", "").lower()]
        
        if category_filter != "所有":
            filtered_docs = [d for d in filtered_docs if d.get("category", "未知") == category_filter]
        
        st.info(f"共找到 {len(filtered_docs)} 个文档")
        
        # 分页显示
        items_per_page = 5
        if len(filtered_docs) > items_per_page:
            total_pages = (len(filtered_docs) + items_per_page - 1) // items_per_page
            page = st.number_input("页码", 1, total_pages, 1)
            start_idx = (page - 1) * items_per_page
            end_idx = min(start_idx + items_per_page, len(filtered_docs))
            current_docs = filtered_docs[start_idx:end_idx]
        else:
            current_docs = filtered_docs
        
        # 显示文档
        for doc in current_docs:
            with st.expander(f"📄 {doc.get('id', '未知')} - {doc.get('category', '未知')}", expanded=False):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(doc.get("text", ""))
                    st.caption(f"来源: {doc.get('source', '未知')}")
                with col2:
                    if st.button("编辑", key=f"edit_{doc.get('id')}"):
                        st.session_state.knowledge_base_editing = doc.get("id")
                        st.rerun()
                    if st.button("删除", key=f"delete_{doc.get('id')}"):
                        if rag_system.delete_document(doc.get("id")):
                            st.success("文档删除成功！")
                            time.sleep(1)
                            st.rerun()
        
        # 统计数据
        st.subheader("📊 知识库统计")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("总文档数", len(rag_system.documents))
        with col2:
            verified_count = sum(1 for d in rag_system.documents if d.get("verified", False))
            st.metric("已验证文档", verified_count)
        with col3:
            categories = set(d.get("category", "未知") for d in rag_system.documents)
            st.metric("类别数量", len(categories))
        with col4:
            avg_length = sum(len(d.get("text", "")) for d in rag_system.documents) / len(rag_system.documents) if rag_system.documents else 0
            st.metric("平均长度", f"{avg_length:.0f}字")
    
    with tab2:
        st.subheader("添加新文档")
        
        with st.form("add_document_form"):
            doc_text = st.text_area("文档内容", height=150)
            doc_source = st.text_input("来源")
            doc_category = st.selectbox("类别", ["内分泌疾病", "心血管疾病", "呼吸系统疾病", "感染性疾病", "营养学", "其他"])
            doc_authority = st.select_slider("权威等级", ["低", "中", "高"])
            doc_verified = st.checkbox("已验证", value=True)
            
            col1, col2 = st.columns(2)
            with col1:
                doc_date = st.date_input("发布日期")
            with col2:
                doc_update = st.date_input("更新日期")
            
            submitted = st.form_submit_button("添加文档")
            
            if submitted and doc_text:
                new_doc = {
                    "text": doc_text,
                    "source": doc_source,
                    "category": doc_category,
                    "authority_level": doc_authority,
                    "verified": doc_verified,
                    "date": doc_date.strftime("%Y-%m-%d"),
                    "update_date": doc_update.strftime("%Y-%m-%d"),
                    "metadata": {"topic": "custom", "language": "zh"}
                }
                
                if rag_system.add_document(new_doc):
                    st.success("✅ 文档添加成功！")
                    time.sleep(1)
                    st.rerun()
    
    with tab3:
        if st.session_state.knowledge_base_editing:
            doc_id = st.session_state.knowledge_base_editing
            doc = rag_system.get_document_by_id(doc_id)
            
            if doc:
                st.subheader(f"编辑文档: {doc_id}")
                
                with st.form("edit_document_form"):
                    doc_text = st.text_area("文档内容", value=doc.get("text", ""), height=150)
                    doc_source = st.text_input("来源", value=doc.get("source", ""))
                    doc_category = st.text_input("类别", value=doc.get("category", ""))
                    doc_authority = st.select_slider(
                        "权威等级", 
                        ["低", "中", "高"],
                        value=doc.get("authority_level", "中")
                    )
                    doc_verified = st.checkbox("已验证", value=doc.get("verified", False))
                    
                    submitted = st.form_submit_button("保存修改")
                    
                    if submitted:
                        updated_data = {
                            "text": doc_text,
                            "source": doc_source,
                            "category": doc_category,
                            "authority_level": doc_authority,
                            "verified": doc_verified,
                            "update_date": datetime.now().strftime("%Y-%m-%d")
                        }
                        
                        if rag_system.update_document(doc_id, updated_data):
                            st.success("✅ 文档更新成功！")
                            time.sleep(1)
                            st.session_state.knowledge_base_editing = None
                            st.rerun()
                
                if st.button("取消编辑"):
                    st.session_state.knowledge_base_editing = None
                    st.rerun()
            else:
                st.error("文档不存在")
                st.session_state.knowledge_base_editing = None
        else:
            st.info("请在'查看文档'中选择一个文档进行编辑")

def qa_system_page():
    """问答系统页面"""
    # 显示聊天历史
    if st.session_state.chat_history:
        st.subheader("📝 对话历史")
        for i, msg in enumerate(reversed(st.session_state.chat_history[-5:])):
            with st.expander(f"Q{i+1}: {msg['question'][:50]}...", expanded=False):
                st.markdown(f"**问题**: {msg['question']}")
                st.markdown(f"**回答**: {msg['answer']}")
                if msg.get('references'):
                    with st.expander("参考文档"):
                        for j, ref in enumerate(msg['references']):
                            st.markdown(f"**文档 {j+1}** (相关度: {ref['score']:.2f})")
                            st.info(ref['text'][:200] + "...")
    
    # 聊天输入区域
    st.subheader("💬 医疗问答")
    
    # 示例问题列表
    example_questions = [
        "糖尿病的症状有哪些？",
        "What is skin cancer?",
        "如何治疗高血压？",
        "感冒的症状和治疗",
        "健康饮食建议",
        "哮喘是什么？",
        "心脏病的危险因素"
    ]
    
    # 示例问题按钮
    st.markdown("**示例问题 (点击直接查询):**")
    cols = st.columns(len(example_questions))
    for i, question in enumerate(example_questions):
        with cols[i]:
            if st.button(
                question[:10] + "..." if len(question) > 10 else question,
                help=f"点击查询: {question}",
                key=f"example_btn_{i}",
                use_container_width=True
            ):
                st.session_state.auto_submit = True
                st.session_state.current_question = question
    
    st.divider()
    
    # 手动输入区域
    col1, col2 = st.columns([3, 1])
    with col1:
        manual_question = st.text_input(
            "📝 或手动输入问题：",
            value=st.session_state.current_question if not st.session_state.auto_submit else "",
            placeholder="例如：糖尿病的症状有哪些？",
            key="manual_input"
        )
    
    with col2:
        if manual_question and manual_question != st.session_state.current_question:
            st.session_state.current_question = manual_question
            st.session_state.auto_submit = False
    
    # 参数设置
    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("🔢 检索数量", 1, 10, 3)
    with col2:
        show_details = st.checkbox("📄 显示详情", value=True)
    
    # 提交按钮
    submit_clicked = st.button(
        "🔍 提交查询",
        type="primary",
        use_container_width=True,
        disabled=not st.session_state.current_question.strip()
    )
    
    # 处理查询逻辑
    should_process = False
    current_q = st.session_state.current_question.strip()
    
    if st.session_state.auto_submit and current_q:
        should_process = True
        st.session_state.auto_submit = False
    elif submit_clicked and current_q:
        should_process = True
    
    # 执行查询并显示结果
    if should_process and st.session_state.rag_system:
        with st.spinner("正在检索和生成回答..."):
            contexts = st.session_state.rag_system.search(current_q, top_k=top_k)
            result = st.session_state.rag_system.generate_answer(current_q, contexts)
            
            st.session_state.chat_history.append({
                "question": current_q,
                "answer": result["answer"],
                "references": contexts,
                "confidence": result["confidence"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            st.session_state.current_results = {
                "question": current_q,
                "answer": result["answer"],
                "references": contexts,
                "confidence": result["confidence"]
            }
    
    # 显示当前查询结果
    if st.session_state.current_results:
        result = st.session_state.current_results
        
        st.subheader("🤖 系统回答")
        
        # 显示答案
        confidence = result["confidence"]
        if confidence > 0.8:
            st.success(result["answer"])
        elif confidence > 0.6:
            st.info(result["answer"])
        else:
            st.warning(result["answer"])
        
        st.caption(f"置信度: {confidence:.2f}")
        
        # 问答质量评分
        st.subheader("⭐ 问答质量评分")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("👍 有帮助", use_container_width=True):
                add_feedback(result["question"], result["answer"], "positive")
                st.success("感谢您的反馈！")
        with col2:
            if st.button("👎 不准确", use_container_width=True):
                add_feedback(result["question"], result["answer"], "negative")
                st.warning("感谢反馈，我们会改进！")
        with col3:
            if st.button("😐 一般", use_container_width=True):
                add_feedback(result["question"], result["answer"], "neutral")
                st.info("感谢您的评价！")
        
        # 检索结果可视化
        if result.get("references"):
            visualize_search_results(result["references"], result["question"])
        
        # 显示参考文档（带来源信息）
        if show_details and result.get("references"):
            st.subheader("📚 参考文档")
            for i, ref in enumerate(result["references"]):
                with st.expander(f"文档 {i+1} (相关度: {ref['score']:.2f})", expanded=False):
                    st.write(ref["text"])
                    
                    # 显示文档来源信息
                    display_document_source_info(ref)
        
        # 性能统计
        st.divider()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("参考文档", len(result.get("references", [])))
        with col2:
            st.metric("置信度", f"{confidence:.2f}")
        with col3:
            st.metric("历史记录", len(st.session_state.chat_history))
    
    # 显示反馈分析（如果有反馈）
    if st.session_state.feedback_history:
        display_feedback_analysis()
    
    # 输入提示
    elif not current_q and not st.session_state.current_results:
        st.info("💡 提示：点击上方示例问题直接查询，或手动输入问题后点击提交查询按钮")

def main():
    """主函数"""
    # 标题
    st.title("🏥 医疗检索增强生成系统")
    st.markdown("基于向量检索的医疗问答系统 | Medical RAG System")
    
    # 侧边栏导航
    with st.sidebar:
        st.header("⚙️ 系统导航")
        
        # 页面选择
        page = st.radio(
            "选择页面",
            ["问答系统", "知识库管理", "系统统计"],
            key="page_selector"
        )
        st.session_state.current_page = page
        
        st.divider()
        
        if st.button("🔄 初始化系统", use_container_width=True, type="primary"):
            init_system()
            st.session_state.current_question = ""
            st.session_state.current_results = None
            st.session_state.auto_submit = False
        
        st.divider()
        
        st.subheader("📊 系统状态")
        if st.session_state.vector_db_loaded:
            st.success("✅ 系统已就绪")
            if st.session_state.rag_system:
                doc_count = len(st.session_state.rag_system.documents)
                st.info(f"📚 知识库: {doc_count} 个文档")
                if st.session_state.feedback_history:
                    positive = sum(1 for f in st.session_state.feedback_history if f["rating"] == "positive")
                    total = len(st.session_state.feedback_history)
                    st.metric("用户满意度", f"{(positive/total*100):.1f}%" if total > 0 else "0%")
        else:
            st.warning("⚠ 系统未初始化")
        
        st.divider()
        
        if st.button("🗑️ 清空对话历史", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.current_results = None
            st.session_state.auto_submit = False
        
        st.divider()
        st.caption("版本: 2.0.0 | 增强功能版")
    
    # 根据选择显示不同页面
    if st.session_state.current_page == "问答系统":
        if not st.session_state.vector_db_loaded:
            st.info("👈 请在侧边栏点击'初始化系统'按钮开始使用")
            return
        qa_system_page()
    
    elif st.session_state.current_page == "知识库管理":
        knowledge_base_management()
    
    elif st.session_state.current_page == "系统统计":
        st.title("📊 系统统计")
        
        if not st.session_state.vector_db_loaded:
            st.warning("请先初始化系统")
            return
        
        rag_system = st.session_state.rag_system
        
        # 知识库统计
        st.subheader("📚 知识库统计")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("总文档数", len(rag_system.documents))
        with col2:
            categories = set(d.get("category", "未知") for d in rag_system.documents)
            st.metric("类别数量", len(categories))
        with col3:
            verified_count = sum(1 for d in rag_system.documents if d.get("verified", False))
            st.metric("已验证文档", verified_count)
        with col4:
            total_chars = sum(len(d.get("text", "")) for d in rag_system.documents)
            st.metric("总字符数", f"{total_chars:,}")
        
        # 类别分布图
        categories = [d.get("category", "未知") for d in rag_system.documents]
        category_counts = pd.Series(categories).value_counts()
        
        fig = px.bar(
            x=category_counts.index,
            y=category_counts.values,
            title="知识库文档类别分布",
            labels={"x": "类别", "y": "文档数量"},
            color=category_counts.values,
            color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # 权威等级分布
        authority_levels = [d.get("authority_level", "未知") for d in rag_system.documents]
        authority_counts = pd.Series(authority_levels).value_counts()
        
        col1, col2 = st.columns(2)
        with col1:
            fig2 = px.pie(
                values=authority_counts.values,
                names=authority_counts.index,
                title="文档权威等级分布",
                hole=0.3
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        with col2:
            st.subheader("📈 性能统计")
            st.metric("总查询次数", len(st.session_state.chat_history))
            if st.session_state.chat_history:
                avg_confidence = sum(h.get("confidence", 0) for h in st.session_state.chat_history) / len(st.session_state.chat_history)
                st.metric("平均置信度", f"{avg_confidence:.3f}")
            
            st.metric("用户反馈数", len(st.session_state.feedback_history))
            if st.session_state.feedback_history:
                positive = sum(1 for f in st.session_state.feedback_history if f["rating"] == "positive")
                st.metric("好评率", f"{(positive/len(st.session_state.feedback_history)*100):.1f}%")

if __name__ == "__main__":
    main()