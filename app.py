import streamlit as st

st.set_page_config(
    page_title="医疗RAG系统",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 医疗检索增强生成系统")
st.subheader("基于Milvus Lite的医疗问答系统")

st.success("✅ 环境配置成功！")
st.info("系统状态：准备中")

# 侧边栏
with st.sidebar:
    st.header("系统设置")
    st.write("版本: 1.0.0")
    st.write("作者: 你的名字")
    
    if st.button("测试系统"):
        st.success("系统测试通过！")
    
    st.divider()
    st.caption("一个基于Milvus Lite的医疗RAG系统")

# 主界面
tab1, tab2, tab3 = st.tabs(["系统介绍", "数据状态", "开始使用"])

with tab1:
    st.header("系统介绍")
    st.write("""
    这是一个医疗领域的检索增强生成系统，具有以下功能：
    
    1. **医疗文档处理**：支持HTML格式的医疗文档预处理
    2. **智能检索**：基于Milvus Lite向量数据库的语义检索
    3. **智能回答**：结合检索结果生成专业医疗回答
    4. **可视化界面**：Streamlit提供的友好交互界面
    """)

with tab2:
    st.header("数据状态")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("向量数据库", "未连接", delta=None)
    
    with col2:
        st.metric("医疗文档", "0", delta=None)
    
    with col3:
        st.metric("系统状态", "待初始化", delta=None)

with tab3:
    st.header("开始使用")
    
    question = st.text_input("请输入医疗问题：", placeholder="例如：糖尿病的症状有哪些？")
    
    if st.button("提交问题", type="primary"):
        if question:
            st.info(f"问题已提交：{question}")
            st.write("（系统功能开发中...）")
        else:
            st.warning("请输入问题")

st.divider()
st.caption("© 2024 医疗RAG系统 | 实验项目")