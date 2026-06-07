"""
RAG 知识库问答系统 —— 极简版
原理：把文档存起来 → 找到相关内容 → 喂给大模型回答
"""

import os
import chromadb
from openai import OpenAI

# ========== 配置区 ==========
# 用 DeepSeek 的 API（兼容 OpenAI 格式）
# 去 https://platform.deepseek.com 注册 拿一个 API Key
DEEPSEEK_API_KEY = "sk-你的key填这里"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# 初始化 OpenAI 客户端（指向 DeepSeek）
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

# 初始化 ChromaDB（本地向量数据库，数据存在 rag-project/chroma_db/ 下面）
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="my_knowledge_base")


# ========== 第1步：文档切片 ==========
def split_text(text, chunk_size=500, overlap=50):
    """
    把长文本切成小块。
    为什么要切？因为大模型一次能读的字数有限，
    而且小块检索更精准。
    
    chunk_size: 每块多少字
    overlap: 相邻两块重叠多少字（防止一句话被从中间切开）
    """
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i : i + chunk_size]
        if chunk:
            chunks.append(chunk)
    return chunks


# ========== 第2步：把文本块存成向量 ==========
def store_documents(file_path):
    """
    读取一个文本文件 → 切片 → 转成向量 → 存入 ChromaDB
    
    "向量"是什么？就是数学上把文字转成一串数字，
    意思相近的句子，向量也相近，方便后面检索。
    """
    # 读文件
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # 切片
    chunks = split_text(text)
    print(f"文档切成了 {len(chunks)} 块")
    
    # 把每一块转成向量（调 DeepSeek 的 embedding API）
    for i, chunk in enumerate(chunks):
        response = client.embeddings.create(
            model="text-embedding-3-small",  # DeepSeek 暂不支持自己的 embedding，用 OpenAI 的
            input=chunk,
        )
        embedding = response.data[0].embedding  # 这就是"向量"——一串浮点数
        
        # 存入 ChromaDB
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk],  # 原始文本也存一份，检索时直接用
        )
    
    print(f"存好了 {len(chunks)} 条知识")


# ========== 第3步：检索 ==========
def retrieve(query, top_k=3):
    """
    根据问题，从知识库里找到最相关的 top_k 段文本。
    
    原理：
    1. 把问题也转成向量
    2. 跟库里所有向量做相似度计算
    3. 返回最相似的几段
    """
    # 问题转向量
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query,
    )
    query_embedding = response.data[0].embedding
    
    # 在 ChromaDB 里搜索
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    
    return results["documents"][0]  # 返回最相关文本块的列表


# ========== 第4步：生成回答 ==========
def ask(query):
    """
    检索 + 生成，完整的 RAG 问答流程。
    先把相关的资料找出来，作为"参考资料"附在 prompt 里，
    让大模型根据资料回答，而不是瞎编。
    """
    # 先检索
    relevant_docs = retrieve(query)
    context = "\n\n---\n\n".join(relevant_docs)
    
    # 构造 prompt
    system_prompt = "你是一个知识助手。请严格根据下面提供的参考资料回答问题。如果资料里没有相关信息，就说'根据现有资料无法回答'，不要瞎编。"
    user_prompt = f"""参考资料：
{context}

问题：{query}

请根据以上资料回答："""
    
    # 调用大模型
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,  # 低温度，减少随机性，回答更严谨
    )
    
    return response.choices[0].message.content


# ========== 主程序 ==========
if __name__ == "__main__":
    # 先检查有没有存好的知识库
    existing = collection.count()
    
    if existing == 0:
        # 知识库是空的，需要先喂文档
        doc_path = input("知识库是空的！请输入要喂的文档路径（txt文件）：").strip()
        if os.path.exists(doc_path):
            store_documents(doc_path)
        else:
            print("文件不存在，退出")
            exit()
    
    print(f"\n知识库已有 {collection.count()} 条记录，可以开始提问了！\n")
    print("输入 'quit' 退出\n")
    
    # 问答循环
    while True:
        query = input("你的问题：").strip()
        if query.lower() == "quit":
            print("拜拜～")
            break
        if not query:
            continue
        
        print("正在检索并生成回答...")
        answer = ask(query)
        print(f"\n📚 回答：{answer}\n")
