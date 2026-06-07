# RAG 知识库问答系统

一个极简的 RAG（检索增强生成）系统，用 Python + ChromaDB + DeepSeek API 实现。

## 原理

RAG = Retrieval Augmented Generation（检索增强生成）

```
用户提问 → 检索相关文档 → 把文档+问题一起发给大模型 → 得到基于资料的准确回答
```

## 技术栈

- Python 3.10+
- ChromaDB（本地向量数据库，零配置）
- DeepSeek API（embedding + chat）
- 纯手写，不依赖 LangChain 等框架

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 获取 API Key

去 [DeepSeek 开放平台](https://platform.deepseek.com) 注册，拿到 API Key，填到 `main.py` 的 `DEEPSEEK_API_KEY` 变量里。

### 3. 运行

```bash
python main.py
```

第一次运行会提示你输入一个 txt 文档路径，系统会把文档切片、向量化、存入知识库。

之后就可以随意提问了！

### 4. 示例

```bash
# 喂入文档
知识库是空的！请输入要喂的文档路径（txt文件）：docs/租房政策.txt

# 提问
你的问题：刚毕业的大学生能申请公租房吗？
📚 回答：（根据文档内容准确回答）
```

## 项目结构

```
rag-project/
├── main.py            # 主程序（200行，注释齐全）
├── requirements.txt   # 依赖
├── chroma_db/         # 向量数据库（自动生成）
└── README.md
```
