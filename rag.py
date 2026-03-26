import chromadb
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
from openai import OpenAI
import os

# 读取 .env 里的环境变量
load_dotenv()

# 创建 DeepSeek 客户端
deepseek_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 创建临时 Chroma 数据库
chromadb_client = chromadb.EphemeralClient()
chromadb_collection = chromadb_client.get_or_create_collection(name="default")

# 加载中文 embedding 模型：把文本变成向量
embedding_model = SentenceTransformer("shibing624/text2vec-base-chinese")

# 加载重排模型：给检索结果重新打分排序
rerank_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


# 读取文档并按空行切块
def split_into_chunks(doc_file: str) -> List[str]:
    with open(doc_file, 'r', encoding="utf-8") as file:
        text = file.read()
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]


# 把单个文本转成向量
def embed_chunk(chunk: str) -> List[float]:
    embedding = embedding_model.encode(chunk, normalize_embeddings=True)
    return embedding.tolist()


# 把多个文本一起转成向量
def embed_chunks(chunks: List[str]) -> List[List[float]]:
    embeddings = embedding_model.encode(chunks, normalize_embeddings=True)
    return embeddings.tolist()


# 保存文本和向量到 ChromaDB
def save_embedding(chunks: List[str], embeddings: List[List[float]]) -> None:
    ids = [str(i) for i in range(len(chunks))]
    metadatas = [{"text": chunk} for chunk in chunks]

    chromadb_collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=embeddings
    )


# 根据问题检索最相关的 top_k 条文本
def retrieve(query: str, top_k: int) -> List[str]:
    query_embedding = embed_chunk(query)
    results = chromadb_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results["documents"][0]


# 对检索结果重新排序，保留最相关的 top_k 条
def rerank(query: str, retrieved_chunks: List[str], top_k: int) -> List[str]:
    pairs = [(query, chunk) for chunk in retrieved_chunks]
    scores = rerank_model.predict(pairs)

    chunk_with_score_list = list(zip(retrieved_chunks, scores))
    chunk_with_score_list.sort(key=lambda x: x[1], reverse=True)

    return [chunk for chunk, score in chunk_with_score_list[:top_k]]


# 调用 DeepSeek，根据检索到的内容生成答案
def generate(query: str, chunks: List[str]) -> str:
    context = "\n\n".join(chunks)

    system_prompt = f"""
你是一个知识助手，请根据提供的内容回答问题。

用户的问题：
{query}

相关内容：
{context}

请严格基于上述内容作答，不要编造信息。
如果内容中没有答案，请直接说“我无法从提供内容中找到答案”。
"""

    response = deepseek_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )

    return response.choices[0].message.content


# ===== 主流程 ======



# 1. 读取并切分文档
chunks = split_into_chunks("doc.md")

# 2. 文本块转向量
embeddings = embed_chunks(chunks)

# 3. 保存到向量数据库
save_embedding(chunks, embeddings)

# 4. 用户提问
query = "特兰克斯解释了什么？"

# 5. 先检索 5 条相关内容
retrieved_chunks = retrieve(query, 5)

# 6. 再精排，选最相关的 3 条
reranked_chunks = rerank(query, retrieved_chunks, 3)

# 7. 交给大模型生成答案
answer = generate(query, reranked_chunks)

print(answer)