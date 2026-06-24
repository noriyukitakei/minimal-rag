"""チャット処理: 質問に対し ChromaDB を検索し、Gemini で回答を生成して表示する。

RAG の「質問応答」段階をまとめた Streamlit アプリです。
質問を ChromaDB で検索して関連チャンクを取得し（検索）、それを文脈として
Gemini に渡して回答を生成します（生成）。回答とあわせて、根拠となった
参照チャンクも画面に表示します。

使い方:
    streamlit run app.py

事前に環境変数 GEMINI_API_KEY に Gemini API キーを設定してください。
埋め込み（質問のベクトル化）は ChromaDB の既定エンジンが query 時に自動で行います。

教材用のため、エラー処理（try/except）は意図的に書いていません。
"""

import os

import chromadb
import streamlit as st
from google import genai

# --- 定数（調整可能値はここにまとめる） ---
TOP_K = 3                       # 検索で取得する関連チャンク数
# ChromaDB の永続化ディレクトリ（Windows でも安定するよう、このファイルの場所を基準にした絶対パスにする）
CHROMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "documents"   # チャンクを格納するコレクション名
GEMINI_MODEL = "gemini-2.5-flash"  # 回答生成に使う Gemini モデル

PROMPT_TEMPLATE = """あなたは提供された参考文書に基づいて質問に答えるアシスタントです。
以下の参考文書だけを根拠に、日本語で簡潔に回答してください。
参考文書に答えが見つからない場合は「参考文書からは分かりません」と答えてください。

# 参考文書
{contexts}

# 質問
{question}"""


def search(question: str) -> list[dict]:
    """質問で ChromaDB を検索し、関連チャンク上位 TOP_K 件を返す。"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    # query_texts を渡すと、質問の埋め込みは ChromaDB が自動で生成して検索する。
    results = collection.query(query_texts=[question], n_results=TOP_K)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    return [
        {"text": doc, "source": meta["source"], "chunk_index": meta["chunk_index"]}
        for doc, meta in zip(documents, metadatas)
    ]


def build_prompt(question: str, contexts: list[dict]) -> str:
    """検索したチャンクを文脈に埋め込み、Gemini へ渡すプロンプトを組み立てる。"""
    joined = "\n---\n".join(c["text"] for c in contexts)
    return PROMPT_TEMPLATE.format(contexts=joined, question=question)


def generate_answer(question: str, contexts: list[dict]) -> str:
    """検索したチャンクを文脈として、Gemini で回答を生成する。"""
    client = genai.Client()  # 環境変数 GEMINI_API_KEY を自動で読み込む
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=build_prompt(question, contexts),
    )
    return response.text


# --- Streamlit 画面（SCR-01: 質問・回答画面） ---
st.title("Simple RAG デモ")

# 会話履歴を session_state に保持する（Streamlit は質問のたびに再実行されるため）
if "messages" not in st.session_state:
    st.session_state.messages = []

# これまでの会話をすべて表示する
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if question := st.chat_input("質問を入力してください"):
    # ユーザーの質問を履歴に追加して表示する
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # ① 検索 → ② 回答生成
    contexts = search(question)
    print("検索結果:", contexts)  # デバッグ用に検索結果をコンソールに出力
    answer = generate_answer(question, contexts)
    print("生成された回答:", answer)  # デバッグ用に生成された回答をコンソールに出力

    # 回答を履歴に追加して表示する
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
