"""インデックス処理: PDF を取り込んで ChromaDB に保存する / コレクションを削除する。

RAG の「取り込み（インデックス作成）」段階をまとめたスクリプトです。
PDF からテキストを抽出し、チャンクに分割して ChromaDB に保存します。
埋め込み（ベクトル化）は ChromaDB の既定エンジン（all-MiniLM-L6-v2）が
add 時に自動で実行するため、このコードでは明示的に呼び出しません。

使い方:
    python indexer.py data/sample.pdf   # PDF を取り込む
    python indexer.py --reset           # 取り込み済みの内容を削除する

教材用のため、エラー処理（try/except）は意図的に書いていません。
"""

import os
import sys

import chromadb
from pypdf import PdfReader

# --- 定数（調整可能値はここにまとめる） ---
CHUNK_SIZE = 500          # チャンクの最大文字数
CHUNK_OVERLAP = 50        # 隣接チャンク間で重ねる文字数
# ChromaDB の永続化ディレクトリ（Windows でも安定するよう、このファイルの場所を基準にした絶対パスにする）
CHROMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "documents"  # チャンクを格納するコレクション名


def extract_text(pdf_path: str) -> str:
    """PDF の全ページからテキストを抽出して連結する。"""
    reader = PdfReader(pdf_path)
    return "".join(page.extract_text() for page in reader.pages)


def split_text(text: str) -> list[str]:
    """テキストを CHUNK_SIZE 文字ずつ、CHUNK_OVERLAP 文字を重ねて分割する。"""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def index_pdf(pdf_path: str) -> int:
    """PDF を抽出・分割し、各チャンクを ChromaDB に保存する。保存件数を返す。"""
    text = extract_text(pdf_path)
    chunks = split_text(text)

    source = os.path.basename(pdf_path)
    ids = [f"{source}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    # documents を渡すと、埋め込みは ChromaDB が自動で生成して保存する。
    collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    return len(chunks)


def reset() -> None:
    """documents コレクションを削除して取り込み内容をクリアする。"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    client.delete_collection(name=COLLECTION_NAME)


def main() -> None:
    arg = sys.argv[1]
    if arg == "--reset":
        reset()
        print(f"コレクション {COLLECTION_NAME} を削除しました")
    else:
        count = index_pdf(arg)
        print(f"{os.path.basename(arg)} を {count} チャンク取り込みました")


if __name__ == "__main__":
    main()
