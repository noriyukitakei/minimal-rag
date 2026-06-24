"""RAG 評価: RAGAS を使って、この RAG が生成した回答の品質を評価する簡易スクリプト。

評価用の質問と模範解答（同梱 sample.pdf「RAG の解説」に基づく）を用意し、
各質問で本 RAG（ChromaDB 検索 → Gemini 回答生成）を実行して、その結果を
RAGAS のメトリクスで採点します。

評価メトリクス:
- Faithfulness        … 回答が検索した文書に忠実か（根拠のない主張をしていないか）
- ResponseRelevancy   … 回答が質問にちゃんと答えているか
- ContextPrecision    … 検索した文書のうち、回答に役立つものが上位に来ているか
- ContextRecall       … 模範解答に必要な情報を検索できているか

判定用の LLM と埋め込みには Gemini を使います。

事前準備:
    pip install -r requirements-eval.txt
    export GEMINI_API_KEY="あなたのAPIキー"
    python indexer.py data/sample.pdf   # 先に sample.pdf を取り込んでおく

使い方:
    python evaluate.py

教材用のため、エラー処理（try/except）は意図的に書いていません。
"""

import os

import chromadb
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

# --- 定数（app.py と同じ設定にそろえる） ---
TOP_K = 3
CHROMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "documents"
GEMINI_MODEL = "gemini-2.5-flash"            # 回答生成・採点に使う Gemini モデル
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"  # 採点で使う Gemini 埋め込みモデル

# GEMINI_API_KEY / GOOGLE_API_KEY のどちらでも受け付ける
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

PROMPT_TEMPLATE = """あなたは提供された参考文書に基づいて質問に答えるアシスタントです。
以下の参考文書だけを根拠に、日本語で簡潔に回答してください。
参考文書に答えが見つからない場合は「参考文書からは分かりません」と答えてください。

# 参考文書
{contexts}

# 質問
{question}"""

# --- 評価用データセット（質問と模範解答）。同梱 sample.pdf の内容に基づく ---
EVAL_DATA = [
    {
        "question": "RAG とは何ですか？",
        "reference": "RAG とは、大規模言語モデルが回答を生成する際に、外部の文書から"
        "関連する情報を検索し、その情報を文脈として与えたうえで回答させる仕組みです。",
    },
    {
        "question": "チャンク分割とは何ですか？",
        "reference": "チャンク分割とは、長い文書を検索しやすい小さな単位に区切る処理です。",
    },
    {
        "question": "埋め込み（エンベディング）とは何ですか？",
        "reference": "埋め込みとは、文章を意味を表す数値のベクトルに変換する処理です。"
        "意味が近い文章どうしはベクトル空間上で近くに配置されます。",
    },
    {
        "question": "ベクトル検索で取り出すチャンクの件数 k はいくつですか？",
        "reference": "k は 3 です。質問に対して関連度の高い 3 件のチャンクを取得します。",
    },
    {
        "question": "RAG の利点は何ですか？",
        "reference": "モデルを再学習しなくても、検索対象の文書を差し替えるだけで回答の根拠を"
        "更新できる点です。また、根拠となったチャンクを提示でき、妥当性を確認しやすくなります。",
    },
]


def search(question: str) -> list[str]:
    """質問で ChromaDB を検索し、関連チャンクの本文を TOP_K 件返す。"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    results = collection.query(query_texts=[question], n_results=TOP_K)
    return results["documents"][0]


def generate_answer(question: str, contexts: list[str]) -> str:
    """検索したチャンクを文脈として、Gemini で回答を生成する。"""
    client = genai.Client(api_key=API_KEY)
    prompt = PROMPT_TEMPLATE.format(contexts="\n---\n".join(contexts), question=question)
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text


def main() -> None:
    # 各質問で RAG を実行し、RAGAS の評価サンプルを組み立てる
    samples = []
    for item in EVAL_DATA:
        contexts = search(item["question"])
        answer = generate_answer(item["question"], contexts)
        samples.append({
            "user_input": item["question"],
            "retrieved_contexts": contexts,
            "response": answer,
            "reference": item["reference"],
        })
    dataset = EvaluationDataset.from_list(samples)

    # 採点に使う Gemini（判定 LLM と埋め込み）を RAGAS 用にラップする
    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=API_KEY)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL, google_api_key=API_KEY)
    )

    # Gemini 無料枠のレート制限（10リクエスト/分）対策。
    # 同時実行を 1 に絞ってバーストを避け、429 はリトライで吸収する。
    run_config = RunConfig(max_workers=1, timeout=300, max_retries=15, max_wait=120)

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    print(result)


if __name__ == "__main__":
    main()
