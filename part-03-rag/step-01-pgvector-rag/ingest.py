import os
from pathlib import Path

import psycopg
from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 환경설정 로드
load_dotenv(find_dotenv())

POSTGRES_URL = os.getenv(
    "POSTGRES_URL", "postgresql://ai_user:ai_password@127.0.0.1:5432/ai_lab"
)
WIKI_DIR = Path(__file__).resolve().parents[2] / "data" / "monomarket_wiki"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TABLE_NAME = "monomarket_wiki_chunks"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
VECTOR_SIZE = 384


# 위키 문서 로드 및 메타데이터 추출
def load_wiki_documents() -> list[Document]:
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name, "category": path.stem.split("_")[1]},
        )
        for path in sorted(WIKI_DIR.glob("*.md"))
    ]


# 문서와 질문 접두사를 구분한 e5 임베딩 모델 초기화
def make_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


# pgvector 테이블 초기화 및 청크 적재
def index_documents(
    chunks: list[Document], embeddings: HuggingFaceEmbeddings
) -> PGVectorStore:
    engine_url = POSTGRES_URL.replace("postgresql://", "postgresql+psycopg://", 1)
    engine = PGEngine.from_connection_string(engine_url)
    engine.init_vectorstore_table(
        table_name=TABLE_NAME,
        vector_size=VECTOR_SIZE,
        metadata_columns=[Column("source", "TEXT"), Column("category", "TEXT")],
        overwrite_existing=True,
    )
    store = PGVectorStore.create_sync(
        engine=engine,
        embedding_service=embeddings,
        table_name=TABLE_NAME,
        metadata_columns=["source", "category"],
    )
    store.add_documents(chunks)
    return store


# DB 저장 건수 확인
def count_stored_chunks() -> int:
    with psycopg.connect(POSTGRES_URL) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]


# 샘플 질의로 벡터 검색 확인
def sample_search(store: PGVectorStore, query: str, k: int = 2) -> None:
    print(f"\n[샘플 검색] {query}")
    for idx, doc in enumerate(store.similarity_search(query, k=k), 1):
        snippet = doc.page_content.replace("\n", " ")[:90]
        print(f"{idx}. [{doc.metadata['source']} | {doc.metadata['category']}] {snippet}...")


def main() -> None:
    docs = load_wiki_documents()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    ).split_documents(docs)

    store = index_documents(chunks, make_embeddings())
    total = count_stored_chunks()
    print(f"원본 문서: {len(docs)}건 -> DB 저장 청크: {total}개 (테이블: {TABLE_NAME})")

    sample_search(store, "단순변심 반품 기한과 왕복배송비 기준")


if __name__ == "__main__":
    main()
