import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_postgres import PGEngine, PGVectorStore
from sentence_transformers import CrossEncoder

# 환경설정 로드
load_dotenv(find_dotenv())

POSTGRES_URL = os.getenv(
    "POSTGRES_URL", "postgresql://ai_user:ai_password@127.0.0.1:5432/ai_lab"
)
BASE_URL = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1")
API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local-dev-key")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TABLE_NAME = "monomarket_wiki_chunks"
LLM_MODEL = "smart"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "제공된 [근거 문서]의 모든 문서를 빠짐없이 확인해 한국어로 간결하게 답하라. "
        "각 문서의 출처, 수치, 기간, 조건을 혼동하지 말고 정확히 인용하며, "
        "근거 문서에 답이 있으면 답변 끝에 `[출처: 파일명]`을 표기하라. "
        "[근거 문서]에 없는 내용은 추측하지 말고 출처 표기 없이 '문서에서 확인 불가'로 명시하라.",
    ),
    ("human", "[근거 문서]\n{context}\n\n[질문]\n{question}"),
])

# 카테고리 사전 필터 4건과 필터 없는 대조군 1건
TEST_CASES = [
    (
        {"category": "promo"},
        "일반 회원도 단순변심 왕복배송비 6,000원을 면제받을 수 있는 기획전 무료 반품 우대 조건과 운영 기간은 무엇인가요?",
    ),
    (
        {"category": "seller"},
        "노르딕리빙과 한빛테크의 출고 물류센터 위치와 B2B 기업 단체 주문 최소 수량은 각각 어떻게 되나요?",
    ),
    (
        {"category": "policy"},
        "쿠팡·네이버·11번가 등 타사 오픈마켓 주문 건의 환불 가능 여부와 제주·도서산간 단순변심 반품 왕복배송비, 고객센터 운영시간은?",
    ),
    (
        {"category": "product"},
        "한빛 에어독 65W GaN 멀티충전기(HT-65G)의 판매가·포트 사양과 초기 불량 보증·반품 규정은 어떻게 되나요?",
    ),
    (
        None,
        "모노플러스 유료 멤버십의 월 이용요금과 적립률, 그리고 무료 반품 쿠폰이 제외되는 반품 불가 예외 2종은 무엇인가요?",
    ),
]


# 벡터 저장소 연결
def make_store() -> PGVectorStore:
    engine_url = POSTGRES_URL.replace("postgresql://", "postgresql+psycopg://", 1)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )
    return PGVectorStore.create_sync(
        engine=PGEngine.from_connection_string(engine_url),
        embedding_service=embeddings,
        table_name=TABLE_NAME,
        metadata_columns=["source", "category"],
    )


# LLM 클라이언트 생성
def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.0,
        max_tokens=512,
    )


# 검색 청크에 번호와 출처를 붙여 컨텍스트 생성
def format_context(docs: list[Document]) -> str:
    return "\n---\n".join(
        f"[문서 {idx} | 출처: {doc.metadata['source']}]\n{doc.page_content}"
        for idx, doc in enumerate(docs, 1)
    )


# 근거 문서 기반 답변 생성
def ask_grounded(chain: Runnable, question: str, docs: list[Document]) -> str:
    return chain.invoke({"context": format_context(docs), "question": question}).content.strip()


# 메타데이터 사전 필터링과 CrossEncoder 2단계 리랭킹
def retrieve_and_rerank(
    store: PGVectorStore,
    reranker: CrossEncoder,
    query: str,
    cat_filter: dict | None = None,
    k: int = 15,
    top_k: int = 4,
) -> list[tuple[Document, float]]:
    # 1단계: pgvector에서 메타데이터 필터를 적용해 후보 청크 확보
    candidates = store.similarity_search(query, k=k, filter=cat_filter)
    if not candidates:
        return []

    # 2단계: CrossEncoder로 질문과 문서의 관련도를 재채점해 상위 청크 선별
    ranked = reranker.rank(
        query, [doc.page_content for doc in candidates], top_k=top_k
    )
    return [(candidates[item["corpus_id"]], float(item["score"])) for item in ranked]


# 검색 청크와 생성 답변 출력
def print_stage(
    title: str, items: list[tuple[Document, float | None]], answer: str
) -> None:
    print(f"\n[{title}]")
    for rank, (doc, score) in enumerate(items, 1):
        score_str = "-" if score is None else f"{score:.4f}"
        snippet = " ".join(doc.page_content.split())
        if len(snippet) > 65:
            snippet = snippet[:65] + "..."
        print(
            f"  {rank}. {doc.metadata['source']} ({doc.metadata['category']}) "
            f"| 점수: {score_str}"
        )
        print(f"     {snippet}")
    print("  답변:")
    for line in answer.splitlines():
        print(f"    {line}")


def main() -> None:
    store = make_store()
    chain = PROMPT | make_llm()
    reranker = CrossEncoder(RERANKER_MODEL)

    for idx, (cat_filter, query) in enumerate(TEST_CASES, 1):
        base_docs = store.similarity_search(query, k=4)
        base_answer = ask_grounded(chain, query, base_docs)

        reranked = retrieve_and_rerank(
            store, reranker, query, cat_filter=cat_filter, k=15, top_k=4
        )
        reranked_docs = [doc for doc, _ in reranked]
        reranked_answer = ask_grounded(chain, query, reranked_docs)

        filter_label = cat_filter["category"] if cat_filter else "없음 (전체 검색)"
        print(f"\n[질문 {idx}/{len(TEST_CASES)}] 필터: {filter_label}")
        print(f"Q: {query}")

        print_stage(
            "Before | 기본 벡터 Top-4", [(doc, None) for doc in base_docs], base_answer
        )
        print_stage(
            "After  | 필터 + CrossEncoder 리랭킹 Top-4", reranked, reranked_answer
        )


if __name__ == "__main__":
    main()
