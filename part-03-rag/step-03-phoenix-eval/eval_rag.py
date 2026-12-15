import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_postgres import PGEngine, PGVectorStore
from openinference.instrumentation import (
    Document as TraceDocument,
    OITracer,
    TracerProvider,
    get_reranker_attributes,
    get_retriever_attributes,
    using_metadata,
)
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.trace import StatusCode
from phoenix.otel import register
from sentence_transformers import CrossEncoder

# 환경설정 로드
load_dotenv(find_dotenv())

POSTGRES_URL = os.getenv(
    "POSTGRES_URL", "postgresql://ai_user:ai_password@127.0.0.1:5432/ai_lab"
)
BASE_URL = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1")
API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local-dev-key")
PHOENIX_URL = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006")
PHOENIX_PROJECT = os.getenv("PHOENIX_PROJECT_NAME", "monomarket-ai-lab")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TABLE_NAME = "monomarket_wiki_chunks"
LLM_MODEL = "smart"
TOP_K = 4
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 15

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

# 카테고리 필터 4건과 필터 없는 대조군 1건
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


# 문서와 질문 접두사를 구분한 e5 임베딩 모델 초기화
def make_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


# 벡터 저장소 연결
def make_store() -> PGVectorStore:
    engine_url = POSTGRES_URL.replace("postgresql://", "postgresql+psycopg://", 1)
    return PGVectorStore.create_sync(
        engine=PGEngine.from_connection_string(engine_url),
        embedding_service=make_embeddings(),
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


# 메타데이터 필터를 적용한 벡터 검색
def retrieve(
    store: PGVectorStore,
    query: str,
    k: int = TOP_K,
    cat_filter: dict | None = None,
) -> list[Document]:
    return store.similarity_search(query, k=k, filter=cat_filter)


# CrossEncoder로 후보 청크 재채점
def rerank(
    reranker: CrossEncoder,
    query: str,
    candidates: list[Document],
    top_k: int = TOP_K,
) -> list[tuple[Document, float]]:
    ranked = reranker.rank(
        query, [doc.page_content for doc in candidates], top_k=top_k
    )
    return [(candidates[item["corpus_id"]], float(item["score"])) for item in ranked]


# Phoenix 트레이서 등록과 LangChain 자동 계측
def setup_phoenix() -> tuple[TracerProvider, OITracer]:
    endpoint = f"{PHOENIX_URL.rstrip('/').removesuffix('/v1/traces')}/v1/traces"
    tp = register(
        project_name=PHOENIX_PROJECT,
        endpoint=endpoint,
        protocol="http/protobuf",
        batch=False,
        auto_instrument=False,
        verbose=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=tp)
    return tp, tp.get_tracer(__name__)


# LangChain 문서를 OpenInference 스팬 문서 형식으로 변환
def to_trace_doc(doc: Document, score: float | None = None) -> TraceDocument:
    item: TraceDocument = {"content": doc.page_content, "metadata": doc.metadata}
    if doc.id is not None:
        item["id"] = doc.id
    if score is not None:
        item["score"] = score
    return item


# 검색과 리랭킹 단계에 OpenInference 스팬 기록
def retrieve_and_rerank(
    store: PGVectorStore,
    reranker: CrossEncoder,
    query: str,
    tracer: OITracer,
    cat_filter: dict | None = None,
    k: int = CANDIDATE_K,
    top_k: int = TOP_K,
) -> list[tuple[Document, float]]:
    with tracer.start_as_current_span(
        "vector_search", openinference_span_kind="retriever"
    ) as span:
        span.set_input(query)
        candidates = retrieve(store, query, k=k, cat_filter=cat_filter)
        candidate_docs = [to_trace_doc(doc) for doc in candidates]
        span.set_attributes(get_retriever_attributes(documents=candidate_docs))
        span.set_status(StatusCode.OK)

    if not candidates:
        return []

    with tracer.start_as_current_span(
        "cross_encoder_rerank", openinference_span_kind="reranker"
    ) as span:
        span.set_attributes(
            get_reranker_attributes(
                query=query,
                model_name=RERANKER_MODEL,
                top_k=top_k,
                input_documents=candidate_docs,
            )
        )
        results = rerank(reranker, query, candidates, top_k=top_k)
        span.set_attributes(
            get_reranker_attributes(
                output_documents=[
                    to_trace_doc(doc, score) for doc, score in results
                ]
            )
        )
        span.set_status(StatusCode.OK)

    return results


# 요청 단위 루트 스팬으로 RAG 흐름 기록
def run_rag(
    store: PGVectorStore,
    chain: Runnable,
    query: str,
    reranker: CrossEncoder,
    tracer: OITracer,
    cat_filter: dict | None = None,
) -> tuple[list[tuple[Document, float]], str]:
    metadata = {"category_filter": (cat_filter or {}).get("category") or "none"}
    with (
        using_metadata(metadata),
        tracer.start_as_current_span(
            "rag_query", openinference_span_kind="chain"
        ) as span,
    ):
        span.set_input(query)
        reranked = retrieve_and_rerank(
            store, reranker, query, tracer, cat_filter=cat_filter
        )
        answer = ask_grounded(chain, query, [doc for doc, _ in reranked])
        span.set_output(answer)
        span.set_status(StatusCode.OK)
    return reranked, answer


# 질문별 검색 결과와 답변 출력
def print_result(
    idx: int,
    total: int,
    query: str,
    reranked: list[tuple[Document, float]],
    answer: str,
    cat_filter: dict | None = None,
) -> None:
    filter_label = (cat_filter or {}).get("category") or "없음"
    print(f"\n[질문 {idx}/{total}] 필터: {filter_label}")
    print(f"Q: {query}")
    if not reranked:
        print("  검색된 문서 없음")
    for rank, (doc, score) in enumerate(reranked, 1):
        print(
            f"  {rank}. {doc.metadata['source']} ({doc.metadata['category']}) "
            f"| 점수: {score:.4f}"
        )
    print("답변:")
    for line in answer.splitlines():
        print(f"  {line}")


def main() -> None:
    tp, tracer = setup_phoenix()
    try:
        store = make_store()
        chain = PROMPT | make_llm()
        reranker = CrossEncoder(RERANKER_MODEL)

        for idx, (cat_filter, query) in enumerate(TEST_CASES, 1):
            reranked, answer = run_rag(
                store, chain, query, reranker, tracer, cat_filter=cat_filter
            )
            print_result(idx, len(TEST_CASES), query, reranked, answer, cat_filter=cat_filter)
    finally:
        LangChainInstrumentor().uninstrument()
        tp.shutdown()


if __name__ == "__main__":
    main()
