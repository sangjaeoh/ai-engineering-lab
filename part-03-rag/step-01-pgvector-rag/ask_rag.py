import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_postgres import PGEngine, PGVectorStore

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

# 문서 내 질문 2건, 문서 외 질문 1건
QUESTIONS = [
    "프레시테이블의 출고 마감 시간과 신선식품 단순변심 반품 규정은 어떻게 되나요?",
    "2026 겨울 홈카페 기획전의 공식 쿠폰 할인 혜택과 노르딕리빙 무료 반품 우대 내용은 무엇인가요?",
    "모노마켓 오프라인 플래그십 스토어의 강남점 주소와 주차 요금은 얼마인가요?",
]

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


def main() -> None:
    store = make_store()
    chain = PROMPT | make_llm()

    for idx, query in enumerate(QUESTIONS, 1):
        docs = store.similarity_search(query, k=4)
        sources = list(dict.fromkeys(doc.metadata["source"] for doc in docs))
        answer = ask_grounded(chain, query, docs)

        print(f"\n[질문 {idx}] {query}")
        print(f"검색 출처: {', '.join(sources)}")
        print(f"답변:\n{answer}")


if __name__ == "__main__":
    main()
