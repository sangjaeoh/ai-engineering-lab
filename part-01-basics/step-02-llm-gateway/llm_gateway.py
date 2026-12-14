import os

from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# 환경설정 로드
load_dotenv(find_dotenv())

BASE_URL = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1")
API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local-dev-key")


# 응답 형식 정의
class ConceptCard(BaseModel):
    term: str = Field(description="기술 용어")
    analogy: str = Field(description="이해하기 쉬운 비유 한 문장")
    key_benefit: str = Field(description="가장 큰 장점 한 문장")
    keywords: list[str] = Field(description="키워드 3개", min_length=3, max_length=3)


# LLM 클라이언트 생성
def make_llm(model: str, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=temperature,
    )


# 모델별 호출 및 폴백 확인
def demo_fallback() -> None:
    prompt = "LiteLLM Proxy의 역할을 한 문장으로 설명해줘."
    for alias in ("local", "smart"):
        res = make_llm(alias, temperature=0.2).invoke(prompt)
        served_by = res.response_metadata.get("model_name", "unknown")
        print(f"[{alias} -> {served_by}] {res.content.strip()}")


# 정해진 형식으로 응답 받기
def demo_structured_output() -> None:
    llm = make_llm("smart", temperature=0.0).with_structured_output(ConceptCard)
    card = llm.invoke("LiteLLM Proxy를 설명하는 카드를 한국어로 작성해줘.")
    print(card.model_dump_json(indent=2))


if __name__ == "__main__":
    demo_fallback()
    demo_structured_output()
