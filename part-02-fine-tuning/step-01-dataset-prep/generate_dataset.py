import json
import os
import random
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# 환경설정 로드
load_dotenv(find_dotenv())

BASE_URL = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1")
API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local-dev-key")

BASE_DIR = Path(__file__).resolve().parent
POLICY_PATH = BASE_DIR / "policies.yaml"
DATA_DIR = BASE_DIR.parent / "data"

# 학습과 추론에 공통으로 쓰는 최소 시스템 프롬프트
SYSTEM_PROMPT = "당신은 이커머스 쇼핑몰 모노마켓의 고객센터 AI 상담원입니다."

GEN_SYSTEM = (
    "당신은 쇼핑몰 '모노마켓'에 문의하는 실제 한국인 고객 역할입니다. "
    "상담원 말투('고객님', '고객센터입니다', 'Qwen')를 절대 쓰지 말고, "
    "주어진 주제에 맞는 서로 다른 고객 문의 7문장을 작성하세요. "
    "정중한 질문, 급한 채팅체, 구어체, 줄임말, 상황 설명형을 고루 섞되 "
    "반드시 한국어만 사용하고 한자, 중국어, 영어 문장은 금지합니다."
)

# 품질 필터 규칙
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
HANGUL_RE = re.compile(r"[가-힣]")
LOWER_EN_RE = re.compile(r"[a-z]{3,}")
BANNED = ("qwen", "고객님", "고객센터입니다", "안내 불가", "안내가 불가")


# 응답 형식 정의
class QueryBatch(BaseModel):
    queries: list[str] = Field(description="서로 다른 실제 고객의 한국어 문의 7문장")


# 정책 시트 로드
def load_policies(path: Path = POLICY_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# LLM 클라이언트 생성
def make_llm(model: str = "smart", temperature: float = 0.65) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=temperature,
    )


# 고객 문의 품질 검증
def is_valid_query(text: str) -> bool:
    lowered = text.lower()
    return (
        len(text) >= 8
        and bool(HANGUL_RE.search(text))
        and not CJK_RE.search(text)
        and not LOWER_EN_RE.search(text)
        and not any(word in lowered for word in BANNED)
    )


# 정책 시트로 3줄 표준 답변 조립
def build_answer(policy: dict) -> str:
    return (
        f"[처리유형] {policy['category']}\n"
        f"[고객 안내] {policy['guide']}\n"
        f"[다음 단계] {policy['next_step']}"
    )


# 정책별 고객 문의 생성
def generate_queries(llm: Any, policy: dict, seen: set[str], progress: str) -> list[str]:
    human_prompt = (
        f"문의 주제: {policy['topic']}\n"
        f"참고 고객 말투 예시: {' / '.join(policy['examples'])}\n"
        "위 예시를 그대로 베끼지 말고, 같은 주제의 새로운 한국어 고객 문의 7개를 "
        "다양한 상황과 말투로 생성하세요."
    )

    queries = []
    for attempt in range(2):
        try:
            batch = llm.invoke([("system", GEN_SYSTEM), ("human", human_prompt)])
            for raw in batch.queries:
                query = " ".join(raw.strip().split())
                if not is_valid_query(query) or query in seen:
                    continue
                seen.add(query)
                queries.append(query)
                if len(queries) == 7:
                    break
            if len(queries) >= 6:
                break
        except Exception as err:
            print(f"{progress} {policy['id']} 재시도({attempt + 1}): {err}", flush=True)

    return queries


# ChatML 대화 형식으로 변환
def to_chat_row(query: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": answer},
        ]
    }


# 셔플 후 train/valid 분할 저장
def save_dataset(rows: list[dict], data_dir: Path = DATA_DIR) -> tuple[int, int]:
    shuffled = list(rows)
    random.Random(42).shuffle(shuffled)
    split = int(len(shuffled) * 0.9)

    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, subset in (("train.jsonl", shuffled[:split]), ("valid.jsonl", shuffled[split:])):
        body = "\n".join(json.dumps(row, ensure_ascii=False) for row in subset) + "\n"
        (data_dir / filename).write_text(body, encoding="utf-8")

    return split, len(shuffled) - split


def main() -> None:
    policies = load_policies()
    llm = make_llm().with_structured_output(QueryBatch)

    seen = set()
    rows = []

    for idx, policy in enumerate(policies, 1):
        progress = f"[{idx:02d}/{len(policies)}]"
        answer = build_answer(policy)
        queries = generate_queries(llm, policy, seen, progress)
        rows.extend(to_chat_row(query, answer) for query in queries)
        print(
            f"{progress} {policy['id']} ({policy['category']}): "
            f"+{len(queries)}건 (누적 {len(rows)}건)",
            flush=True,
        )

    if not rows:
        raise SystemExit(
            "생성된 데이터가 없습니다. LiteLLM Proxy 실행 상태와 .env 설정을 확인하세요."
        )

    train_count, valid_count = save_dataset(rows)
    print(f"완료 -> train: {train_count}건, valid: {valid_count}건 (총 {len(rows)}건)")


if __name__ == "__main__":
    main()
