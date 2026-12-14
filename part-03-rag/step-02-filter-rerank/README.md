<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="RAG 메타데이터 필터링과 2단계 리랭킹 파이프라인: PostgreSQL pgvector에서 category 메타데이터로 검색 범위를 좁히고 multilingual-e5-small로 후보 15건을 조회한 뒤 BAAI/bge-reranker-v2-m3 CrossEncoder로 상위 4건을 재정렬해 LiteLLM 근거 기반 답변을 생성합니다.">
</p>

# RAG 메타데이터 필터링과 리랭킹

[Step 01](../step-01-pgvector-rag/README.md)의 기본 `pgvector` RAG에 메타데이터 사전 필터링과 CrossEncoder 리랭킹을 적용한 실습입니다. [rerank_rag.py](./rerank_rag.py)는 같은 질문 5건을 기본 벡터 검색(Before)과 필터링 후 2단계 리랭킹(After)으로 나란히 실행해 검색 청크와 답변 차이를 비교합니다.

## 왜 리랭킹을 적용하는가

기본 벡터 검색은 질문과 문서를 각각 독립적으로 임베딩(Bi-Encoder)해 유사도를 계산합니다. 속도는 빠르지만 키워드가 겹치는 다른 카테고리 문서가 상위에 섞이거나, 질문과 청크 사이의 세부 문맥 일치도를 놓치기 쉽습니다.

이 스텝에서는 검색을 두 단계로 나눕니다. 먼저 `pgvector`의 `category` 컬럼으로 검색 범위를 좁히고 후보 15건(`k=15`)을 넉넉히 가져온 뒤, `BAAI/bge-reranker-v2-m3` CrossEncoder로 질문과 각 청크를 함께 평가해 상위 4건(`top_k=4`)만 LLM에 전달합니다.

## 동작 구조

<p align="center">
  <img src="./assets/pipeline.svg" width="100%" alt="rerank_rag.py 비교 파이프라인: Before 경로는 filter=None과 k=4로 similarity_search를 호출해 format_context와 ask_grounded로 바로 답변을 생성하고, After 경로는 retrieve_and_rerank에서 category 필터, multilingual-e5-small 후보 15건 조회, BAAI/bge-reranker-v2-m3 CrossEncoder 상위 4건 재정렬, ask_grounded 생성의 4단계로 처리합니다.">
</p>

- **STEP 01 사전 필터링**: `category` 조건(`filter=cat_filter`)으로 검색 대상 청크를 먼저 좁힙니다.
- **STEP 02 1차 후보 검색**: `multilingual-e5-small` 벡터 유사도로 `pgvector`에서 후보 15건(`k=15`)을 확보합니다.
- **STEP 03 2차 리랭킹**: `retrieve_and_rerank()`가 `BAAI/bge-reranker-v2-m3` CrossEncoder로 질문과 후보 청크를 함께 재채점해 상위 4건(`top_k=4`)을 선별합니다.
- **STEP 04 근거 기반 비교**: `ask_grounded()`가 필터 없는 기본 검색(Before, `k=4`)과 리랭킹 결과(After, `top_k=4`)로 각각 출처 포함 답변을 생성해 나란히 비교합니다.

## 실행 방법

Python 3.11 이상, `uv`, Docker(`infra/docker-compose.yml`의 `rag` 프로필), 그리고 [Step 01](../step-01-pgvector-rag/README.md) 색인이 필요합니다.

```bash
# 1. 루트 환경설정 파일 생성
cp .env.example .env

# 2. PostgreSQL(pgvector)과 LiteLLM Proxy 시작
docker compose -f infra/docker-compose.yml --env-file .env --profile rag up -d

# 3. 의존성 설치 및 색인(미적재 시)
cd part-03-rag
uv sync
uv run python step-01-pgvector-rag/ingest.py

# 4. 필터링 + 리랭킹 Before/After 비교 실행
uv run python step-02-filter-rerank/rerank_rag.py
```

> [!NOTE]
> 처음 실행하면 Hugging Face에서 `intfloat/multilingual-e5-small`과 `BAAI/bge-reranker-v2-m3` 가중치를 로컬 캐시로 내려받습니다.

<details>
<summary>출력 형식 예시 보기</summary>

Before 단계는 리랭킹 점수가 없으므로 `-`로 표기되며, After 단계는 CrossEncoder 점수가 소수점 넷째 자리까지 함께 표시됩니다.

```text
[질문 1/5] 필터: promo
Q: 일반 회원도 단순변심 왕복배송비 6,000원을 면제받을 수 있는 기획전 무료 반품 우대 조건과 운영 기간은 무엇인가요?

[Before | 기본 벡터 Top-4]
  1. <source> (<category>) | 점수: -
     <청크 앞 65자 미리보기>...
  답변:
    <근거 문서 기반 생성 답변>

[After  | 필터 + CrossEncoder 리랭킹 Top-4]
  1. <source> (<category>) | 점수: 0.xxxx
     <청크 앞 65자 미리보기>...
  답변:
    <재정렬 문서 기반 생성 답변>
```

</details>

## 주요 설정

### 모델 및 검색 파라미터

| 상수 / 옵션 | 설정값 | 역할 |
| --- | --- | --- |
| `TABLE_NAME` | `monomarket_wiki_chunks` | Step 01에서 적재한 `pgvector` 테이블 |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | 1단계 Bi-Encoder 벡터 검색 모델 (`passage: ` / `query: ` 접두사 사용) |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 2단계 CrossEncoder 재정렬 모델 |
| `LLM_MODEL` | `smart` | LiteLLM Proxy 모델 별칭 (`temperature=0.0`, `max_tokens=512`) |
| Before 검색 | `k=4`, `filter=None` | 필터와 리랭킹 없는 기준선 검색 |
| After 검색 | `k=15` -> `top_k=4`, `filter=cat_filter` | 카테고리 필터링 후 후보 15건에서 상위 4건 선별 |

### 환경 변수

루트 `.env` 파일을 `load_dotenv(find_dotenv())`로 불러오며, 값이 없으면 로컬 기본값을 사용합니다.

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `POSTGRES_URL` | `postgresql://ai_user:ai_password@127.0.0.1:5432/ai_lab` | PostgreSQL(`pgvector`) 접속 URL |
| `LITELLM_BASE_URL` | `http://127.0.0.1:4000/v1` | LiteLLM Proxy OpenAI 호환 엔드포인트 |
| `LITELLM_MASTER_KEY` | `sk-local-dev-key` | LiteLLM Proxy 인증 키 |

## 테스트 케이스

`TEST_CASES`는 카테고리 사전 필터를 적용하는 질문 4건과, 필터 없이 리랭킹 효과만 확인하는 대조군 1건으로 구성됩니다.

| 번호 | `cat_filter` | 질문 요약 |
| --- | --- | --- |
| 1 | `{"category": "promo"}` | 기획전 무료 반품 우대 조건과 운영 기간 |
| 2 | `{"category": "seller"}` | 노르딕리빙과 한빛테크의 물류센터 위치, B2B 단체 주문 최소 수량 |
| 3 | `{"category": "policy"}` | 타사 오픈마켓 주문 환불 여부, 제주 도서산간 반품 배송비, 고객센터 운영시간 |
| 4 | `{"category": "product"}` | 한빛 에어독 65W GaN 멀티충전기(HT-65G) 가격, 포트 사양, 보증 및 반품 규정 |
| 5 | `None` (전체 검색) | 모노플러스 멤버십 월 요금, 적립률, 무료 반품 쿠폰 제외 예외 2종 |
