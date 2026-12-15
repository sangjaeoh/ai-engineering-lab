<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="LLM과 RAG 모니터링: Step 02의 카테고리 사전 필터링과 CrossEncoder 2단계 리랭킹 RAG에 OpenInference 계측(rag_query, vector_search, cross_encoder_rerank)과 LangChainInstrumentor 자동 계측을 더해 검색 후보, 리랭킹 변화, LLM 토큰과 지연시간을 모니터링하고 로컬 Arize Phoenix로 수집·시각화합니다.">
</p>

# LLM과 RAG 모니터링

[Step 02](../step-02-filter-rerank/README.md)의 카테고리 사전 필터링과 CrossEncoder 리랭킹 RAG에 실무 최소 수준의 LLM·RAG 모니터링을 추가한 실습입니다. [eval_rag.py](./eval_rag.py)는 표준 `OpenInference`(OpenTelemetry) 계측으로 검색 후보, 리랭킹 변화, 필터 메타데이터, LLM 응답, 토큰 사용량, 단계별 지연시간을 수집하고, 모니터링 백엔드 도구로 로컬 Docker `Arize Phoenix`를 사용합니다.

## 무엇을 모니터링하는가

LLM 기반 RAG 서비스에서 오답이나 응답 지연이 생기면 모델 응답만 봐서는 원인을 짚기 어렵습니다. 1차 검색에서 어떤 문서가 뽑혔는지, 리랭킹이 어떤 청크를 상위 4건으로 남겼는지, LLM 호출에서 토큰과 지연시간이 얼마나 발생했는지를 한 요청 단위로 이어 봐야 합니다.

`LangChainInstrumentor` 자동 계측만 켜면 프롬프트, 모델 응답, 토큰, 에러는 바로 잡히지만, 체인 바깥에서 직접 호출하는 `PGVectorStore.similarity_search()`와 `CrossEncoder.rank()`는 보이지 않습니다. 이 스텝에서는 실무 온라인 LLM·RAG 모니터링의 필요 최소한인 **요청 루트 계측, 검색과 리랭킹 수동 계측, LLM 자동 계측, 필터 메타데이터 전파, 종료 정리**에 집중합니다.

> [!TIP]
> 표준 `OpenInference` / OTLP 프로토콜로 계측해 두면 모니터링 도구를 로컬 `Arize Phoenix`에서 다른 OTLP 호환 플랫폼(Langfuse, Datadog 등)으로 바꾸더라도 앱 코드를 크게 고치지 않고 엔드포인트만 변경할 수 있습니다. 모범답안 비교나 LLM-as-a-Judge 채점은 온라인 모니터링과 분리해 오프라인 배치 평가로 운영하는 것이 실무 권장 패턴입니다.

## 모니터링 계측 구조

<p align="center">
  <img src="./assets/monitoring-flow.svg" width="100%" alt="RAG 파이프라인 모니터링 계측 구조: 루트 스팬 rag_query(CHAIN)가 using_metadata로 category_filter를 전파하며 내부에 수동 계측 스팬 vector_search(RETRIEVER), cross_encoder_rerank(RERANKER)와 자동 계측 스팬 LangChainInstrumentor(PROMPT, ChatOpenAI)를 기록하고 OTLP HTTP로 로컬 Phoenix 수집기(127.0.0.1:6006)에 전송합니다.">
</p>

- **계측 초기화**: `setup_phoenix()`가 `PHOENIX_COLLECTOR_ENDPOINT`의 `/v1/traces` 중복을 정규화해 OTLP HTTP exporter를 등록하고, `LangChainInstrumentor().instrument(tracer_provider=tp)`로 LLM 호출을 자동 계측합니다.
- **요청 단위 묶기와 메타데이터**: `run_traced_rag()`가 `using_metadata({"category_filter": ...})`와 `rag_query`(`chain`) 루트 스팬으로 질문 1건의 전체 입출력과 완료 상태(`StatusCode.OK`)를 기록합니다.
- **검색과 리랭킹 수동 계측**: `retrieve_and_rerank()`가 `vector_search`(`retriever`)에 1차 후보 15건의 `id`, 본문, 메타데이터를 남기고, `cross_encoder_rerank`(`reranker`)에는 실행 전 입력 문서 15건과 실행 후 상위 4건 및 점수를 나눠 기록해 예외가 나도 원인 입력이 남도록 합니다.
- **LLM 자동 계측과 종료 정리**: `ask_grounded()`의 프롬프트 조합과 LiteLLM 호출은 `LangChainInstrumentor`가 자동 수집하며, `main()`의 `finally` 블록이 `LangChainInstrumentor().uninstrument()`와 `tp.shutdown()`으로 패치와 HTTP 세션을 정리합니다.

## 실행 방법

Python 3.11 이상, `uv`, Docker(`infra/docker-compose.yml`의 `rag` 프로필), 그리고 [Step 01](../step-01-pgvector-rag/README.md) 색인이 필요합니다.

```bash
# 1. 루트 환경설정 파일 생성
cp .env.example .env

# 2. PostgreSQL(pgvector), LiteLLM Proxy, 로컬 모니터링 도구(Arize Phoenix) 시작
docker compose -f infra/docker-compose.yml --env-file .env --profile rag up -d

# 3. 의존성 설치 및 색인(미적재 시)
cd part-03-rag
uv sync
uv run python step-01-pgvector-rag/ingest.py

# 4. 모니터링 계측을 켠 RAG 실행
uv run python step-03-phoenix-eval/eval_rag.py
```

실행이 끝나면 브라우저에서 로컬 Phoenix 대시보드(`http://127.0.0.1:6006`)를 열고 `monomarket-ai-lab` 프로젝트에서 질문별 모니터링 기록을 확인합니다.

> [!NOTE]
> 처음 실행하면 Hugging Face에서 `intfloat/multilingual-e5-small`과 `BAAI/bge-reranker-v2-m3` 가중치를 로컬 캐시로 내려받습니다. 로컬 Phoenix 컨테이너는 `PHOENIX_ENABLE_AUTH="false"`로 설정되어 있어 별도 로그인 없이 바로 조회할 수 있습니다.

<details>
<summary>출력 형식 예시 보기</summary>

질문마다 적용된 카테고리 필터, 리랭킹 상위 4건의 출처와 점수, 근거 기반 답변을 순서대로 출력합니다. 검색 결과가 비어 있으면 문서 목록 자리에 `검색된 문서 없음`을 표시합니다.

```text
[질문 1/5] 필터: promo
Q: 일반 회원도 단순변심 왕복배송비 6,000원을 면제받을 수 있는 기획전 무료 반품 우대 조건과 운영 기간은 무엇인가요?
  1. <source> (<category>) | 점수: 0.xxxx
  2. <source> (<category>) | 점수: 0.xxxx
답변:
  <근거 문서 기반 생성 답변>
```

</details>

## 대시보드에서 모니터링할 항목

| 구간 (스팬 이름) | 종류 | 계측 방식 | 대시보드에서 진단하는 항목 |
| --- | --- | --- | --- |
| `rag_query` | `CHAIN` | 수동 (`OITracer`) | 요청 전체 지연시간, 질문과 최종 답변, `metadata.category_filter`별 필터링, `OK`·`ERROR` 상태 집계 |
| `vector_search` | `RETRIEVER` | 수동 (`OITracer`) | 1차 벡터 검색 소요시간, 후보 15건의 `document.id`·본문·`source`/`category` 누락 여부 |
| `cross_encoder_rerank` | `RERANKER` | 수동 (`OITracer`) | 리랭킹 소요시간, 실행 전 `input_documents`(15건) 대비 실행 후 `output_documents`(상위 4건·점수) 순위 변화 |
| `RunnableSequence` / `ChatOpenAI` | `CHAIN` / `LLM` | 자동 (`LangChainInstrumentor`) | 최종 조합 프롬프트, 모델 응답, 입력·출력 토큰 수, LLM 지연시간과 호출 오류 |

> [!IMPORTANT]
> 이 스크립트는 단발성 CLI 실행에서 전송 유실을 막기 위해 `batch=False`를 사용합니다. 트래픽이 들어오는 실무 서비스에서는 응답 지연을 피하기 위해 `batch=True`로 비동기 전송하고, 종료 시 `tp.shutdown()`으로 잔여 버퍼를 비우는 구성을 권장합니다.

## 주요 설정

### 모델 및 모니터링 옵션

| 상수 / 옵션 | 설정값 | 역할 |
| --- | --- | --- |
| `TABLE_NAME` | `monomarket_wiki_chunks` | Step 01에서 적재한 `pgvector` 테이블 |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | 1단계 Bi-Encoder 벡터 검색 모델 (`passage: ` / `query: ` 접두사 사용) |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 2단계 CrossEncoder 재정렬 모델 (`k=15` -> `top_k=4`) |
| `LLM_MODEL` | `smart` | LiteLLM Proxy 모델 별칭 (`temperature=0.0`, `max_tokens=512`) |
| `register(...)` | `protocol="http/protobuf"`, `batch=False`, `auto_instrument=False` | 단발성 CLI 실행에 맞춘 즉시 OTLP HTTP 전송과 명시적 LangChain 계측 |

### 환경 변수

루트 `.env` 파일을 `load_dotenv(find_dotenv())`로 불러오며, 값이 없으면 로컬 기본값을 사용합니다.

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `POSTGRES_URL` | `postgresql://ai_user:ai_password@127.0.0.1:5432/ai_lab` | PostgreSQL(`pgvector`) 접속 URL |
| `LITELLM_BASE_URL` | `http://127.0.0.1:4000/v1` | LiteLLM Proxy OpenAI 호환 엔드포인트 |
| `LITELLM_MASTER_KEY` | `sk-local-dev-key` | LiteLLM Proxy 인증 키 |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://127.0.0.1:6006` | 모니터링 수집기(Arize Phoenix) OTLP 주소 (`/v1/traces` 포함 여부 자동 정규화) |
| `PHOENIX_PROJECT_NAME` | `monomarket-ai-lab` | 모니터링 대시보드에서 실행 기록을 묶어 볼 프로젝트 이름 |