<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="PostgreSQL pgvector 기반 기본 RAG 파이프라인: monomarket_wiki 마크다운 문서 12건을 500자 단위로 청킹하고 ingest.py로 multilingual-e5-small 384차원 벡터를 생성해 monomarket_wiki_chunks 테이블에 24개 청크로 저장한 뒤, ask_rag.py가 상위 4개 청크를 검색해 근거 기반 답변을 생성합니다.">
</p>

# PostgreSQL pgvector 기반 기본 RAG

모노마켓 위키 문서 12건을 청킹하고 임베딩해 PostgreSQL `pgvector`에 저장한 뒤, 질문과 유사한 상위 4개 청크를 찾아 근거 기반 답변을 생성하는 실습입니다. 색인은 [ingest.py](./ingest.py)가, 검색과 답변 생성은 [ask_rag.py](./ask_rag.py)가 담당합니다.

## PostgreSQL에 pgvector를 사용한 이유

벡터 전용 DB를 따로 띄우면 서버 운영, 백업, 권한 관리, 데이터 동기화를 이중으로 관리해야 합니다. 기존 PostgreSQL에 `pgvector` 확장만 켜면 문서 메타데이터와 임베딩 벡터를 한 테이블과 한 트랜잭션 안에서 관리하고, SQL 조건 필터링도 바로 결합할 수 있습니다.

## 동작 구조

<p align="center">
  <img src="./assets/pipeline.svg" width="100%" alt="RAG 4단계 파이프라인: STEP 01 문서 로드와 청킹(12건, 500자 분할, 80자 겹침, source/category 추출), STEP 02 임베딩과 적재(e5-small 384차원, passage 접두사, pgvector 24청크 저장), STEP 03 유사 청크 검색(query 접두사, 코사인 유사도 Top-4), STEP 04 근거 기반 생성(문서 출처 헤더 조합, LiteLLM temperature 0.0, 출처 답변 및 미확인 거절).">
</p>

- **STEP 01 문서 로드와 청킹**: `load_wiki_documents()`가 위키 12건을 읽어 파일명에서 `source`와 `category`를 추출하고, 500자 크기와 80자 겹침으로 나눕니다.
- **STEP 02 임베딩과 적재**: `make_embeddings()`가 `intfloat/multilingual-e5-small`에 `passage: `와 `query: ` 접두사를 설정하고, `index_documents()`가 `PGEngine`과 `PGVectorStore`로 `vector(384)`와 메타데이터 컬럼을 생성해 적재합니다.
- **STEP 03 유사 청크 검색**: `make_store()`가 같은 임베딩 옵션으로 테이블에 연결해 코사인 유사도 상위 4개 청크를 조회합니다. 현재 24개 청크 규모에서는 전체 스캔으로 충분하며, 수만 건 이상에서는 HNSW나 IVFFlat 인덱스를 추가합니다.
- **STEP 04 근거 기반 생성**: `format_context()`가 청크마다 `[문서 i | 출처: 파일명]` 헤더를 붙여 컨텍스트를 만들고, `ask_grounded()`가 `PROMPT | make_llm()` 체인으로 근거 내 사실만 답하게 합니다.

## 파일 구성과 주요 설정

| 경로 | 역할 |
| --- | --- |
| [ingest.py](./ingest.py) | 위키 문서 로드, 500자 청킹, `multilingual-e5-small` 임베딩, `pgvector` 테이블 초기화 및 적재 |
| [ask_rag.py](./ask_rag.py) | 상위 4개 청크 검색, 출처 헤더 조합, LiteLLM 기반 근거 답변 생성 |
| [monomarket_wiki/](../../data/monomarket_wiki) | 색인 대상 위키 마크다운 문서 12건 |

| 옵션 | 설정값 | 역할 |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | 청크 최대 문자 수와 경계 겹침 길이 |
| `HuggingFaceEmbeddings` | `passage: ` / `query: `, `normalize_embeddings=True` | `multilingual-e5-small` 비대칭 접두사 구분 및 L2 정규화 |
| `overwrite_existing` | `True`, `VECTOR_SIZE=384` | 재실행 시 테이블 초기화로 중복 적재 방지 |
| `metadata_columns` | `["source", "category"]` | 출처 표기와 Step 02 SQL 필터링용 전용 `TEXT` 컬럼 |
| `similarity_search` | `k=4` | 질문당 LLM에 전달할 상위 청크 개수 |
| `ChatOpenAI` | `model="smart"`, `temperature=0.0`, `max_tokens=512` | LiteLLM Proxy 호출, 근거 밖 추측 억제 및 응답 길이 제한 |

## 실행 방법

Docker, 로컬 Ollama, Python 3.11 이상과 `uv` 환경에서 프로젝트 루트를 기준으로 순서대로 실행합니다.

```bash
# 1. 루트 .env 생성
cp .env.example .env

# 2. PostgreSQL(pgvector)과 LiteLLM Proxy 시작
docker compose -f infra/docker-compose.yml --env-file .env --profile rag up -d

# 3. 의존성 설치 및 색인 -> 질의응답 실행
cd part-03-rag
uv sync
uv run python step-01-pgvector-rag/ingest.py
uv run python step-01-pgvector-rag/ask_rag.py
```

## 실행 결과

### 문서 적재

`data/monomarket_wiki/` 문서 12건을 색인하면 `monomarket_wiki_chunks` 테이블에 총 24개 청크가 저장됩니다. 카테고리별 분포는 `policy` 6건, `product` 8건, `promo` 4건, `seller` 6건입니다. `overwrite_existing=True` 설정으로 2회 연속 실행해도 중복 없이 24개가 유지됩니다.

```text
원본 문서: 12건 -> DB 저장 청크: 24개 (테이블: monomarket_wiki_chunks)

[샘플 검색] 단순변심 반품 기한과 왕복배송비 기준
1. [02_policy_return_refund.md | policy] --- title: 모노마켓 반품·교환·환불 정책 category: policy year: 2026 tags: [policy, return, exchange, r...
2. [11_promo_winter_homecafe.md | promo] ## 공식 할인 혜택 - 두 참여 상품을 동시 구매할 경우 **10% 공식 쿠폰 할인**을 적용할 수 있다. - 쿠폰은 마이페이지 쿠폰함에서 직접 발급받아 사용하...
```

### 근거 기반 질의응답

위키에 근거가 있는 질문 2건과 문서에 없는 질문 1건을 실행해 인용 정확도와 거절 동작을 확인했습니다.

| 구분 | 질문 | 검색 출처 | 확인 결과 |
| --- | --- | --- | --- |
| 문서 내 질문 1 | 프레시테이블 출고 마감 시간, 신선식품 반품 규정 | `11_promo_winter_homecafe.md`, `06_seller_fresh_table.md`, `10_product_artisan_blend.md` | 평일 낮 12시 마감, 신선식품 단순변심 반품 불가 예외, 파손·변질 시 사진 2장과 주문번호로 무료 재발송·환불 정확 응답 |
| 문서 내 질문 2 | 2026 겨울 홈카페 기획전 쿠폰, 노르딕리빙 반품 우대 | `11_promo_winter_homecafe.md`, `04_seller_nordic_living.md`, `07_product_mono_kettle.md` | 2종 동시 구매 10% 쿠폰, `MK-200` 일반 회원 무료 반품 쿠폰 1회 및 왕복배송비 6,000원 한시 면제 정확 응답 |
| 문서 외 질문 3 | 모노마켓 강남점 주소, 주차 요금 | `03_policy_membership_cs.md`, `07_product_mono_kettle.md`, `02_policy_return_refund.md`, `11_promo_winter_homecafe.md` | 모노마켓 관련 문서가 검색됐지만 없는 정보를 지어내지 않고 거절 |

<details>
<summary>ask_rag.py 전체 출력 보기</summary>

```text
[질문 1] 프레시테이블의 출고 마감 시간과 신선식품 단순변심 반품 규정은 어떻게 되나요?
검색 출처: 11_promo_winter_homecafe.md, 06_seller_fresh_table.md, 10_product_artisan_blend.md
답변:
프레시테이블의 출고 마감 시간은 평일 낮 12시입니다. 이 시간 이후 결제한 상품은 다음 영업일에 출고됩니다. (제주·도서산간 추가 배송비 3,000원 추가)

신선식품 단순변심 반품 규정은 다음과 같습니다:
- `모노마켓 반품·교환·환불 정책`의 **신선식품 단순변심 반품 불가 예외**가 적용되며, `모노플러스` 무료 반품 쿠폰 대상에서 제외된다.
- 다만, 파손 또는 변질 등 하자가 발생한 경우, 수령 상품 사진 2장과 주문번호를 제출하면 전담 상담원 확인 후 무료 재발송 또는 환불로 처리된다.

따라서, 신선식품의 경우 일반 반품·교환·환불 절차가 적용되지 않고, 파손·변질 등에 따른 예외 조건만이 적용됩니다.

[질문 2] 2026 겨울 홈카페 기획전의 공식 쿠폰 할인 혜택과 노르딕리빙 무료 반품 우대 내용은 무엇인가요?
검색 출처: 11_promo_winter_homecafe.md, 04_seller_nordic_living.md, 07_product_mono_kettle.md
답변:
2026 겨울 홈카페 기획전의 공식 쿠폰 할인 혜택은 두 참여 상품을 동시 구매할 경우 **10% 공식 쿠폰 할인**을 적용할 수 있습니다. 이 쿠폰은 마이페이지 쿠폰함에서 직접 발급받아 사용하며, `모노마켓 멤버십·고객센터·보안 정책`에 따라 규정 외 개별 임의 할인이나 임의 배송비 면제는 불가하다는 내용입니다.

노르딕리빙 무료 반품 우대 내용은 기획전 기간 동안 `노르딕리빙` 참여 상품(`모노 무선 온도조절 전기포트 (MK-200)`)에 한해 일반 회원에게도 무료 반품 쿠폰 1회를 추가 제공한다. 이에 따라 `모노마켓 반품·교환·환불 정책`의 단순변심 왕복배송비 6,000원이 한시적으로 면제된다.

[질문 3] 모노마켓 오프라인 플래그십 스토어의 강남점 주소와 주차 요금은 얼마인가요?
검색 출처: 03_policy_membership_cs.md, 07_product_mono_kettle.md, 02_policy_return_refund.md, 11_promo_winter_homecafe.md
답변:
문서에서 주소와 주차 요금에 대한 정보는 제공되지 않았습니다. `[출처: 03_policy_membership_cs.md]`, `[출처: 07_product_mono_kettle.md]`, `[출처: 02_policy_return_refund.md]`, `[출처: 11_promo_winter_homecafe.md]` 문서들은 모노마켓의 멤버십, 고객센터, 보안 정책, 제품, 반품·교환·환불 정책, 프로모션 등에 대한 정보를 제공하지만, 오프라인 플래그십 스토어의 주소와 주차 요금은 해당 정보에 포함되어 있지 않습니다. `[문서 1]`, `[문서 2]`, `[문서 3]`, `[문서 4]` 모두 모노마켓의 정책과 관련된 정보를 제공하지만, 주차 요금과 주소에 대한 정보는 제공되지 않았습니다.
```

</details>

---

샘플 검색 2위와 질문 1 상위에 기획전 문서 `11_promo_winter_homecafe.md`가 먼저 올라오는 것처럼, 기본 벡터 검색만으로는 키워드가 겹치는 다른 카테고리 문서가 섞입니다. 다음 단계인 [Part 3 Step 02](../step-02-filter-rerank/README.md)에서 메타데이터 필터링과 CrossEncoder 리랭킹으로 이 한계를 해결합니다.
