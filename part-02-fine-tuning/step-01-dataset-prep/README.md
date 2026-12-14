<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="데이터셋 생성 및 검증 파이프라인: policies.yaml의 16개 정책과 3줄 표준 답변을 고정하고 generate_dataset.py로 고객 문의를 생성해 train/valid JSONL과 Qwen2.5 Chat Template을 검증합니다.">
</p>

# 데이터셋 생성 및 검증

[policies.yaml](./policies.yaml)의 16개 정책을 바탕으로 한국어 파인튜닝용 JSONL 데이터셋을 생성하고, Qwen2.5 Chat Template 변환 결과와 토큰 수를 검증합니다. 정책 답변은 미리 고정해 환각을 방지하고 고객 문의 문장만 LLM으로 확장해 `../data/train.jsonl`과 `../data/valid.jsonl`로 분할 저장합니다.

## 파일 구성

| 경로 | 역할 |
| --- | --- |
| [policies.yaml](./policies.yaml) | 16개 고객센터 정책과 3줄 표준 답변 정의 |
| [generate_dataset.py](./generate_dataset.py) | 정책별 고객 문의 생성, 필터링, 9:1 분할 저장 |
| [check_template.py](./check_template.py) | Qwen2.5 토크나이저 Chat Template 변환 및 토큰 수 점검 |
| [../data/train.jsonl](../data/train.jsonl) | 90% 비율의 학습용 ChatML 데이터셋 |
| [../data/valid.jsonl](../data/valid.jsonl) | 10% 비율의 검증용 ChatML 데이터셋 |

## 빠른 시작

[LLM 개념 가이드](../../part-01-basics/step-01-llm-concepts/README.md)의 Chat Template과 Loss Masking 내용을 확인하고, [LiteLLM Proxy 실습](../../part-01-basics/step-02-llm-gateway/README.md)에 따라 저장소 루트에 `.env` 파일을 준비합니다. 모든 명령은 저장소 루트에서 시작합니다.

```bash
# 1. LiteLLM Proxy 실행 및 상태 확인
docker compose -f infra/docker-compose.yml --env-file .env --profile gateway up -d
docker compose -f infra/docker-compose.yml --env-file .env --profile gateway ps

# 2. 의존성 설치 및 데이터셋 생성
cd part-02-fine-tuning
uv sync
uv run python step-01-dataset-prep/generate_dataset.py

# 3. 파인튜닝 메모리 확보를 위한 프록시 컨테이너 종료
cd ..
docker compose -f infra/docker-compose.yml --env-file .env --profile gateway down
docker ps

# 4. Qwen2.5 토크나이저 기준 Chat Template과 토큰 수 검증
cd part-02-fine-tuning
uv run python step-01-dataset-prep/check_template.py
```

> [!NOTE]
> 루트 `.env`에 `GEMINI_API_KEY`가 없으면 [litellm_config.yaml](../../infra/litellm_config.yaml) 폴백 설정에 따라 로컬 `ollama/qwen2.5:3b`로 자동 전환됩니다. 로컬 모델을 사용할 때는 Ollama가 실행 중이어야 하며, `GEMINI_API_KEY`를 설정하면 코드 변경 없이 `gemini/gemini-2.5-flash`를 호출합니다.

## 동작 방식

1. [policies.yaml](./policies.yaml)에 검증된 16개 정책과 3줄 표준 답변을 고정합니다. `build_answer`는 `category`, `guide`, `next_step` 필드를 `[처리유형]`, `[고객 안내]`, `[다음 단계]` 형식으로 조합해 정책 수치 왜곡을 방지합니다.
2. [generate_dataset.py](./generate_dataset.py)는 각 정책의 주제와 예시 문장을 전달하고 `with_structured_output(QueryBatch)`로 고객 문의만 최대 7문장씩 생성합니다. 첫 시도에서 6건 이상 통과하면 재시도 없이 다음 정책으로 넘어갑니다.
3. 생성된 문장은 공백 정규화, 중복 제거, 품질 필터를 거칩니다. 8자 미만, 한글 미포함, 한자 포함, 3글자 이상 소문자 영단어, 상담원 말투 금지어가 포함된 문장은 제외합니다.
4. 통과한 문장을 `system`, `user`, `assistant` 역할의 ChatML 딕셔너리로 변환한 뒤 `Random(42)` 고정 시드로 섞어 `../data/train.jsonl` 90%, `../data/valid.jsonl` 10% 비율로 저장합니다.
5. [check_template.py](./check_template.py)는 `mlx-community/Qwen2.5-3B-Instruct-4bit` 토크나이저의 `apply_chat_template`으로 `<|im_start|>`와 `<|im_end|>` 특수 토큰 경계와 샘플별 토큰 수를 점검합니다. 이 형식은 `mlx-lm` 학습에서 `mask_prompt: true`를 켜면 `assistant` 응답 구간만 Loss 계산에 포함합니다.

## 주요 설정

| 항목 | 기본값 | 설명 |
| --- | --- | --- |
| `LITELLM_BASE_URL` | `http://127.0.0.1:4000/v1` | LiteLLM Proxy 엔드포인트 |
| `LITELLM_MASTER_KEY` | `sk-local-dev-key` | LiteLLM Proxy 인증 키 |
| `make_llm` | `model="smart"`, `temperature=0.65` | 구조화 출력 안정성과 문장 다양성 균형 |
| `SYSTEM_PROMPT` | `"당신은 이커머스 쇼핑몰 모노마켓의 고객센터 AI 상담원입니다."` | 학습과 추론에 공통 적용하는 최소 시스템 프롬프트 |
| `policies.yaml` | 16개 정책 | `자동안내` 8개, `상담원이관` 5개, `안내불가` 3개 구성 |
| `generate_queries` | 정책당 최대 7건, 최대 2회 시도 | 6건 이상 확보 시 조기 종료 |
| `is_valid_query` | 8자 이상, 한글 필수 | 한자, `[a-z]{3,}`, 상담원 말투 금지어 제외 |
| `save_dataset` | `Random(42)`, 9:1 분할 | `train.jsonl`과 `valid.jsonl` 재현 가능한 분할 |
| `MODEL_ID` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | Chat Template 검증용 토크나이저 모델 |
| `SAMPLE_COUNT` | `2` | `check_template.py`가 출력하는 앞쪽 샘플 수 |

## 출력 예시

`../data/train.jsonl`에 저장되는 한 행 형식입니다.

```json
{"messages": [{"role": "system", "content": "당신은 이커머스 쇼핑몰 모노마켓의 고객센터 AI 상담원입니다."}, {"role": "user", "content": "이미 결제를 눌렀는데, 카드 이중승인으로 돈이 빠졌어요. 주문내역 확인 부탁드립니다."}, {"role": "assistant", "content": "[처리유형] 상담원이관\n[고객 안내] 안녕하세요, 모노마켓 고객센터입니다. 결제 이중승인 및 결제 오류 건은 승인 내역 대조가 필요해 전담 상담원이 신속히 확인해 드리겠습니다.\n[다음 단계] 주문번호, 결제수단, 승인 시각을 남겨 주시면 결제 전담 상담원에게 바로 연결해 드리겠습니다."}]}
```

[check_template.py](./check_template.py) 실행 시 출력되는 첫 번째 샘플 예시입니다.

```text
[샘플 1] 토큰 수: 186
<|im_start|>system
당신은 이커머스 쇼핑몰 모노마켓의 고객센터 AI 상담원입니다.<|im_end|>
<|im_start|>user
이미 결제를 눌렀는데, 카드 이중승인으로 돈이 빠졌어요. 주문내역 확인 부탁드립니다.<|im_end|>
<|im_start|>assistant
[처리유형] 상담원이관
[고객 안내] 안녕하세요, 모노마켓 고객센터입니다. 결제 이중승인 및 결제 오류 건은 승인 내역 대조가 필요해 전담 상담원이 신속히 확인해 드리겠습니다.
[다음 단계] 주문번호, 결제수단, 승인 시각을 남겨 주시면 결제 전담 상담원에게 바로 연결해 드리겠습니다.<|im_end|>
```
