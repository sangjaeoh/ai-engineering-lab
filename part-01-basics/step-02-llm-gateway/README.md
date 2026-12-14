<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="LiteLLM Proxy 게이트웨이 구조: llm_gateway.py가 OpenAI 호환 API로 요청하면 smart 모델 실패 시 로컬 Ollama 모델로 자동 전환됩니다.">
</p>

# LiteLLM Proxy로 여러 모델 호출하기

하나의 OpenAI 호환 인터페이스로 클라우드 모델과 로컬 모델을 함께 호출하는 예제입니다. 외부 API 키가 없거나 호출이 실패하면 로컬 Ollama 모델로 자동 전환하고, 응답을 Pydantic 스키마로 파싱하는 흐름까지 [llm_gateway.py](./llm_gateway.py)에 담았습니다.

## 실행 결과

`GEMINI_API_KEY`를 비워 두고 [llm_gateway.py](./llm_gateway.py)를 실행했을 때의 출력입니다.

```text
[local -> local] LiteLLM Proxy의 역할은 다양한 LiteLLM 모델을 통합하여 한 번의 요청으로 여러 모델의 결과를 얻을 수 있도록 중계하는 것입니다.
[smart -> ollama/qwen2.5:3b] LiteLLM Proxy의 역할은 다양한 LiteLLM 모델을 통합하여 사용자에게 다양한 텍스트 생성이나 처리 기능을 제공하는 역할을 합니다.
{
  "term": "LiteLLM Proxy",
  "analogy": "LiteLLM Proxy는 대형 언어 모델(Large Language Model)의 일부 기능을 소프트웨어 프록시(Software Proxy)를 통해 접근할 수 있게 해주는 도구입니다. 이는 큰 모델의 복잡성과 비용을 줄이고, 사용자에게 필요한 기능만 제공하는 간단한 API를 제공합니다.",
  "key_benefit": "소프트웨어 프록시를 통해 대형 언어 모델의 기능을 쉽게 접근할 수 있습니다.",
  "keywords": [
    "LiteLLM Proxy",
    "대형 언어 모델",
    "소프트웨어 프록시"
  ]
}
```

## LiteLLM이란

LiteLLM은 OpenAI, Gemini, Anthropic, Ollama 등 여러 LLM 제공사의 API를 OpenAI 호환 형식 하나로 통일해 주는 오픈소스 도구입니다. 제공사마다 다른 SDK나 요청 규격을 따로 붙이지 않아도 같은 방식으로 모델을 호출할 수 있습니다.

사용 방식은 코드에서 직접 불러 쓰는 Python SDK와 별도 HTTP 서버로 띄우는 LiteLLM Proxy 두 가지입니다. 이 실습에서는 Proxy를 씁니다. 게이트웨이를 앞단에 두면 모델 교체, 장애 폴백, API 키·비용 관리를 앱 코드를 고치지 않고 한곳에서 처리할 수 있습니다.

## 동작 구조

- [llm_gateway.py](./llm_gateway.py)는 LangChain의 `ChatOpenAI` 클라이언트로 로컬 프록시(`http://127.0.0.1:4000/v1`)에 `smart`와 `local` 별칭을 호출합니다.
- 실제 대상 모델(`gemini/gemini-2.5-flash`, `ollama/qwen2.5:3b`)과 `smart` 실패 시 `local`로 넘기는 폴백 규칙은 [litellm_config.yaml](../../infra/litellm_config.yaml)에서 관리합니다.
- 응답은 Pydantic 스키마(`ConceptCard`)로 받아 문자열을 파싱하지 않고 바로 객체 필드로 꺼내 씁니다.

## 실행 방법

Docker, 로컬 Ollama, Python 3.11 이상(`uv`) 환경에서 프로젝트 루트를 기준으로 순서대로 실행합니다.

```bash
# 로컬 모델 다운로드
ollama pull qwen2.5:3b

# 루트 .env 생성 (최초 1회)
cp .env.example .env

# LiteLLM Proxy 컨테이너 시작 (준비까지 20~30초 소요)
docker compose -f infra/docker-compose.yml --env-file .env --profile gateway up -d

# 예제 실행
cd part-01-basics
uv sync
uv run python step-02-llm-gateway/llm_gateway.py
```

> [!TIP]
> 처음 실행할 때는 `.env`의 `GEMINI_API_KEY`를 비워 두면 `smart` 요청이 실패하지 않고 `qwen2.5:3b`로 넘어가는 과정을 바로 확인할 수 있습니다.
