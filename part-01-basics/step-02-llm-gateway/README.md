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

## 동작 구조

- 코드는 로컬 프록시 주소(`http://127.0.0.1:4000/v1`) 하나만 바라봅니다. 어떤 모델을 쓰고 실패 시 어디로 넘길지는 [litellm_config.yaml](../../infra/litellm_config.yaml)에서 관리합니다.
- 클라우드 모델과 로컬 모델을 모두 OpenAI 호환 인터페이스로 호출하기 때문에 제공사마다 SDK를 따로 붙이지 않아도 됩니다.
- 응답은 Pydantic 스키마로 받아 문자열을 파싱하지 않고 바로 객체 필드로 꺼내 씁니다.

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
