<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="AI Engineering Lab: 로컬 공통 인프라(infra)와 Part 1 LLM 기초 실습 구조">
</p>

# AI Engineering Lab

로컬 환경에서 직접 코드를 실행하며 AI와 LLM 실무 인프라를 익히는 실습 저장소입니다. [infra/](./infra) 아래에 공통 Docker Compose와 LiteLLM 설정을 두고, 각 파트 폴더에서 독립된 Python 프로젝트(`uv`) 단위로 실습을 진행합니다.

## 목차

### Part 1. LLM 기초 ([part-01-basics](./part-01-basics))

- [Step 01. LiteLLM Proxy로 여러 모델 호출하기](./part-01-basics/step-01-llm-gateway/README.md): OpenAI 호환 인터페이스로 클라우드·로컬 모델 호출, 자동 폴백, Pydantic 구조화 출력 실습
- [Step 02. 실무자용 LLM 핵심 개념 가이드](./part-01-basics/step-02-llm-concepts/README.md): 토큰화, 생성 파라미터, 양자화, LoRA, 아키텍처 선택 기준 정리

## 사전 준비

실습을 진행하려면 아래 도구와 루트 환경 설정 파일이 필요합니다.

- **Docker**: Docker Desktop 또는 Docker Compose v2
- **Ollama**: 로컬 LLM 실행용 ([ollama.com](https://ollama.com/))
- **Python 3.11 이상 및 uv**: 패키지·가상환경 관리 ([docs.astral.sh/uv](https://docs.astral.sh/uv/))

프로젝트 루트에서 예제 파일을 복사해 `.env` 파일을 만듭니다.

```bash
cp .env.example .env
```

`GEMINI_API_KEY`를 비워 두더라도 로컬 Ollama 모델로 자동 전환되어 Part 1 예제를 실행할 수 있습니다. 각 단계의 구체적인 실행 방법은 해당 단계의 문서를 참고하세요.
