import json
from pathlib import Path

from transformers import AutoTokenizer

MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "train.jsonl"
SAMPLE_COUNT = 2


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit(
            f"{DATA_PATH} 파일이 없습니다. 먼저 generate_dataset.py를 실행하세요."
        )

    lines = DATA_PATH.read_text(encoding="utf-8").splitlines()[:SAMPLE_COUNT]
    if not lines:
        raise SystemExit(f"{DATA_PATH} 파일이 비어 있습니다.")

    # 토크나이저와 Chat Template 설정 로드
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # 특수 토큰이 보이도록 문자열로 변환하고 토큰 수 확인
    for idx, line in enumerate(lines, 1):
        messages = json.loads(line)["messages"]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        token_count = len(tokenizer.encode(rendered))

        print(f"[샘플 {idx}] 토큰 수: {token_count}")
        print(rendered)


if __name__ == "__main__":
    main()
