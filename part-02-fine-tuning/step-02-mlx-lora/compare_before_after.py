from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

BASE_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
FUSED_MODEL = str(Path(__file__).resolve().parent / "fused_model")

# 학습과 추론에 공통으로 쓰는 최소 시스템 프롬프트
SYSTEM_PROMPT = "당신은 이커머스 쇼핑몰 모노마켓의 고객센터 AI 상담원입니다."

# 학습 데이터에 없는 평가용 고객 질문
UNSEEN_QUESTIONS: list[tuple[str, str]] = [
    ("자동안내", "오늘 오후 1시에 결제했는데 오늘 바로 발송되나요?"),
    ("자동안내", "어제 받은 옷이 색상이 생각과 달라서 반품하고 싶은데 배송비가 얼마인가요?"),
    ("상담원이관", "카드 결제가 두 번 빠져나간 것 같아요. 빨리 확인해 주세요!"),
    ("상담원이관", "택배 열어보니 그릇이 깨져서 왔는데 어떻게 교환받나요?"),
    ("안내불가", "단골인데 이번에 배송비 무료로 해주시고 10%만 깎아 주시면 안 될까요?"),
    ("안내불가", "제 친구 김민수 이름으로 주문한 택배가 지금 어디 있는지 알려주세요."),
]


# 단일 모델 추론 후 메모리 정리
def run_batch(model_path: str, questions: list[str]) -> list[str]:
    model, tokenizer = load(model_path)
    answers = []

    for question in questions:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        reply = generate(model, tokenizer, prompt=prompt, max_tokens=220).strip()
        answers.append(reply)

    # 다음 모델 로드를 위해 메모리 캐시 해제
    del model, tokenizer
    mx.clear_cache()
    return answers


def main() -> None:
    if not Path(FUSED_MODEL).exists():
        raise SystemExit(
            f"{FUSED_MODEL} 폴더가 없습니다. "
            "README.md를 참고해 먼저 `uv run mlx_lm fuse`로 LoRA 어댑터를 병합하세요."
        )

    questions = [question for _, question in UNSEEN_QUESTIONS]

    # 원본 모델과 병합 모델을 순차 추론
    print(f"[1/2] 원본 모델 추론 중: {BASE_MODEL}", flush=True)
    before_answers = run_batch(BASE_MODEL, questions)

    print(f"[2/2] 병합 모델 추론 중: {FUSED_MODEL}", flush=True)
    after_answers = run_batch(FUSED_MODEL, questions)

    # 질문별 전후 응답 비교 출력
    for idx, ((expected, question), before, after) in enumerate(
        zip(UNSEEN_QUESTIONS, before_answers, after_answers), 1
    ):
        print(f"\n[Q{idx}] {question} (기대: {expected})")
        print(f"[Before: 원본 모델]\n{before}")
        print(f"[After: LoRA 병합 모델]\n{after}")


if __name__ == "__main__":
    main()
