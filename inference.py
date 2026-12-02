# 功能：基于已加载的微调模型执行单次提问或终端交互；每次提问独立。
from evaluation import generate_answer


def ask_model(model, tokenizer, question, max_new_tokens=256, context=""):
    if not question.strip():
        raise ValueError("问题不能为空。")
    return generate_answer(model, tokenizer,
                           {"instruction": question.strip(), "input": context.strip()}, max_new_tokens)


def chat(model, tokenizer, question=None, max_new_tokens=256, context=""):
    if question is not None:
        print(ask_model(model, tokenizer, question, max_new_tokens, context))
        return
    print("单轮问答，不保留历史。输入 exit 或 quit 退出。", flush=True)
    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        try:
            print("\n模型：" + ask_model(model, tokenizer, question, max_new_tokens, context), flush=True)
        except ValueError as exc:
            print(exc)
