# 功能：统一训练、去重和推理时的输入模板（对应 Notebook 的 build_prompt）。
def instruction_text(record):
    instruction = record["instruction"]
    if record.get("input", ""):
        instruction += "\n\n" + record["input"]
    return instruction


def build_prompt(record):
    return f"### 指令：\n{instruction_text(record)}\n\n### 回答：\n"
