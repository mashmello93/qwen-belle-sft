# 功能：计算验证损失、生成回答、保存训练前后对比，以及验证适配器重载结果。
from config import write_json
from prompts import build_prompt


def evaluate_loss(model, loader, dtype, description):
    import torch
    from tqdm.auto import tqdm
    was_training = model.training
    model.eval()
    loss_sum, token_count = 0.0, 0
    try:
        with torch.inference_mode():
            for batch in tqdm(loader, desc=description):
                batch = {k: v.to(model.device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=dtype):
                    loss = model(**batch).loss
                if not torch.isfinite(loss).item():
                    raise RuntimeError("验证损失出现 NaN 或 Inf。")
                count = (batch["labels"][:, 1:] != -100).sum().item()
                loss_sum += loss.item() * count
                token_count += count
    finally:
        model.train(was_training)
    if not token_count:
        raise ValueError("验证集中没有有效回答 token。")
    return loss_sum / token_count


def generate_answer(model, tokenizer, record, max_new_tokens=96):
    import torch
    from transformers import GenerationConfig
    if max_new_tokens <= 0:
        raise ValueError("生成长度必须大于 0。")
    inputs = tokenizer(build_prompt(record), return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[1] > 2048:
        raise ValueError("输入超过 2048 token，请缩短问题。")
    inputs = inputs.to(model.device)
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            generated = model.generate(**inputs, generation_config=generation_config)
        return tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    finally:
        model.train(was_training)


def record_baseline(model, tokenizer, records, config):
    results = []
    for index, record in enumerate(records[:3], 1):
        prediction = generate_answer(model, tokenizer, record, config.comparison_tokens)
        results.append({"instruction": record["instruction"], "input": record["input"],
                        "reference": record["output"], "prediction_before_sft": prediction})
        print(f"训练前样本 {index}：{prediction}", flush=True)
    payload = {"model_id": config.model_id, "max_new_tokens": config.comparison_tokens, "results": results}
    write_json(config.output_dir / "baseline_before_sft.json", payload)
    return payload


def compare_answers(model, tokenizer, baseline, config):
    results = []
    for index, case in enumerate(baseline["results"], 1):
        prediction = generate_answer(model, tokenizer, case, baseline["max_new_tokens"])
        results.append({**case, "prediction_after_sft": prediction})
        print(f"\n对比样本 {index}：\n问题：{case['instruction']}\n参考：{case['reference']}"
              f"\n训练前：{case['prediction_before_sft']}\n训练后：{prediction}", flush=True)
    payload = {"model_id": config.model_id, "max_new_tokens": baseline["max_new_tokens"], "results": results}
    write_json(config.output_dir / "comparison_after_sft.json", payload)
    return payload


def verify_answers(model, tokenizer, comparison):
    matches = 0
    for index, case in enumerate(comparison["results"], 1):
        prediction = generate_answer(model, tokenizer, case, comparison["max_new_tokens"])
        equal = prediction == case["prediction_after_sft"]
        matches += int(equal)
        print(f"样本 {index}：{'一致' if equal else '存在差异'}", flush=True)
    print(f"复现一致：{matches}/{len(comparison['results'])}")
    return matches == len(comparison["results"])
