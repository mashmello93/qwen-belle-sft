# 功能：清洗、按问题去重、蓄水池抽样、划分数据，并构造回答部分的训练标签。
import hashlib
import random
from collections import Counter

from config import write_json
from data_loading import iter_records
from prompts import build_prompt, instruction_text


def clean_and_sample(config):
    rng, stats, seen, samples = random.Random(config.seed), Counter(), set(), []
    for record in iter_records(config.data_path):
        stats["扫描样本数"] += 1
        fields = ("instruction", "input", "output")
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) for k in fields):
            stats["字段异常"] += 1
            continue
        record = {key: record[key].strip() for key in fields}
        if not record["instruction"]:
            stats["空指令"] += 1
            continue
        if not record["output"]:
            stats["空回答"] += 1
            continue
        if sum(map(len, record.values())) > config.max_chars:
            stats["超过字符限制"] += 1
            continue
        key = hashlib.sha256(instruction_text(record).encode("utf-8")).digest()
        if key in seen:
            stats["重复输入"] += 1
            continue
        seen.add(key)
        stats["符合条件的唯一样本"] += 1
        # 每个唯一有效问题具有相同的入选概率，不必把全部文字保存在内存。
        if len(samples) < config.sample_size:
            samples.append(record)
        else:
            position = rng.randrange(stats["符合条件的唯一样本"])
            if position < config.sample_size:
                samples[position] = record
    if len(samples) < config.sample_size:
        raise ValueError("符合条件的样本不足，请减少 --samples 或调整筛选配置。")
    random.Random(config.seed + 1).shuffle(samples)
    return samples[config.val_size:], samples[:config.val_size], dict(stats)


def encode_records(records, tokenizer, max_length):
    features, kept_records = [], []
    for record in records:
        prompt = tokenizer.encode(build_prompt(record), add_special_tokens=False)
        answer = tokenizer.encode(record["output"], add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        ids = prompt + answer
        if len(ids) > max_length:
            continue  # 保留完整答案，超过长度的样本直接过滤。
        features.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                         "labels": [-100] * len(prompt) + answer})
        kept_records.append(record)
    return features, kept_records, len(records) - len(features)


def prepare_data(config, tokenizer):
    train, val, stats = clean_and_sample(config)
    train_features, train, train_dropped = encode_records(train, tokenizer, config.max_length)
    val_features, val, val_dropped = encode_records(val, tokenizer, config.max_length)
    if not train_features or not val_features:
        raise ValueError("分词过滤后数据集为空，请调整长度限制。")
    payload = {"data_config": config.data_signature(), "stats": stats,
               "train_records": train, "val_records": val,
               "train_features": train_features, "val_features": val_features,
               "train_dropped": train_dropped, "val_dropped": val_dropped}
    write_json(config.prepared_path, payload)
    print("清洗统计：", stats)
    print(f"训练集 {len(train)} 条，验证集 {len(val)} 条；长度过滤 {train_dropped}/{val_dropped} 条")
    print("处理结果：", config.prepared_path)
    return payload
