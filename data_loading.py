# 功能：逐行读取 JSONL、读取已处理数据，以及构建动态填充的 PyTorch DataLoader。
import json
from functools import partial


def iter_records(path):
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行 JSON 无效") from exc


def inspect_data(path):
    count, preview = 0, []
    for record in iter_records(path):
        count += 1
        if len(preview) < 3:
            preview.append(record)
    print("样本总数：", count)
    for index, sample in enumerate(preview, 1):
        print(f"\n样本 {index}：")
        print(json.dumps(sample, ensure_ascii=False, indent=2))
    return count


def load_prepared(config):
    payload = json.loads(config.prepared_path.read_text(encoding="utf-8"))
    if payload["data_config"] != config.data_signature():
        raise ValueError("已处理数据与当前配置不一致，请重新运行 prepare-data。")
    return payload


def collate_batch(examples, pad_token_id):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    # 根据 attention_mask 区分填充，保留真实 EOS 的训练标签。
    padding = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100}
    return {
        key: pad_sequence(
            [torch.tensor(item[key], dtype=torch.long) for item in examples],
            batch_first=True, padding_value=value,
        )
        for key, value in padding.items()
    }


def build_loaders(payload, tokenizer, config):
    import torch
    from torch.utils.data import DataLoader
    collator = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    kwargs = dict(batch_size=config.batch_size, collate_fn=collator, num_workers=0, pin_memory=True)
    train = DataLoader(payload["train_features"], shuffle=True,
                       generator=torch.Generator().manual_seed(config.seed), **kwargs)
    val = DataLoader(payload["val_features"], shuffle=False, **kwargs)
    return train, val
