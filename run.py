# 功能：终端入口，按命令串联环境检查、数据准备、训练、评估、重载验证和问答。
import argparse
import json
from pathlib import Path

from config import Config, write_json


def make_parser():
    parser = argparse.ArgumentParser(description="Qwen2.5-1.5B + BELLE SFT 模块化实践")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check-env", "inspect-data", "prepare-data", "train", "compare", "verify-reload", "chat"):
        sub = commands.add_parser(name)
        sub.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent.parent)
        sub.add_argument("--output-dir", type=Path)
        if name in ("prepare-data", "train"):
            for flag, default in (("samples", 2000), ("val-size", 200), ("max-chars", 800),
                                  ("max-length", 512), ("seed", 42)):
                sub.add_argument(f"--{flag}", type=int, default=default)
        if name == "train":
            sub.add_argument("--epochs", type=int, default=1)
            sub.add_argument("--batch-size", type=int, default=1)
            sub.add_argument("--grad-accum", type=int, default=8)
            sub.add_argument("--lr", type=float, default=1e-4)
            sub.add_argument("--comparison-tokens", type=int, default=96)
        if name in ("compare", "verify-reload", "chat"):
            sub.add_argument("--adapter", type=Path, help="默认使用原 Notebook 保存的适配器")
        if name in ("compare", "verify-reload"):
            sub.add_argument("--source", type=Path, help="baseline 或 comparison JSON 文件")
        if name == "chat":
            sub.add_argument("--question")
            sub.add_argument("--input-text", default="")
            sub.add_argument("--max-new-tokens", type=int, default=256)
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    kwargs = dict(project_dir=args.project_dir, output_dir=args.output_dir)
    mapping = {"samples": "sample_size", "val_size": "val_size", "max_chars": "max_chars",
               "max_length": "max_length", "seed": "seed", "epochs": "epochs", "batch_size": "batch_size",
               "grad_accum": "grad_accum_steps", "lr": "learning_rate", "comparison_tokens": "comparison_tokens"}
    for argument, field in mapping.items():
        if hasattr(args, argument):
            kwargs[field] = getattr(args, argument)
    config = Config(**kwargs)

    if args.command == "check-env":
        from environment import check_environment
        check_environment(config)
    elif args.command == "inspect-data":
        from data_loading import inspect_data
        inspect_data(config.data_path)
    elif args.command in ("prepare-data", "train"):
        from model_loading import load_tokenizer
        from data_processing import prepare_data
        from data_loading import load_prepared
        # 防止命令重复执行时覆盖一个已有训练实验。
        if args.command == "train" and config.adapter_dir.exists():
            raise FileExistsError("该输出目录已有适配器，请用 --output-dir 指定新的实验目录。")
        tokenizer = load_tokenizer(config)
        if args.command == "prepare-data" or not config.prepared_path.exists():
            payload = prepare_data(config, tokenizer)
        else:
            payload = load_prepared(config)
        if args.command == "train":
            from model_loading import load_model
            from data_loading import build_loaders
            from evaluation import record_baseline, compare_answers
            from training import train_model
            write_json(config.output_dir / "run_config.json", {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(config).items()
            })
            model, dtype = load_model(config, tokenizer, training=True)
            baseline = record_baseline(model, tokenizer, payload["val_records"], config)
            train_loader, val_loader = build_loaders(payload, tokenizer, config)
            train_model(model, tokenizer, train_loader, val_loader, dtype, config)
            compare_answers(model, tokenizer, baseline, config)
    else:
        adapter = args.adapter or config.original_output_dir / "adapter"
        from model_loading import load_tokenizer, load_model
        tokenizer = load_tokenizer(config, adapter)
        model, _ = load_model(config, tokenizer, adapter_dir=adapter)
        if args.command == "chat":
            from inference import chat
            chat(model, tokenizer, args.question, args.max_new_tokens, args.input_text)
        else:
            from evaluation import compare_answers, verify_answers
            filename = "baseline_before_sft.json" if args.command == "compare" else "comparison_after_sft.json"
            # 默认读取原实验记录；新实验可用 --source 指定自己的记录。
            source = args.source or config.original_output_dir / filename
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload["model_id"] != config.model_id:
                raise ValueError("比较记录的模型 ID 不一致。")
            if args.command == "compare":
                compare_answers(model, tokenizer, payload, config)
            elif not verify_answers(model, tokenizer, payload):
                raise RuntimeError("部分回答不一致，请检查适配器、生成配置或 GPU 数值差异。")


if __name__ == "__main__":
    main()
