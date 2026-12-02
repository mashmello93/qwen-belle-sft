# 功能：执行混合精度、梯度累积、学习率调度、验证和 LoRA 参数保存。
import math

from config import write_json
from evaluation import evaluate_loss


def train_model(model, tokenizer, train_loader, val_loader, dtype, config):
    import torch
    from tqdm.auto import tqdm
    from transformers import get_linear_schedule_with_warmup
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("模型没有可训练参数，请创建训练用 LoRA。")
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0.01)
    total_updates = math.ceil(len(train_loader) / config.grad_accum_steps) * config.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, round(total_updates * 0.03)),
        num_training_steps=total_updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    initial_loss = evaluate_loss(model, val_loader, dtype, "训练前验证")
    print(f"训练前验证 loss：{initial_loss:.4f}", flush=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_loader.generator.manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats()
    loss_sum, token_count, updates = 0.0, 0, 0
    for epoch in range(config.epochs):
        progress = tqdm(train_loader, desc=f"SFT 第 {epoch + 1}/{config.epochs} 轮")
        for index, batch in enumerate(progress, 1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            window_start = ((index - 1) // config.grad_accum_steps) * config.grad_accum_steps
            window_size = min(config.grad_accum_steps, len(train_loader) - window_start)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"第 {index} 批的损失出现 NaN 或 Inf。")
            count = (batch["labels"][:, 1:] != -100).sum().item()
            loss_sum += loss.item() * count
            token_count += count
            # 与原 Notebook 一致：一个累积窗口内按小批次平均梯度。
            scaler.scale(loss / window_size).backward()
            if index % config.grad_accum_steps == 0 or index == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    updates += 1
                optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=f"{loss_sum / token_count:.4f}", updates=updates,
                                     lr=f"{scheduler.get_last_lr()[0]:.2e}")
    final_loss = evaluate_loss(model, val_loader, dtype, "训练后验证")
    # 本实验只训练注意力 LoRA，词嵌入未改动，不需要额外保存或查询词嵌入。
    model.save_pretrained(str(config.adapter_dir), safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(str(config.adapter_dir))
    metrics = {"epochs": config.epochs, "optimizer_steps": updates,
               "initial_val_loss": initial_loss, "final_val_loss": final_loss,
               "train_mean_loss": loss_sum / token_count,
               "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3}
    write_json(config.output_dir / "training_metrics.json", metrics)
    print("训练指标：", metrics, flush=True)
    print("适配器：", config.adapter_dir)
    return metrics
