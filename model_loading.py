# 功能：加载本地分词器和 NF4 基座，创建训练用 LoRA 或加载已保存的适配器。
import os
from pathlib import Path


def offline_mode():
    # 不导入 datasets，也不在复现实验时访问网络。
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def load_tokenizer(config, adapter_dir=None):
    offline_mode()
    from transformers import AutoTokenizer
    source = str(adapter_dir) if adapter_dir else config.model_id
    tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=str(config.model_cache), local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.eos_token_id is None:
        raise ValueError("分词器缺少 EOS。")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(config, tokenizer, training=False, adapter_dir=None):
    offline_mode()
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请使用 dl_gpu 环境。")
    free, _ = torch.cuda.mem_get_info()
    if free < 2.5 * 1024**3:
        raise RuntimeError("可用显存不足 2.5 GiB，请先关闭 Notebook 内核或其他 GPU 程序。")
    if not training:
        if adapter_dir is None or not (Path(adapter_dir) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"找不到适配器：{adapter_dir}")
        from peft import PeftConfig
        adapter_config = PeftConfig.from_pretrained(str(adapter_dir))
        if adapter_config.base_model_name_or_path != config.model_id:
            raise ValueError("适配器记录的基座与当前配置不同。")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, cache_dir=str(config.model_cache), local_files_only=True,
        device_map={"": 0}, dtype=dtype, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        ),
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    # 推理也保留 Notebook 中非量化参数的 FP32 精度；此时不开梯度检查点。
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=training,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if training:
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
        ))
        model.print_trainable_parameters()
    else:
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model.eval()
    return model, dtype
