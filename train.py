"""
WhatsApp Chat Fine-tuning - Anti-Overfitting Version
Max 700 steps, checkpoints every 100, aggressive eval, lower learning rate
"""

import json
import os
import random
from glob import glob
import torch
import gc
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from trl import SFTConfig, SFTTrainer
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
os.environ["HF_TOKEN"] = "my token here"

def get_lora_config():
    """Reduced LoRA rank to prevent overfitting"""
    return LoraConfig(
        r=8,  # Reduced from 16 - less capacity = less overfitting
        lora_alpha=16,  # Proportional scaling
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Fewer targets
        lora_dropout=0.1,  # Higher dropout for regularization
        task_type="CAUSAL_LM",
        bias="none",
    )

def load_conversations_simple():
    """Load conversations from preprocessed data"""
    print("📂 Loading conversation files...")
    data_files = sorted(glob("data/cleaned/*.json"))
    print(f"Found {len(data_files)} JSON files")

    all_conversations = []
    total_conversations = 0
    
    for file_path in data_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if isinstance(data, list):
                conversations_list = data
                file_convo_count = 0
                
                for convo_obj in conversations_list:
                    if isinstance(convo_obj, dict) and "messages" in convo_obj:
                        convo = convo_obj["messages"]
                        if isinstance(convo, list) and len(convo) >= 2:
                            all_conversations.append(convo)
                            file_convo_count += 1
                            total_conversations += 1
                    
                print(f"✅ {file_path}: Added {file_convo_count} conversations")
            else:
                print(f"⚠️  {file_path}: Expected top-level list, got {type(data)}")
            
        except Exception as e:
            print(f"❌ Error loading {file_path}: {e}")
            continue

    print(f"📊 Total conversations loaded: {total_conversations}")
    
    if all_conversations:
        print(f"\n🔍 First conversation structure:")
        print(f"Type: {type(all_conversations[0])}")
        print(f"Length: {len(all_conversations[0])} messages")
        for i, msg in enumerate(all_conversations[0][:2]):
            print(f"  Message {i}: {msg.get('role', 'N/A')} - {msg.get('content', 'N/A')[:50]}...")
    
    return all_conversations

def format_conversation(conversation, tokenizer):
    """Format conversation with truncation"""
    try:
        text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        
        tokens = tokenizer(text, truncation=True, max_length=1536)  # Shorter than 2048
        text = tokenizer.decode(tokens['input_ids'], skip_special_tokens=False)
        
        return text
    except Exception as e:
        print(f"Error formatting conversation: {e}")
        text = ""
        for msg in conversation:
            if msg["role"] == "user":
                text += f"<|start_header_id|>user<|end_header_id|>\n\n{msg['content']}<|eot_id|>\n\n"
            else:
                text += f"<|start_header_id|>assistant<|end_header_id|>\n\n{msg['content']}<|eot_id|>\n\n"
        
        if len(text) > 6000:
            text = text[:6000]
        return text

if __name__ == '__main__':
    print(f"🚀 Starting ANTI-OVERFITTING training with {MODEL_NAME}...")
    print("=" * 70)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n📥 Loading model...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        use_cache=False,
    )
    
    model = prepare_model_for_kbit_training(model)
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = 1536  # Shorter context

    lora_config = get_lora_config()
    print("\n⚙️ Adding LoRA adapters (reduced rank)...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    conversations = load_conversations_simple()
    
    if not conversations:
        print("❌ No conversations loaded!")
        exit()

    #validation split (85/15)
    random.seed(42)
    random.shuffle(conversations)
    split_idx = int(0.85 * len(conversations))
    train_conversations = conversations[:split_idx]
    val_conversations = conversations[split_idx:]
    
    print(f"\n📊 Dataset split:")
    print(f"   • Train: {len(train_conversations)} conversations")
    print(f"   • Val: {len(val_conversations)} conversations (15% for better eval)")

    def formatting_func(example):
        text = format_conversation(example["conversations"], tokenizer)
        return {"text": text} if text else {"text": ""}

    train_dataset = Dataset.from_list([{"conversations": convo} for convo in train_conversations])
    train_dataset = train_dataset.map(formatting_func, remove_columns=["conversations"])
    train_dataset = train_dataset.filter(lambda x: x["text"] and len(x["text"]) > 20)
    
    val_dataset = Dataset.from_list([{"conversations": convo} for convo in val_conversations])
    val_dataset = val_dataset.map(formatting_func, remove_columns=["conversations"])
    val_dataset = val_dataset.filter(lambda x: x["text"] and len(x["text"]) > 20)
    
    print(f"\n📊 Final dataset:")
    print(f"   • Train: {len(train_dataset)} examples")
    print(f"   • Val: {len(val_dataset)} examples")
    
    effective_batch = 1 * 4  # per_device * gradient_accumulation
    total_steps = (len(train_dataset) // effective_batch) * 1  # 1 epoch
    print(f"   • Expected steps for 1 epoch: ~{total_steps}")
    print(f"   • Will train for MAX 700 steps (early stop if better)")
    
    print("\n💡 Sample conversation:")
    print("-" * 70)
    sample = train_dataset[0]["text"]
    print(sample[:300] + "..." if len(sample) > 300 else sample)
    print("-" * 70)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n⚙️ Training configuration (ANTI-OVERFITTING):")
    print("=" * 70)
    
    training_args = SFTConfig(
        output_dir="output/llama3.1_anti_overfit",
        
        max_steps=700,                   # Hard stop at 700 steps
        num_train_epochs=10,             # High epoch count but will stop at 700 steps
        
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,   # Effective batch = 4
        
        learning_rate=1e-4,              # Reduced from 2e-4
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,                # More warmup
        
        eval_strategy="steps",
        eval_steps=50,                   # Eval every 50 steps (was 100)
        save_steps=100,                  # Checkpoint every 100 steps
        save_total_limit=7,              # Keep 7 checkpoints (100, 200, ..., 700)
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        
        weight_decay=0.1,               
        max_grad_norm=0.3,
        
        # Optimization
        optim="paged_adamw_8bit",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        
        # Logging
        logging_steps=10,
        logging_first_step=True,
        report_to="none",
        
        # Other
        seed=42,
        dataloader_pin_memory=torch.cuda.is_available(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
        group_by_length=True,
        
        # SFT specific
        dataset_text_field="text",
        packing=False,
    )
    
    print(f"✅ Key settings:")
    print(f"   • Max steps: 700 (hard stop)")
    print(f"   • Checkpoints: every 100 steps → 7 total")
    print(f"   • Eval: every 50 steps")
    print(f"   • Learning rate: 1e-4 (low)")
    print(f"   • Weight decay: 0.1 (high regularization)")
    print(f"   • LoRA rank: 8 (reduced capacity)")
    print(f"   • Early stopping: patience=5")
    print("=" * 70)

    print("\n🔄 Initializing trainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        args=training_args,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=5,      
                early_stopping_threshold=0.01  
            ),
        ],
    )

    print("\n🔥 Starting training...")
    print("⏱️  Expected duration: 1-2 hours")
    print("\n👀 What to watch for:")
    print("   ✅ GOOD: eval_loss close to train_loss (gap < 0.2)")
    print("   ⚠️  WARNING: eval_loss >> train_loss (gap > 0.5 = overfitting)")
    print("   🎯 BEST: Training stops early (< 700 steps) = found sweet spot")
    print("\nCheckpoints will be saved at:")
    print("   • output/llama3.1_anti_overfit/checkpoint-100")
    print("   • output/llama3.1_anti_overfit/checkpoint-200")
    print("   • ... up to checkpoint-700")
    print("\n" + "=" * 70 + "\n")
    
    try:
        train_result = trainer.train()
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user!")
    
    print("\n💾 Saving final model...")
    trainer.save_model("output/llama3.1_anti_overfit/final")
    
    print("\n✅ TRAINING COMPLETE!")
    
    # Show training summary
    print("\n" + "=" * 70)
    print("📊 TRAINING SUMMARY")
    print("=" * 70)
    
    if hasattr(trainer.state, 'log_history'):
        logs = trainer.state.log_history
        
        eval_losses = [log['eval_loss'] for log in logs if 'eval_loss' in log]
        train_losses = [log['loss'] for log in logs if 'loss' in log]
        
        if eval_losses and train_losses:
            best_eval = min(eval_losses)
            best_eval_step = [log['step'] for log in logs if log.get('eval_loss') == best_eval][0]
            final_train = train_losses[-1]
            gap = abs(final_train - best_eval)
            
            print(f"✅ Best eval loss: {best_eval:.4f} at step {best_eval_step}")
            print(f"📈 Final train loss: {final_train:.4f}")
            print(f"📊 Train/Val gap: {gap:.4f}")
            print(f"🏁 Total steps: {trainer.state.global_step}")
            print()
            
            if gap < 0.15:
                print("🎯 EXCELLENT - No overfitting! Use this checkpoint.")
                print(f"   → Best checkpoint: checkpoint-{best_eval_step}")
            elif gap < 0.3:
                print("✅ GOOD - Minimal overfitting")
                print(f"   → Recommended: checkpoint-{best_eval_step}")
            elif gap < 0.5:
                print("⚠️  MODERATE - Some overfitting detected")
                print(f"   → Try earlier checkpoint: {best_eval_step - 100}")
            else:
                print("❌ HIGH OVERFITTING - Use earlier checkpoint!")
                print(f"   → Use checkpoint-{max(100, best_eval_step - 200)}")
    
    print("=" * 70)

    # Quick test
    print("\n🧪 Testing model on 3 samples...")
    print("=" * 70)
    
    test_prompts = [
        "Hey what's up?",
        "How are you doing?",
        "What are you up to?",
    ]
    
    model.eval()
    
    for prompt in test_prompts:
        print(f"\n👤 You: {prompt}")
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except:
            text = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                temperature=0.7,
                top_p=0.85,
                top_k=40,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.3,
            )
        
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "assistant" in full_response:
            parts = full_response.split("assistant")
            if len(parts) > 1:
                response = parts[-1].strip()
                response = response.replace("<|eot_id|>", "").replace("<|end_header_id|>", "").strip()
        else:
            response = full_response.replace(text, "").strip()
        
        sentences = response.split('. ')
        if len(sentences) > 2:
            response = '. '.join(sentences[:2]) + '.'
        
        print(f"🤖 AI: {response}")
    
    print("\n" + "=" * 70)
    print("✅ Training complete!")
    print("\n📝 Next steps:")
    print("  1. Check the training summary above")
    print("  2. If gap < 0.3 → Use the best checkpoint for inference")
    print("  3. If responses above look natural → Good to go!")
    print("  4. If still hallucinating → Try checkpoint 200-400")
    print("  5. Update inference script with: ADAPTER_PATH = 'output/llama3.1_anti_overfit/checkpoint-XXX'")
    print("=" * 70 + "\n")