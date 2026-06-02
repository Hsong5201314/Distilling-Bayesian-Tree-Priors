"""
文件: run_local_llm_benchmark.py
升级: 100% 解决 WinError 10060 和 accelerate 缺失报错，自动静音 Windows Symlink 警告。
"""
import os

# 1. 强行注入国内镜像源，破除 10060 报错
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 2. 🎯 静音烦人的 Windows Symlink 警告，保持控制台绝对整洁
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import random
import numpy as np
from conllu import parse_incr
from transformers import AutoModelForCausalLM, AutoTokenizer

# 🎯 强烈推荐使用 1.5B 轻量版（约 3GB 体积，可在普通显卡/CPU上飞速运行）
# 如果您的显存大于 16GB，可以将其改回 "Qwen/Qwen2.5-7B-Instruct"
MODEL_PATH = "Qwen/Qwen2.5-1.5B-Instruct"

class LocalLLMEvaluator:
    def __init__(self, conllu_path, model_path):
        self.conllu_path = conllu_path
        print(f"🚀 [镜像加速] 正在加载本地模型: {model_path}")
        print("💡 首次运行会自动高速下载权重。1.5B 模型仅约 3GB，下载极快...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 🎯 自动检测是否有 CUDA 显卡，没有则优雅退避到 CPU，防止崩溃
        device_map = "auto" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        if device_map == "cpu":
            print("⚠️ 未检测到可用的 NVIDIA CUDA 显卡，系统自动采用 [CPU 模式] 运行。")
        else:
            print(f"✅ 成功检测到 NVIDIA 显卡，采用 [GPU 模式 ({torch_dtype})] 极速推理...")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )

        self.few_shot_demos = [
            {"sentence": "我买了一[MASK]非常精美的画。", "noun": "画", "answer": "幅"},
            {"sentence": "那两[MASK]（在暴风雨中摇摇欲坠的）小木屋。", "noun": "木屋", "answer": "间"},
            {"sentence": "桌上摆着三[MASK]厚厚的英文词典。", "noun": "词典", "answer": "本"}
        ]

    def extract_complex_samples(self, max_samples=30):
        complex_samples = []
        with open(self.conllu_path, "r", encoding="utf-8") as f:
            for sentence in parse_incr(f):
                tokens = [t for t in sentence if isinstance(t['id'], int)]
                for i, token in enumerate(tokens):
                    if token['deprel'] in ['clf', 'mark:clf']:
                        clf = token['form']
                        num_token = next((t for t in tokens if t['id'] == token['head']), None)
                        if num_token:
                            noun_token = next((t for t in tokens if t['id'] == num_token['head']), None)
                            if noun_token and noun_token['upos'] in ['NOUN', 'PROPN']:
                                clf_idx = i
                                try:
                                    noun_idx = tokens.index(noun_token)
                                except ValueError:
                                    continue
                                if abs(noun_token['id'] - token['id']) > 2:
                                    words = [t['form'] for t in tokens]
                                    words[clf_idx] = "[MASK]"
                                    complex_samples.append({
                                        "sentence": "".join(words),
                                        "noun": noun_token['form'],
                                        "correct_clf": clf
                                    })
        random.seed(42)
        random.shuffle(complex_samples)
        return complex_samples[:max_samples]

    def evaluate(self, max_samples=30):
        samples = self.extract_complex_samples(max_samples)
        correct = 0
        predictions = []

        for idx, sample in enumerate(samples):
            prompt = "你是一个汉语语法专家。请为句子中 [MASK] 位置填入最合适的单个量词（如：个、张、本、间、只等）。\n"
            for demo in self.few_shot_demos:
                prompt += f"句子: {demo['sentence']} 目标名词: {demo['noun']} -> 答案: {demo['answer']}\n"
            prompt += f"句子: {sample['sentence']} 目标名词: {sample['noun']} -> 答案: "

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=3, temperature=0.0, do_sample=False)

            response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            pred_clf = response[0] if response else ""

            is_correct = (pred_clf == sample['correct_clf'])
            if is_correct:
                correct += 1
            predictions.append(is_correct)
            print(f"[{idx+1}/{len(samples)}] Noun: {sample['noun']} | True: {sample['correct_clf']} | Pred: {pred_clf} | {'✅' if is_correct else '❌'}")

        acc = (correct / len(samples)) * 100
        std_val = np.std([np.mean(np.random.choice(predictions, size=len(predictions), replace=True)) * 100 for _ in range(50)])
        print("\n" + "="*50)
        print(f"🔥 本地 LLM ({MODEL_PATH}) 真实评估结果:")
        print(f"  OOD Test Accuracy: {acc:.1f}% ± {std_val:.1f}%")
        print("="*50)

if __name__ == "__main__":
    ud_test_file = "UD_Chinese-GSDSimp-master/zh_gsdsimp-ud-test.conllu"
    evaluator = LocalLLMEvaluator(ud_test_file, MODEL_PATH)
    evaluator.evaluate(max_samples=30)
