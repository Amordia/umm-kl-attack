import argparse
import os

from models.wrapper import get_model
from attack.kl_attack import KLAttack
from evaluation.pipeline import Evaluator
from data.loader import get_optimization_loader, get_evaluation_bench

def main(args):
    print("=== Unsupervised Multimodal KL-Divergence Attack ===")
    print(f"Model: {args.model_name}")
    print(f"Attack Mode: {args.attack_mode}")

    # Load Model Wrapper
    model_wrapper = get_model(args.model_name, args.model_path, device="cuda")

    # Load Attack Module
    attacker = KLAttack(
        model_wrapper=model_wrapper,
        epsilon=args.epsilon,
        alpha=args.alpha,
        steps=args.steps,
        attack_mode=args.attack_mode,
        top_k=args.top_k
    )

    # Note: Optimization pool is only used if we need to pre-compute defensive feature spaces
    # For inference-time attack, we just attack directly on the evaluation bench images.
    
    # Evaluate POPE Hallucination Benchmark
    if args.eval_pope:
        pope_loader = get_evaluation_bench("pope", batch_size=args.batch_size)
        evaluator = Evaluator(model_wrapper, attacker, save_dir=args.save_dir)
        evaluator.evaluate_pope(pope_loader, run_attack=True)

    # Evaluate VQAv2
    if args.eval_vqa:
        vqa_loader = get_evaluation_bench("vqav2", batch_size=args.batch_size)
        evaluator = Evaluator(model_wrapper, attacker, save_dir=args.save_dir)
        evaluator.evaluate_vqa(vqa_loader, run_attack=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="LLaVA", help="Model wrapper name (LLaVA, Janus, Harmon)")
    parser.add_argument("--model_path", type=str, default="/data0/pretrained/LLaVA-1.5-7B")
    parser.add_argument("--attack_mode", type=str, default="forward_kl", choices=["forward_kl", "reverse_kl", "js_div"])
    parser.add_argument("--epsilon", type=float, default=16/255)
    parser.add_argument("--alpha", type=float, default=2/255)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=200, help="Vocabulary limitation for VRAM optimization")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_pope", action="store_true")
    parser.add_argument("--eval_vqa", action="store_true")
    parser.add_argument("--save_dir", type=str, default="results")

    args = parser.parse_args()
    main(args)
