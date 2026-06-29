import os
import subprocess
import re

# Map image names to their corresponding LoRA adapters
IMAGE_LORA_MAP = {
    "chair.png": "lora_chair_bench.pt",
    "bench.png": "lora_chair_bench.pt",
    "desk.png": "lora_table_desk.pt",
    "table.png": "lora_table_desk.pt",
    "sofa.png": "lora_sofa_stool.pt",
    "bookshelf.png": "lora_cabinet_bookshelf.pt",
    "wardrobe.png": "lora_bed_wardrobe.pt"
}

def extract_metrics(output: str):
    # Pattern: TABLE ROW:  ...  |  encode=0.221s  |  mesh=1.637s  |  bake=0.000s  |  total=1.858s  |  VRAM=1791MB
    pattern = re.compile(r"encode=([0-9.]+)s.*?mesh=([0-9.]+)s.*?total=([0-9.]+)s.*?VRAM=([0-9]+)MB")
    for line in output.split('\n'):
        if "TABLE ROW:" in line:
            match = pattern.search(line)
            if match:
                return {
                    "encode": float(match.group(1)),
                    "mesh": float(match.group(2)),
                    "total": float(match.group(3)),
                    "vram": float(match.group(4))
                }
    return None

def main():
    examples_dir = "examples"
    adapter_dir = "adapters"
    
    if not os.path.exists(examples_dir):
        print(f"Error: {examples_dir} directory not found.")
        return

    images = [f for f in os.listdir(examples_dir) if f.endswith('.png') or f.endswith('.jpg')]
    
    if not images:
        print(f"No images found in {examples_dir}.")
        return

    print(f"Found {len(images)} images for batch benchmarking.")
    print("This script will compare the 'Normal TripoSR' vs 'Our Current Optimized Architecture'.")
    print("========================================================================\n")

    results = {}

    for img in images:
        img_path = os.path.join(examples_dir, img)
        lora_file = IMAGE_LORA_MAP.get(img)
        
        if not lora_file:
            print(f"Skipping {img}: No matching LoRA mapped.")
            continue
            
        lora_path = os.path.join(adapter_dir, lora_file)
        
        print(f"-> Benchmarking Image: {img}")
        
        # 1. Run Normal TripoSR (Baseline: No LoRA, No Compile, FP32)
        print("   [1/2] Running Normal TripoSR (Baseline)...")
        cmd_base = [
            "python", "benchmark.py",
            "--mode", "base",
            "--image", img_path,
            "--warmup", "1"
        ]
        res_base = None
        try:
            output_base = subprocess.run(cmd_base, capture_output=True, text=True, check=True).stdout
            res_base = extract_metrics(output_base)
        except subprocess.CalledProcessError as e:
            print(f"   [Error] Baseline failed: {e}")
            
        # 2. Run Optimized Architecture (LoRA, Config E: aot_eager + AMP)
        print("   [2/2] Running Optimized Architecture (LoRA + Config E)...")
        cmd_opt = [
            "python", "benchmark.py",
            "--mode", "lora",
            "--image", img_path,
            "--lora_path", lora_path,
            "--mixed_precision",
            "--torch_compile",
            "--warmup", "1"
        ]
        res_opt = None
        try:
            output_opt = subprocess.run(cmd_opt, capture_output=True, text=True, check=True).stdout
            res_opt = extract_metrics(output_opt)
        except subprocess.CalledProcessError as e:
            print(f"   [Error] Optimized run failed: {e}")

        if res_base and res_opt:
            speedup = res_base['total'] / res_opt['total']
            print(f"   [Result] Baseline: {res_base['total']:.3f}s | Optimized: {res_opt['total']:.3f}s | Speedup: {speedup:.1f}x\n")
            results[img] = {"base": res_base, "opt": res_opt}
        else:
            print(f"   [Failed] Could not extract metrics for {img}\n")

    if results:
        print("========================================================================")
        print("                 BATCH BENCHMARK COMPARISON SUMMARY")
        print("========================================================================")
        
        avg_base_tot = sum(r['base']['total'] for r in results.values()) / len(results)
        avg_opt_tot = sum(r['opt']['total'] for r in results.values()) / len(results)
        
        avg_base_enc = sum(r['base']['encode'] for r in results.values()) / len(results)
        avg_opt_enc = sum(r['opt']['encode'] for r in results.values()) / len(results)
        
        avg_base_vram = sum(r['base']['vram'] for r in results.values()) / len(results)
        avg_opt_vram = sum(r['opt']['vram'] for r in results.values()) / len(results)
        
        avg_speedup = avg_base_tot / avg_opt_tot
        
        print(f"{'Metric':<25} | {'Normal TripoSR':<15} | {'Our Architecture':<18} | {'Difference':<10}")
        print("-" * 75)
        print(f"{'Average Encode Time':<25} | {avg_base_enc:>14.3f}s | {avg_opt_enc:>17.3f}s | {(avg_base_enc / avg_opt_enc):>9.1f}x faster")
        print(f"{'Average Total Time':<25} | {avg_base_tot:>14.3f}s | {avg_opt_tot:>17.3f}s | {avg_speedup:>9.1f}x faster")
        print(f"{'Average Peak VRAM':<25} | {avg_base_vram:>13.0f} MB | {avg_opt_vram:>16.0f} MB | {avg_base_vram - avg_opt_vram:+.0f} MB")
        print("========================================================================")

if __name__ == "__main__":
    main()
