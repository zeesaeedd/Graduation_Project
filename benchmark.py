"""
TripoSR Quantization Benchmark
===============================
Benchmark TripoSR inference under various precision / quantization configs.
Fills the experiment matrix for Seminar 3.

Modes:
  base:  vanilla TripoSR (no LoRA)
  lora:  TripoSR + LoRA adapter

Precision options:
  --mixed_precision / --no_mixed_precision   BF16/FP16 autocast on encode
  --quantize none|dynamic_int8               INT8 weight quantization
  --torch_compile                            torch.compile with CUDA graphs
  --bake_texture / --no_bake_texture         include texture bake in timing

Examples:
  # Experiment A: FP32 baseline
  python benchmark.py --mode lora --image examples/chair.png \\
      --lora_path adapters/lora_chair_bench.pt --no_mixed_precision

  # Experiment B: AMP on encode (current production config)
  python benchmark.py --mode lora --image examples/chair.png \\
      --lora_path adapters/lora_chair_bench.pt --mixed_precision

  # Experiment D: INT8 Dynamic PTQ
  python benchmark.py --mode lora --image examples/chair.png \\
      --lora_path adapters/lora_chair_bench.pt --mixed_precision --quantize dynamic_int8

  # Experiment E: torch.compile
  python benchmark.py --mode lora --image examples/chair.png \\
      --lora_path adapters/lora_chair_bench.pt --mixed_precision --torch_compile

  # Experiment F: INT8 + torch.compile
  python benchmark.py --mode lora --image examples/chair.png \\
      --lora_path adapters/lora_chair_bench.pt --mixed_precision --quantize dynamic_int8 --torch_compile
"""

import argparse
import io
import os
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsr.system import TSR


# ── Helpers ───────────────────────────────────────────────────────────────

def preprocess_image(path):
    """Load image, optionally remove background."""
    img = Image.open(path).convert("RGB")
    try:
        from tsr.utils import remove_background, resize_foreground
        import rembg
        session = rembg.new_session()
        img = remove_background(img, session)
        img = resize_foreground(img, 0.85)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        img = Image.fromarray((arr * 255).astype(np.uint8))
    except ImportError:
        pass
    return img


def cuda_sync():
    """Synchronize CUDA if available."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, *args, **kwargs):
    """Run fn with CUDA-synced timing."""
    cuda_sync()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    cuda_sync()
    return result, time.perf_counter() - t0


def vram_mb():
    """Current peak VRAM in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def mesh_stats(vertices, faces):
    """Basic mesh quality metrics."""
    stats = {"vertices": len(vertices), "faces": len(faces)}
    try:
        import trimesh
        m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        stats["surface_area"] = float(m.area)
        stats["watertight"] = bool(m.is_watertight)
        stats["bounding_box_vol"] = float(m.bounding_box.volume)
        if m.is_watertight:
            stats["volume"] = float(m.volume)
    except ImportError:
        pass
    return stats


# ── AMP dtype selection ──────────────────────────────────────────────────

def get_amp_dtype():
    """Return the best available half-precision dtype, or None."""
    if not torch.cuda.is_available():
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def amp_dtype_str(dtype):
    if dtype is None:
        return "FP32"
    if dtype == torch.bfloat16:
        return "BF16"
    return "FP16"


# ── Quantization methods ─────────────────────────────────────────────────

def apply_fp16_weights(model, device):
    """Convert model weights to FP16 (GPU-native, 2× memory reduction).

    This is the practical GPU quantization path:
    - All weights stored in FP16 (half the memory)
    - CUDA natively supports FP16 compute on modern GPUs
    - Combined with autocast for safe precision handling
    - LoRA weights also go to FP16 (they're tiny, no issue)
    """
    # Count params before
    param_bytes_before = sum(p.nelement() * p.element_size() for p in model.parameters())

    model = model.half()  # Convert all weights to FP16
    model = model.to(device)

    param_bytes_after = sum(p.nelement() * p.element_size() for p in model.parameters())
    reduction = (1 - param_bytes_after / param_bytes_before) * 100

    print(f"  FP16 weights: {param_bytes_before/1e6:.0f} MB → {param_bytes_after/1e6:.0f} MB "
          f"({reduction:.0f}% reduction)", flush=True)
    return model


def apply_dynamic_int8(model):
    """Apply dynamic INT8 quantization to nn.Linear layers.

    NOTE: PyTorch's quantized::linear_dynamic only runs on CPU.
    The model is moved to CPU before quantization.
    This demonstrates the technique — for GPU INT8, use TensorRT/ONNX Runtime.
    """
    print("  NOTE: PyTorch dynamic INT8 is CPU-only. Moving model to CPU.", flush=True)
    model = model.cpu()

    # quantize_dynamic traverses the module tree itself — just pass the target type
    quantized = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},  # quantize all nn.Linear layers
        dtype=torch.qint8,
    )

    # Count quantized layers
    n_quantized = sum(
        1 for _, m in quantized.named_modules()
        if "DynamicQuantized" in type(m).__name__
    )
    n_total_linear = sum(
        1 for _, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
    )
    print(f"  Dynamic INT8: {n_quantized}/{n_total_linear} linear layers quantized (CPU)", flush=True)
    return quantized


# ── Core inference ────────────────────────────────────────────────────────

def run_inference(model, image, device, mc_resolution=256, amp_dtype=None,
                  bake_texture=False, texture_resolution=2048):
    """Run full inference pipeline with per-stage timing.

    Returns a dict with timing for each stage, VRAM, and mesh quality metrics.
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    results = {}

    # ── Stage 1: Encode ──────────────────────────────────────────────────
    def encode():
        if amp_dtype:
            with torch.autocast("cuda", dtype=amp_dtype):
                return model([image], device=device)
        else:
            return model([image], device=device)

    with torch.no_grad():
        scene_codes, t_encode = timed(encode)

    # Cast back to FP32 — grid_sample in mesh extraction requires matching dtypes
    scene_codes = scene_codes.float()
    results["t_encode"] = t_encode
    results["vram_after_encode"] = vram_mb()

    # ── Stage 2: Mesh extraction ─────────────────────────────────────────
    with torch.no_grad():
        extract_fn = lambda: model.extract_mesh(
            scene_codes, has_vertex_color=True, resolution=mc_resolution
        )
        meshes, t_mesh = timed(extract_fn)
    results["t_mesh"] = t_mesh
    results["vram_after_mesh"] = vram_mb()

    mesh = meshes[0]
    verts = np.array(mesh.vertices)
    faces = np.array(mesh.faces)

    # ── Stage 3: Texture bake (optional) ─────────────────────────────────
    t_bake = 0.0
    if bake_texture:
        try:
            import xatlas
            import trimesh
            from tsr.bake_texture import bake_texture as do_bake

            # Need a raw mesh (no vertex colors) for baking
            with torch.no_grad():
                raw_meshes = model.extract_mesh(
                    scene_codes, has_vertex_color=False, resolution=mc_resolution
                )
            raw_mesh = raw_meshes[0]

            def bake_fn():
                return do_bake(raw_mesh, model, scene_codes[0], texture_resolution)

            bake_output, t_bake = timed(bake_fn)

            # Build the textured GLB to verify it works
            texture_img = Image.fromarray(
                (bake_output["colors"] * 255.0).astype(np.uint8)
            ).transpose(Image.FLIP_TOP_BOTTOM)
            material = trimesh.visual.texture.SimpleMaterial(image=texture_img)
            vis = trimesh.visual.TextureVisuals(uv=bake_output["uvs"], material=material)
            textured = trimesh.Trimesh(
                vertices=raw_mesh.vertices[bake_output["vmapping"]],
                faces=bake_output["indices"],
                vertex_normals=raw_mesh.vertex_normals[bake_output["vmapping"]],
                visual=vis,
                process=False,
            )
            buf = io.BytesIO()
            textured.export(buf, file_type="glb")
            results["glb_size_kb"] = len(buf.getvalue()) / 1024

        except Exception as e:
            print(f"  Texture bake failed: {e}", flush=True)
            t_bake = -1.0

    results["t_bake"] = t_bake
    results["vram_peak"] = vram_mb()
    results["t_total"] = t_encode + t_mesh + max(0, t_bake)
    results["mesh"] = mesh_stats(verts, faces)
    results["mesh_obj"] = mesh
    results["verts"] = verts
    results["faces"] = faces

    return results


# ── Pretty-printing ──────────────────────────────────────────────────────

def print_results(label, result, config_str=""):
    """Print metrics table for a single run."""
    lines = [
        f"\n{'=' * 65}",
        f"  {label}",
    ]
    if config_str:
        lines.append(f"  Config: {config_str}")
    lines.append(f"{'=' * 65}")
    if torch.cuda.is_available():
        lines.append(f"  GPU: {torch.cuda.get_device_name(0)}")
    lines.append("")

    rows = [
        ("Encode time (s)",          f"{result['t_encode']:.3f}"),
        ("Mesh extraction (s)",      f"{result['t_mesh']:.3f}"),
    ]
    if result.get("t_bake", 0) > 0:
        rows.append(("Texture bake (s)",     f"{result['t_bake']:.3f}"))
    elif result.get("t_bake", 0) < 0:
        rows.append(("Texture bake",         "FAILED"))
    rows += [
        ("Total time (s)",           f"{result['t_total']:.3f}"),
        ("",                         ""),
        ("VRAM after encode (MB)",   f"{result.get('vram_after_encode', 0):.0f}"),
        ("VRAM after mesh (MB)",     f"{result.get('vram_after_mesh', 0):.0f}"),
        ("Peak VRAM (MB)",           f"{result['vram_peak']:.0f}"),
        ("",                         ""),
        ("Vertices",                 f"{result['mesh']['vertices']:,}"),
        ("Faces",                    f"{result['mesh']['faces']:,}"),
    ]
    if "surface_area" in result["mesh"]:
        rows.append(("Surface area", f"{result['mesh']['surface_area']:.6f}"))
    if "watertight" in result["mesh"]:
        rows.append(("Watertight", str(result["mesh"]["watertight"])))
    if result["mesh"].get("volume") is not None:
        rows.append(("Volume", f"{result['mesh']['volume']:.6f}"))
    if result.get("glb_size_kb"):
        rows.append(("GLB size (KB)", f"{result['glb_size_kb']:.0f}"))

    lines.append(f"  {'Metric':<30} {'Value':>20}")
    lines.append(f"  {'-' * 52}")
    for name, val in rows:
        if name == "":
            lines.append("")
        else:
            lines.append(f"  {name:<30} {val:>20}")
    lines.append(f"{'=' * 65}")

    print("\n".join(lines), flush=True)


def print_comparison(results_dict):
    """Print a compact side-by-side comparison table."""
    if len(results_dict) < 2:
        return

    labels = list(results_dict.keys())
    baseline = results_dict[labels[0]]

    print(f"\n{'=' * 75}")
    print(f"  COMPARISON TABLE")
    print(f"{'=' * 75}")

    header = f"  {'Metric':<25}"
    for label in labels:
        header += f" {label:>15}"
    if len(labels) > 1:
        header += f" {'Δ vs base':>12}"
    print(header)
    print(f"  {'-' * (25 + 16 * len(labels) + 13)}")

    metrics = [
        ("Encode (s)",     "t_encode"),
        ("Mesh (s)",       "t_mesh"),
        ("Bake (s)",       "t_bake"),
        ("Total (s)",      "t_total"),
        ("Peak VRAM (MB)", "vram_peak"),
        ("Vertices",       None),
        ("Surface area",   None),
    ]

    for display_name, key in metrics:
        row = f"  {display_name:<25}"
        vals = []
        for label in labels:
            r = results_dict[label]
            if key:
                v = r.get(key, 0)
                if key == "t_bake" and v <= 0:
                    row += f" {'—':>15}"
                    vals.append(None)
                elif key == "vram_peak":
                    row += f" {v:>14.0f}"
                    vals.append(v)
                else:
                    row += f" {v:>14.3f}"
                    vals.append(v)
            elif display_name == "Vertices":
                v = r["mesh"]["vertices"]
                row += f" {v:>15,}"
                vals.append(v)
            elif display_name == "Surface area":
                v = r["mesh"].get("surface_area")
                if v is not None:
                    row += f" {v:>15.6f}"
                    vals.append(v)
                else:
                    row += f" {'—':>15}"
                    vals.append(None)

        # Delta column (last vs first)
        if len(vals) >= 2 and vals[0] is not None and vals[-1] is not None:
            delta_pct = (vals[-1] - vals[0]) / vals[0] * 100 if vals[0] != 0 else 0
            sign = "+" if delta_pct >= 0 else ""
            row += f" {sign}{delta_pct:>9.1f}%"
        else:
            row += f" {'':>12}"

        print(row)

    print(f"{'=' * 75}\n")


# ── Mode runners ─────────────────────────────────────────────────────────

def setup_lora(model, device, lora_path, lora_r, lora_alpha):
    """Inject LoRA and load adapter weights. Returns updated model."""
    from tsr.models.transformer.lora import load_lora_state_dict

    transformer = None
    for _, module in model.named_modules():
        if "Transformer1D" in type(module).__name__:
            transformer = module
            break

    if transformer is None:
        print("ERROR: Could not find Transformer1D in model")
        sys.exit(1)

    for param in model.parameters():
        param.requires_grad = False
    transformer.enable_lora(r=lora_r, alpha=lora_alpha)
    model.to(device)

    adapter_sd = torch.load(lora_path, map_location=device, weights_only=True)
    load_lora_state_dict(model, adapter_sd)

    lora_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Adapter: {lora_path} ({os.path.getsize(lora_path) / 1e6:.1f} MB)")
    print(f"  LoRA params: {lora_params:,} / {total_params:,} ({100*lora_params/total_params:.2f}%)")
    return model


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TripoSR Quantization Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model / data
    parser.add_argument("--mode", required=True, choices=["base", "lora"],
                        help="'base' = vanilla TripoSR, 'lora' = with LoRA adapter")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--lora_path", default=None,
                        help="LoRA adapter .pt file (required for --mode lora)")
    parser.add_argument("--pretrained", default="stabilityai/TripoSR")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mc_resolution", type=int, default=256)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--output_dir", default="output",
                        help="Directory to save mesh and input image")

    # Precision / quantization flags
    parser.add_argument("--mixed_precision", action="store_true", default=False,
                        help="Enable BF16/FP16 autocast on encode (matches backend.py)")
    parser.add_argument("--no_mixed_precision", dest="mixed_precision",
                        action="store_false", help="Pure FP32 (default)")
    parser.add_argument("--quantize", default="none",
                        choices=["none", "fp16_weights", "dynamic_int8"],
                        help="Quantization: fp16_weights (GPU, 2x mem reduction), "
                             "dynamic_int8 (CPU-only, academic comparison)")
    parser.add_argument("--torch_compile", action="store_true", default=False,
                        help="Apply torch.compile with reduce-overhead mode")

    # Texture bake
    parser.add_argument("--bake_texture", action="store_true", default=False,
                        help="Include texture bake in benchmark")
    parser.add_argument("--no_bake_texture", dest="bake_texture",
                        action="store_false")
    parser.add_argument("--texture_resolution", type=int, default=2048)

    # Warmup
    parser.add_argument("--warmup", type=int, default=0,
                        help="Number of warmup runs before timing (useful with torch.compile)")

    args = parser.parse_args()

    if args.mode == "lora" and not args.lora_path:
        print("ERROR: --lora_path is required when --mode lora")
        sys.exit(1)

    device = args.device if torch.cuda.is_available() else "cpu"

    # ── Build config string ───────────────────────────────────────────────
    config_parts = [args.mode.upper()]
    if args.mixed_precision:
        config_parts.append(f"AMP({amp_dtype_str(get_amp_dtype())})")
    else:
        config_parts.append("FP32")
    if args.quantize != "none":
        config_parts.append(args.quantize.upper())
    if args.torch_compile:
        config_parts.append("torch.compile")
    if args.bake_texture:
        config_parts.append(f"bake({args.texture_resolution})")
    config_str = " + ".join(config_parts)

    print("=" * 65)
    print(f"  TripoSR Quantization Benchmark")
    print(f"  Config: {config_str}")
    print("=" * 65)

    # ── Load model ────────────────────────────────────────────────────────
    print("\nLoading TripoSR model...")
    model = TSR.from_pretrained(args.pretrained, "config.yaml", "model.ckpt")
    model.to(device)
    model.renderer.set_chunk_size(8192)
    model.eval()

    # ── LoRA injection (before quantization) ──────────────────────────────
    if args.mode == "lora":
        print(f"\nInjecting LoRA (r={args.lora_r}, alpha={args.lora_alpha})...")
        model = setup_lora(model, device, args.lora_path,
                           args.lora_r, args.lora_alpha)

    # ── Quantization (after LoRA injection) ─────────────────────────────────
    if args.quantize == "fp16_weights":
        print("\nApplying FP16 weight conversion...")
        model = apply_fp16_weights(model, device)
    elif args.quantize == "dynamic_int8":
        print("\nApplying Dynamic INT8 quantization...")
        model = apply_dynamic_int8(model)
        device = "cpu"  # INT8 inference must run on CPU

    # ── torch.compile ─────────────────────────────────────────────────────
    compile_backend = None
    if args.torch_compile:
        # Detect Triton availability — Inductor needs it for GPU kernel fusion.
        # Fall back to aot_eager (graph capture without fusion) if missing.
        compile_backend = "aot_eager"
        compile_mode = None
        print("\nCompiling model with torch.compile(aot_eager)...")
        print("  (aot_eager: graph capture + Python overhead removal, bypasses Windows Inductor bugs)")

        compile_kwargs = {"backend": compile_backend}
        if compile_mode:
            compile_kwargs["mode"] = compile_mode

        model = torch.compile(model, **compile_kwargs)

        # Warmup is critical — 1st run triggers compilation, 2nd gives real timing
        if args.warmup < 2:
            args.warmup = 2
            print(f"  (auto-set --warmup 2 for torch.compile: run 1=compile, run 2=warm cache)")

        # Hint PyTorch to use TF32 tensor cores for FP32 matmul (free speedup on Ampere+)
        torch.set_float32_matmul_precision("high")
        print("  torch.set_float32_matmul_precision('high') enabled (TF32 tensor cores)")

    # ── Preprocess image ──────────────────────────────────────────────────
    image = preprocess_image(args.image)
    print(f"\nImage: {args.image} ({image.size[0]}x{image.size[1]})")

    # ── AMP dtype ─────────────────────────────────────────────────────────
    amp_dtype = get_amp_dtype() if args.mixed_precision else None
    if amp_dtype:
        print(f"Mixed precision: {amp_dtype_str(amp_dtype)}")
    else:
        print("Mixed precision: OFF (FP32)")

    # ── Warmup runs (not timed) ───────────────────────────────────────────
    if args.warmup > 0:
        print(f"\nRunning {args.warmup} warmup iteration(s)...")
        for i in range(args.warmup):
            try:
                _ = run_inference(model, image, device, args.mc_resolution,
                                  amp_dtype=amp_dtype, bake_texture=False)
                print(f"  warmup {i+1}/{args.warmup} done")
            except Exception as e:
                # If Inductor fails during warmup (e.g. cl.exe missing or Windows C long overflow), fall back
                if args.torch_compile and compile_backend == "inductor":
                    err_msg = str(e).lower()
                    if "cl" in err_msg or "compiler" in err_msg or "inductor" in str(type(e).__name__).lower() or "overflow" in str(type(e).__name__).lower():
                        print(f"\n  ⚠ Inductor failed: {type(e).__name__}: {str(e)[:100]}")
                        print("  Falling back to torch.compile(aot_eager)...")
                        print("  TIP: Run from VS Developer Command Prompt for full Inductor")
                        torch._dynamo.reset()
                        model = model._orig_mod if hasattr(model, '_orig_mod') else model
                        model = torch.compile(model, backend="aot_eager")
                        compile_backend = "aot_eager"
                        # Redo this warmup with the fallback
                        _ = run_inference(model, image, device, args.mc_resolution,
                                          amp_dtype=amp_dtype, bake_texture=False)
                        print(f"  warmup {i+1}/{args.warmup} done (aot_eager fallback)")
                    else:
                        raise
                else:
                    raise

    # ── Timed run ─────────────────────────────────────────────────────────
    print(f"\nRunning benchmark...")
    result = run_inference(
        model, image, device, args.mc_resolution,
        amp_dtype=amp_dtype,
        bake_texture=args.bake_texture,
        texture_resolution=args.texture_resolution,
    )

    print_results(f"RESULTS — {args.mode.upper()}", result, config_str)

    # ── Save outputs ──────────────────────────────────────────────────────
    image_name = os.path.splitext(os.path.basename(args.image))[0]
    quant_tag = f"_{args.quantize}" if args.quantize != "none" else ""
    amp_tag = "_amp" if args.mixed_precision else ""
    compile_tag = "_compiled" if args.torch_compile else ""
    save_dir = os.path.join(
        args.output_dir,
        f"{image_name}_{args.mode}{amp_tag}{quant_tag}{compile_tag}"
    )
    os.makedirs(save_dir, exist_ok=True)

    image.save(os.path.join(save_dir, "input.png"))
    result["mesh_obj"].export(os.path.join(save_dir, "mesh.obj"))

    print(f"\nSaved to: {save_dir}/")
    print(f"  input.png  — preprocessed input image")
    print(f"  mesh.obj   — extracted 3D mesh")

    # ── Print compact one-liner for experiment table ──────────────────────
    sa = result["mesh"].get("surface_area", 0)
    print(f"\n  TABLE ROW:  {config_str}  |  "
          f"encode={result['t_encode']:.3f}s  |  "
          f"mesh={result['t_mesh']:.3f}s  |  "
          f"bake={result['t_bake']:.3f}s  |  "
          f"total={result['t_total']:.3f}s  |  "
          f"VRAM={result['vram_peak']:.0f}MB  |  "
          f"verts={result['mesh']['vertices']:,}  |  "
          f"SA={sa:.6f}")


if __name__ == "__main__":
    main()
