## 1. Title Slide

**FurnishAR: Single-Image 3D Furniture Reconstruction with Semantic LoRA Routing and GPU-Native Optimization**

**Graduation Seminar**  
**Date:** [Insert Date]  
**Team:** Ziad Saeed, Mostafa Faheem, Ahmed Essam, Mariam Ahmed, Mariam Khaled, Arwa Abozlima  
**University:** [Insert University]  
**Supervisor:** [Insert Supervisor Name]  

> 🎤 Speaker note: Welcome the evaluators (doctors and professors). State our core thesis: we have built an end-to-end pipeline that takes a single photo, rebuilds it as a 3D mesh using category-specialized AI, and delivers it to a phone in AR, natively, without any app installation. Set the expectation early: "Today, we will not be showing frontend code. We will focus entirely on the ML pipeline, optimization engineering, precision bug fixes, and our mathematical benchmark results on consumer hardware."

---

## 2. Introduction

**What is FurnishAR?**
FurnishAR is an AI-powered system that bridges the gap between 2D images and interactive 3D spaces. It takes a single 2D photo of furniture, reconstructs a fully interactive 3D model, and delivers it via WebXR AR to any smartphone with zero app installation.

**The Full Model Stack:**
Our pipeline integrates multiple specialized models: `rembg` (background removal), `SAM` (precise segmentation), `CLIP` (semantic routing), and a LoRA-adapted `TripoSR` (3D reconstruction).

**Pipeline Architecture:**
```text
┌──────────────┐     ┌──────────────┐     ┌────────────────┐     ┌──────────────┐
│   Photo In   │ ──► │  SAM / rembg │ ──► │ CLIP Classify  │ ──► │  LoRA Route  │
│  (upload)    │     │ segmentation │     │ (zero-shot)    │     │  (hot-swap)  │
└──────────────┘     └──────────────┘     └──────┬─────────┘     └──────┬───────┘
                                                 │ Reject if            │
                                                 │ non-furniture        ▼
┌──────────────┐     ┌──────────────┐     ┌────────────────┐     ┌──────────────┐
│  QR → Phone  │ ◄── │  GLB Export  │ ◄── │  Mesh Extract  │ ◄── │  TripoSR     │
│  WebXR AR    │     │  (trimesh)   │     │  (marching c.) │     │  Inference   │
└──────────────┘     └──────────────┘     └────────────────┘     └──────────────┘
```

> 🎤 Speaker note: Walk the panel through the ASCII diagram left-to-right. Emphasize that the user uploads a single image, and we handle segmentation, zero-shot classification, dynamic adapter loading, and mesh extraction, outputting a QR code. Anticipate question: "Why so many models?" Answer: "Because monolithic models are too slow and rigid. A modular pipeline allows us to optimize each discrete stage and hot-swap components, as we will demonstrate."

---

## 3. Problem Definition and Motivation

Single-image 3D reconstruction is fundamentally an **ill-posed problem** — an infinite number of 3D shapes can project to the exact same 2D image.

- **The Photogrammetry Limitation:** Traditional methods require multi-view captures (10–100 images), which is impractical for everyday consumer use.
- **The AR Friction:** Existing AR furniture applications require users to install native apps and manually select from pre-modeled, proprietary 3D libraries.
- **The Open-Source Gap:** Currently, no existing open-source pipeline combines:
  1. Zero-shot semantic routing
  2. LoRA specialization for geometry
  3. Single-image reconstruction
  4. Zero-install AR delivery

**Core Research Questions:**
- Can we accurately reconstruct 3D meshes from a single view on consumer GPUs?
- Can dynamic LoRA routing improve category-specific geometry without loading multiple base models?
- Can we aggressively optimize a multi-stage PyTorch pipeline to achieve sub-2-second latency?

> 🎤 Speaker note: Doctors want to know *why* this is hard. Use the phrase "fundamentally ill-posed problem" — it shows mathematical maturity. Make it clear that traditional photogrammetry is solved, but single-view inference is an active research frontier. We are solving a heavy ML systems-engineering problem by pipelining these models together efficiently.

---

## 4. Objectives

- Reconstruct geometrically accurate 3D furniture meshes from a single RGB image.
- Route to category-specialized LoRA adapters using zero-shot CLIP classification without retraining.
- Achieve **sub-2-second** inference on consumer GPU hardware (NVIDIA RTX 4060).
- Reduce model VRAM footprint below **4.5 GB total** across all loaded models.
- Maintain geometric quality deviation below **0.1%** vs FP32 baseline across all optimization configs.
- Deliver reconstructed models to mobile AR without native app installation via WebXR.

> 🎤 Speaker note: Read these as hard engineering targets. If a doctor asks how we measure "accuracy" in an ill-posed problem, refer to our benchmark harness that compares surface area deviations across precision optimizations to ensure our speedups don't degrade the baseline geometry.

---

## 5. System Architecture — Project Phases

The FurnishAR pipeline is engineered in six discrete phases:

1. **Phase 1:** Background Removal & Segmentation (`rembg u2net` + `SAM vit_b`)
2. **Phase 2:** Zero-Shot Semantic Classification & Outlier Rejection (`CLIP ViT-B/32`, 11 labels)
3. **Phase 3:** LoRA Adapter Routing & Hot-Swap (rank 8, alpha 16, 0.91% of 423M params, <5ms swap)
4. **Phase 4:** Single-Image 3D Reconstruction (`TripoSR`, triplane NeRF, marching cubes 256³)
5. **Phase 5:** GPU Optimization Layer (AMP BF16, `torch.compile` aot_eager, TF32 matmul)
6. **Phase 6:** Mesh Export & AR Delivery (GLB with vertex colors, WebXR, QR code)

**Models loaded at startup:**
| Model | Size | Device |
|-------|------|--------|
| rembg (u2net) | 176 MB | CPU |
| SAM (vit_b) | 375 MB | GPU |
| CLIP (ViT-B/32) | 605 MB | GPU |
| TripoSR | 1.68 GB | GPU |

> 🎤 Speaker note: This slide sets up the technical deep dive. Point out that we manage over 2.8 GB of model weights simultaneously. Note the explicit handoffs between CPU (rembg) and GPU (SAM, CLIP, TripoSR). Evaluators will appreciate that we mapped out the hardware allocation carefully.

---

## 6. Phase Descriptions — Scientific Basis

### Phase 1 & 2: Segmentation and Semantic Routing
- **rembg + SAM:** We use `u2net` for coarse background removal, passing bounding boxes to `SAM vit_b` for precise, prompted segmentation. A dual-model approach prevents the jagged edges of standard `rembg`.
- **CLIP Zero-Shot:** We use zero-shot inference over a fine-tuned classifier because it generalizes instantly. We use 11 labels, crucially including an outlier label ("something else, not furniture") to aggressively reject invalid inputs and prevent GPU waste.

### Phase 3: LoRA Architecture
- **Mathematical Basis:** LoRA decomposes weight updates as $\Delta W = A \cdot B$ where $A \in \mathbb{R}^{d \times r}$ and $B \in \mathbb{R}^{r \times k}$.
- With rank $r=8$, we introduce only **~3.8M trainable parameters** (0.91% of the 423M total). This allows category specialization (chair, table, sofa, bed, cabinet) without loading five 1.68 GB models. We use in-place `Tensor.copy_()` to hot-swap these in **<5ms**.

### Phase 4 & 5: TripoSR and GPU Optimization
- **TripoSR:** A transformer encoder maps the image to triplane features, a NeRF decoder queries it, and marching cubes extracts the mesh at a $256^3$ resolution.
- **Optimization:** We utilize `torch.compile` (`aot_eager` graph tracing) to eliminate Python overhead, AMP BF16 autocast for mixed precision, and TF32 matmul for Tensor Core acceleration.
- **Precision Boundary Engineering:** We discovered and fixed three deep PyTorch/C++ dtype bugs:
  1. `F.grid_sample` mismatch fixed via `rearrange(indices2D, ...).to(dtype=triplane.dtype)`
  2. MLP decoder mismatch fixed via just-in-time casting: `out.to(dtype=next(decoder.parameters()).dtype)`
  3. `torchmcubes` C++ FP32 hard requirement fixed via explicit `.float()` bridges.

> 🎤 Speaker note: This is a dense, high-impact slide. If a doctor asks why we didn't train a resnet classifier instead of CLIP, answer: "CLIP gives us dynamic outlier rejection for free. A resnet would confidently misclassify a dog as a chair. CLIP knows a dog is 'something else'." For the PyTorch bugs, emphasize that we didn't just use optimization APIs; we had to debug the framework's C++ precision boundaries to make them work.

---

## 7. Datasets

Our system integrates models trained on massive, distinct datasets:

- **TripoSR Base:** Pretrained on **Objaverse**, containing over 800,000 diverse 3D objects.
- **CLIP:** Pretrained by OpenAI on **400M** image-text pairs (WIT dataset).
- **SAM:** Pretrained by Meta on **SA-1B**, the largest segmentation dataset (1B masks, 11M images).

**LoRA Adapters:**
- Training data for LoRA adapters: **[TO BE FILLED — number of images, source, augmentation strategy]**
- The adapters were fine-tuned on domain-specific furniture renders to specialize the base TripoSR geometry priors.

**Benchmark Test Set:**
- Currently evaluated on a single robust image per category (e.g., `chair.png` at 514×514). A comprehensive multi-image benchmark across all categories is pending for future work.

> 🎤 Speaker note: Be completely transparent here. We are standing on the shoulders of foundation models (Objaverse, SA-1B). If the panel asks about the LoRA training data, admit if it was a custom limited set and state that the architecture's validity (the hot-swap and routing) is proven regardless of the dataset size.

---

## 8. Experimental Results

### 8a. Benchmark Setup
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU
- **Test Input:** `chair.png` (514×514 resolution)
- **Harness:** A custom 6-configuration precision/quantization CLI benchmark (`benchmark.py`)
- **Metrics Tracked:** Per-stage timing (encode, mesh), per-stage VRAM tracking, model size, and geometric surface area deviation.

> 🎤 Speaker note: We built our own profiling harness to measure exactly where the time and memory were going. This was a methodical, data-driven engineering investigation, not trial-and-error tuning.

---

### 8b. Full Results Table

| Config | Encode | Mesh | Total | Encode VRAM | Peak VRAM | Model Size | Surface Area Δ |
|--------|--------|------|-------|-------------|-----------|------------|----------------|
| A. FP32 baseline | 5.612s | 3.727s | 9.339s | 2,073 MB | 4,253 MB | 1,693 MB | — |
| B. AMP(BF16) | 3.782s | 5.663s | 9.445s | 1,871 MB | 4,253 MB | 1,693 MB | +0.030% |
| C. FP16 weights | 4.010s | 6.797s | 10.807s | 1,089 MB | 3,484 MB | 846 MB | +0.036% |
| D. FP32 + compile | 0.506s | 1.530s | 2.036s | 1,941 MB | 4,253 MB | 1,693 MB | +0.009% |
| **E. AMP + compile** | **0.221s** | **1.637s** | **1.858s** | **1,791 MB** | **4,253 MB** | **1,693 MB** | **−0.045%** |
| **F. FP16+AMP+compile**| **0.226s** | **1.784s** | **2.010s** | **1,016 MB** | **3,484 MB** | **846 MB** | **+0.091%** |

> 🎤 Speaker note: Walk through the table. Highlight row E as the ultimate speed winner (1.858s) and row F as the memory winner (halving the model size to 846 MB). Note that all surface area deviations are under 0.1%, meaning optimization caused zero noticeable geometry degradation.

---

### 8c. Key Findings

- **`torch.compile` Dominates:** Achieved an **11× encode speedup** and **4.6× total speedup**. *Why?* TripoSR executes hundreds of small GPU operations. Graph tracing eliminates the Python dispatch overhead, which was the true bottleneck.
- **AMP Alone is Negligible:** Without compilation, BF16 compute didn't improve times because Python overhead masked any GPU compute gains.
- **FP16 Weights:** yielded memory savings (halved model size, 18% less peak VRAM) but no timing benefit on laptop GPUs.
- **INT8 Dead End:** We tested dynamic INT8 (`quantized::linear_dynamic`) but confirmed PyTorch's implementation is currently **CPU-only**. This is a solid engineering finding, not a failure, ruling out an unviable GPU path.

> 🎤 Speaker note: If a doctor asks why we didn't use INT8 quantization, explain that true GPU INT8 requires a full TensorRT + ONNX workflow, which breaks our dynamic LoRA routing. Be prepared to explain Python dispatch overhead: "We were communicating with the GPU too often; torch.compile fuses those communications."

---

### 8d. TensorRT Investigation

**Experiment:** Can NVIDIA TensorRT outperform PyTorch compilation?
- **Built:** We successfully traced the TripoSR backbone via ONNX and compiled a 1.26 GB `encoder_fp16.engine` (TensorRT 11) in 35 seconds.
- **The Finding:** TensorRT engines are static binaries. They are mathematically incompatible with dynamic LoRA weight injection.
- **The Math:** To support 5 LoRA categories, we would need 5 separate engines (6.3 GB). Swapping an engine from NVMe SSD to VRAM incurs a **1.5–2.0 second penalty**.
- **The Verdict:** We retained `torch.compile(aot_eager)`. PyTorch performs an in-memory LoRA hot-swap in **0.01 seconds**, easily beating the 2.0s TensorRT disk-swap penalty given our 1.86s total inference target.

> 🎤 Speaker note: This is the strongest architectural reasoning slide. Doctors respect when you try an advanced technique (TensorRT), measure its I/O bottlenecks, and logically reject it in favor of a superior system design (PyTorch hot-swapping).

---

### 8e. Final Production Metrics Summary

- **Baseline Inference:** 9.34 seconds
- **Optimized Inference:** 1.86 seconds
- **Total Speedup:** 5× faster
- **Encode Step Speedup:** 25× faster (5.612s → 0.221s)
- **Peak VRAM:** 4.25 GB (safely fits on 8 GB GPUs)
- **Model Size (FP16):** 846 MB (50% reduction)
- **LoRA Hot-Swap Time:** 0.01 seconds
- **Surface Area Deviation:** < ±0.1% across all optimization configs

> 🎤 Speaker note: Summarize these numbers confidently. We took a heavy 9-second research model and engineered it into a 1.8-second production-ready AR backend that runs entirely on a laptop GPU.

---

## 9. Demo

> 🎤 Speaker note: [Live Demo Sequence]
> 1. Start the server and explicitly point out the models (rembg, SAM, CLIP, TripoSR) loading into VRAM on the console.
> 2. Upload a photo of a chair. 
> 3. Narrate the backend logs: "CLIP has identified this as a chair. It is dynamically hot-swapping the Chair LoRA adapter in 10 milliseconds."
> 4. Point out the final generation time in the console showing sub-2-second inference.
> 5. Open the generated QR code. Scan it with a smartphone and project the 3D chair onto the physical floor of the presentation room using WebXR.

---

## 10. Conclusion and Future Work

**Conclusion:**
- Successfully built an end-to-end single-image → AR pipeline on consumer hardware.
- Achieved a **5× inference speedup** through data-driven optimization (`torch.compile` + AMP BF16).
- Proved that dynamic LoRA routing and GPU-native compilation are architecturally compatible.
- All quality metrics held within ±0.1% of the FP32 baseline.
- Demonstrated experimentally that PyTorch in-memory hot-swapping vastly outperforms TensorRT engine disk-swapping for multi-adapter architectures.

**Future Work:**
- Full `Inductor` backend compilation once Triton version locks are resolved on Windows platforms.
- True GPU INT8 execution via TensorRT + ONNX (viable only by mathematically merging LoRA weights into the base weights prior to export).
- Comprehensive multi-image benchmark evaluation across all 5 furniture categories.
- Formal Chamfer Distance evaluation for rigorous geometric accuracy scoring.
- Quantization-Aware Training (QAT) for INT4 weight compression.
- Scaling the LoRA routing to support highly fine-grained subcategories.

> 🎤 Speaker note: End on a strong note. We delivered a working, highly optimized system and mapped out exactly what the next research steps are. The future work shows we understand the limitations of our current Windows/Triton setup and how to bypass them on Linux.

---

## 11. References

- Tochilkin, et al. (2024). *TripoSR: Fast 3D Object Reconstruction from a Single Image*. Stability AI.
- Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*.
- Kirillov, A., et al. (2023). *Segment Anything*. Meta AI.
- Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. OpenAI.
- Deitke, M., et al. (2023). *Objaverse: A Universe of Annotated 3D Objects*.
- Ansel, J., et al. (2024). *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*.
- Qin, X., et al. (2020). *U^2-Net: Going Deeper with Nested U-Structure for Salient Object Detection (rembg)*.

> 🎤 Speaker note: Keep this slide brief. Offer to share the references if any evaluator wishes to dig into the foundational papers.
