import torch
from tsr.system import TSR

print("Loading TripoSR model...")
model = TSR.from_pretrained(
    "stabilityai/TripoSR",
    config_name="config.yaml",
    weight_name="model.ckpt",
)
model.eval()

# Freeze everything
for param in model.parameters():
    param.requires_grad = False

# Extract the backbone (Transformer1D)
backbone = model.backbone
print(f"Extracted backbone: {type(backbone).__name__}")

print("Running a quick dummy pass to capture exact shapes...")
import numpy as np
from PIL import Image
dummy_img = Image.new("RGB", (512, 512), (255, 255, 255))
with torch.no_grad():
    # Capture shapes by wrapping backbone
    orig_forward = backbone.forward
    captured_shapes = {}
    
    def hook_forward(hidden_states, encoder_hidden_states=None, **kwargs):
        captured_shapes["hidden_states"] = hidden_states.shape
        captured_shapes["encoder_hidden_states"] = encoder_hidden_states.shape
        return orig_forward(hidden_states, encoder_hidden_states=encoder_hidden_states, **kwargs)
        
    backbone.forward = hook_forward
    model([dummy_img], device="cpu")
    backbone.forward = orig_forward

print("Captured Shapes:")
print("hidden_states:", captured_shapes["hidden_states"])
print("encoder_hidden_states:", captured_shapes["encoder_hidden_states"])

dummy_tokens = torch.randn(captured_shapes["hidden_states"])
dummy_image_tokens = torch.randn(captured_shapes["encoder_hidden_states"])

print("Exporting to ONNX...")
torch.onnx.export(
    backbone,
    (dummy_tokens, dummy_image_tokens),  # Args: (hidden_states, encoder_hidden_states)
    "encoder.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["hidden_states", "encoder_hidden_states"],
    output_names=["output_tokens"],
    dynamic_axes={
        "hidden_states": {0: "batch_size"},
        "encoder_hidden_states": {0: "batch_size"},
        "output_tokens": {0: "batch_size"},
    }
)
print("ONNX export complete: encoder.onnx")
