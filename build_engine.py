import tensorrt as trt
import sys

TRT_LOGGER = trt.Logger(trt.Logger.INFO)
onnx_file_path = "encoder.onnx"
engine_file_path = "encoder_fp16.engine"

def build_engine(onnx_file_path, engine_file_path):
    # Initialize TensorRT builder
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # Parse the ONNX model
    with open(onnx_file_path, "rb") as model:
        if not parser.parse(model.read()):
            print("Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    # Configure the builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024 * 1024 * 1024)
    # TensorRT 11 handles precision via strongly typed networks or TF32 automatically.

    # We exported the model with dynamic axes for batch_size.
    # We need to specify an optimization profile for dynamic shapes.
    profile = builder.create_optimization_profile()
    
    # The input names from export_encoder_onnx.py were:
    # "hidden_states", "encoder_hidden_states"
    # Expected shapes:
    # hidden_states: [B, 1024, 3072]
    # encoder_hidden_states: [B, 1025, 768]
    
    # Set min, opt, max shapes for batch_size = 1
    profile.set_shape("hidden_states", (1, 1024, 3072), (1, 1024, 3072), (1, 1024, 3072))
    profile.set_shape("encoder_hidden_states", (1, 1025, 768), (1, 1025, 768), (1, 1025, 768))
    config.add_optimization_profile(profile)

    print("Building TensorRT engine. This will take several minutes...")
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("Failed to build engine.")
        return None

    with open(engine_file_path, "wb") as f:
        f.write(engine_bytes)
    print(f"Engine successfully saved to {engine_file_path}")

if __name__ == "__main__":
    build_engine(onnx_file_path, engine_file_path)
