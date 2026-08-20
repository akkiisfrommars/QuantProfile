import argparse
import os
import numpy as np
import tensorflow as tf
import onnxruntime as ort

from quantizer.core import profile_model, quantize_model
from quantizer.utils import generate_report, visualize_tradeoffs

def create_dummy_model(model_type='tflite'):
    """Creates a simple dummy model for testing."""
    if model_type == 'tflite':
        model_path = 'dummy_model.tflite'
        if not os.path.exists(model_path):
            print("Creating dummy TensorFlow Lite model...")
            # Simple sequential model
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(10,)),
                tf.keras.layers.Dense(20, activation='relu'),
                tf.keras.layers.Dense(5, activation='softmax')
            ])
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            with open(model_path, 'wb') as f:
                f.write(tflite_model)
            print(f"Dummy TFLite model saved to {model_path}")
        return model_path
    elif model_type == 'onnx':
        model_path = 'dummy_model.onnx'
        if not os.path.exists(model_path):
            print("Creating dummy ONNX model...")
            # Using onnx package to create a simple model
            from onnx import TensorProto, helper
            
            # Create graph inputs
            X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [None, 10])
            
            # Create graph outputs
            Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [None, 5])
            
            # Create a node (e.g., a simple matrix multiplication)
            # For simplicity, let's create a constant weight and bias
            weights_np = np.random.randn(10, 5).astype(np.float32)
            bias_np = np.random.randn(5).astype(np.float32)
            
            W = helper.make_tensor('W', TensorProto.FLOAT, weights_np.shape, weights_np.flatten().tolist())
            B = helper.make_tensor('B', TensorProto.FLOAT, bias_np.shape, bias_np.flatten().tolist())
            
            node_def = helper.make_node(
                'MatMul', 
                ['input', 'W'],
                ['matmul_output'],
            )
            node_add = helper.make_node(
                'Add', 
                ['matmul_output', 'B'],
                ['output'],
            )
            
            # Create the graph
            graph_def = helper.make_graph([
                node_def,
                node_add
            ], 'test-model', [X], [Y], [W, B])
            
            # Create the model
            model_def = helper.make_model(graph_def, producer_name='onnx-profiler')
            
            # Save the model
            from onnx import save_model
            save_model(model_def, model_path)
            print(f"Dummy ONNX model saved to {model_path}")
        return model_path
    return None

def main():
    parser = argparse.ArgumentParser(description='Quantized Neural Network Profiler')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the original model file (e.g., .tflite or .onnx)')
    parser.add_argument('--input_shape', type=int, nargs='+', required=True, help='Shape of the model input (e.g., 1 10 for batch size 1, input dim 10)')
    parser.add_argument('--engines', type=str, nargs='+', default=['tflite', 'onnxruntime'], help='Inference engines to use (e.g., tflite onnxruntime)')
    parser.add_argument('--quantization_levels', type=str, nargs='+', default=['float32', 'int8', 'float16'], help='Quantization levels to test')
    parser.add_argument('--output_dir', type=str, default='profiling_results', help='Directory to save results and reports')
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}

    # Generate dummy models if not provided
    if 'tflite' in args.engines and not os.path.exists(args.model_path):
        print("Model path not found, attempting to create a dummy TFLite model.")
        args.model_path = create_dummy_model('tflite')
    elif 'onnxruntime' in args.engines and not os.path.exists(args.model_path):
        print("Model path not found, attempting to create a dummy ONNX model.")
        args.model_path = create_dummy_model('onnx')

    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}. Please provide a valid model path or ensure dummy model creation is successful.")
        return

    # Prepare dummy input data
    input_shape = tuple(args.input_shape)
    dummy_input = np.random.rand(*input_shape).astype(np.float32)

    for engine in args.engines:
        print(f"\n--- Profiling with {engine} ---")
        all_results[engine] = {}
        
        for level in args.quantization_levels:
            print(f"\nTesting quantization level: {level}")
            
            # Simulate quantization
            quantized_model_path = os.path.join(args.output_dir, f"quantized_{os.path.basename(args.model_path)}_{level}.{engine}")
            if level != 'float32': # Only simulate quantization for non-float32
                quantize_model(args.model_path, quantized_model_path, level)
            else:
                quantized_model_path = args.model_path # Use original model for float32

            if not os.path.exists(quantized_model_path):
                print(f"Warning: Quantized model not found at {quantized_model_path}. Skipping profiling for this level.")
                continue

            try:
                # Profile the model
                profile_data = profile_model(quantized_model_path, dummy_input, inference_engine=engine, quantization_level=level)
                all_results[engine][level] = profile_data
                print(f"  Profiled {level}: Latency={profile_data['latency_ms']:.2f}ms, Accuracy={profile_data['accuracy']:.4f}")
            except Exception as e:
                print(f"  Error profiling {level} with {engine}: {e}")

    # Generate reports and visualizations
    if all_results:
        generate_report(all_results)
        visualize_tradeoffs(all_results)
    else:
        print("No profiling results were generated.")

if __name__ == '__main__':
    main()
