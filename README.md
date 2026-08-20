# Quantized Neural Network Profiler for Resource-Constrained Devices

Analyze and visualize the performance impact of model quantization techniques on embedded systems using C/Python. This tool helps developers understand the trade-offs between model accuracy, latency, and memory usage when applying different quantization levels.

## Features

*   Integrate with popular inference engines (e.g., TensorFlow Lite, ONNX Runtime).
*   Profile accuracy, latency, and memory usage for different quantization levels.
*   Generate reports and visualizations of trade-offs.

## Setup

Install the required dependencies using pip:

```bash
pip install -r requirements.txt
```

## Usage

Run the profiler from the command line. You can specify the model path, input shape, inference engines, and quantization levels to evaluate.

```bash
python main.py --model_path dummy_model.tflite --input_shape 1 10 --engines tflite onnxruntime --quantization_levels float32 int8 float16
```

## License

This project is licensed under the MIT License.
