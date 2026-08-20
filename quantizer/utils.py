import matplotlib.pyplot as plt
import pandas as pd

def generate_report(results):
    """Generates a summary report of profiling results."""
    print("\n--- Profiling Report ---")
    for engine, quant_levels in results.items():
        print(f"\nEngine: {engine}")
        for level, metrics in quant_levels.items():
            print(f"  Quantization Level: {level}")
            print(f"    Latency: {metrics['latency_ms']:.2f} ms")
            print(f"    Accuracy: {metrics['accuracy']:.4f}")
            print(f"    Memory Usage (simulated): {metrics['memory_usage']}")
    print("------------------------")

def visualize_tradeoffs(results):
    """Visualizes the trade-offs between accuracy, latency, and memory."""
    engines = list(results.keys())
    quant_levels = list(results[engines[0]].keys())
    
    num_levels = len(quant_levels)
    bar_width = 0.2
    index = np.arange(num_levels)

    latency_data = {engine: [] for engine in engines}
    accuracy_data = {engine: [] for engine in engines}
    memory_data = {engine: [] for engine in engines}

    for engine in engines:
        for level in quant_levels:
            metrics = results[engine][level]
            latency_data[engine].append(metrics['latency_ms'])
            accuracy_data[engine].append(metrics['accuracy'])
            # For memory, we'll use a placeholder value as it's hard to get consistently
            # In a real scenario, this would be actual memory footprint
            memory_data[engine].append(np.random.randint(50, 200)) # Simulated memory usage

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))

    # Latency Plot
    for i, engine in enumerate(engines):
        ax1.bar(index + i * bar_width, latency_data[engine], bar_width, label=engine)
    ax1.set_xlabel('Quantization Level')
    ax1.set_ylabel('Latency (ms)')
    ax1.set_title('Latency vs. Quantization Level')
    ax1.set_xticks(index + (len(engines) - 1) * bar_width / 2)
    ax1.set_xticklabels(quant_levels)
    ax1.legend()

    # Accuracy Plot
    for i, engine in enumerate(engines):
        ax2.bar(index + i * bar_width, accuracy_data[engine], bar_width, label=engine)
    ax2.set_xlabel('Quantization Level')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy vs. Quantization Level')
    ax2.set_xticks(index + (len(engines) - 1) * bar_width / 2)
    ax2.set_xticklabels(quant_levels)
    ax2.legend()

    # Memory Plot
    for i, engine in enumerate(engines):
        ax3.bar(index + i * bar_width, memory_data[engine], bar_width, label=engine)
    ax3.set_xlabel('Quantization Level')
    ax3.set_ylabel('Memory Usage (simulated MB)')
    ax3.set_title('Memory Usage vs. Quantization Level (Simulated)')
    ax3.set_xticks(index + (len(engines) - 1) * bar_width / 2)
    ax3.set_xticklabels(quant_levels)
    ax3.legend()

    plt.tight_layout()
    plt.savefig('tradeoff_visualization.png')
    print("\nTrade-off visualization saved to tradeoff_visualization.png")
