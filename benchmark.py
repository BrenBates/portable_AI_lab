import polars as pl
import numpy as np
import time

def run_benchmark():
    # 1. Generate 50 Million rows of synthetic data
    print("🚀 Generating 50 million rows (~2.5GB)...")
    n = 50_000_000
    
    # We use numpy for fast generation, then wrap in a Polars LazyFrame
    df = pl.LazyFrame({
        "category": np.random.randint(0, 500, n),
        "values_a": np.random.randn(n),
        "values_b": np.random.rand(n),
    })

    # 2. Define a complex calculation
    # We group by category, calculate means, sums, and a custom column
    query = (
        df.group_by("category")
        .agg([
            pl.col("values_a").mean().alias("avg_a"),
            pl.col("values_b").sum().alias("total_b"),
            (pl.col("values_a") * pl.col("values_b")).std().alias("complex_std")
        ])
        .sort("avg_a", descending=True)
    )

    print("--- Starting Benchmarks ---")

    # 3. CPU Execution
    start_cpu = time.time()
    cpu_result = query.collect(engine="cpu")
    cpu_time = time.time() - start_cpu
    print(f"✅ CPU Time: {cpu_time:.4f} seconds")

    # 4. GPU Execution (The Blackwell RTX 5070 Ti Power)
    print(f"🔥 Transitioning to GPU (engine='gpu')...")
    start_gpu = time.time()
    gpu_result = query.collect(engine="gpu")
    gpu_time = time.time() - start_gpu
    print(f"⚡ GPU Time: {gpu_time:.4f} seconds")

    # 5. Calculate Speedup
    speedup = cpu_time / gpu_time
    print(f"\n📈 Speedup Factor: {speedup:.2f}x faster on GPU")

if __name__ == "__main__":
    run_benchmark()