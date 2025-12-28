import polars as pl
import numpy as np
import time

def run_complex_benchmark():
    n_rows = 80_000_000  # Pushing closer to your 16GB VRAM limit
    
    print(f"🚀 Creating two datasets with {n_rows} rows...")
    
    # Dataset A: Main transactions
    df_a = pl.LazyFrame({
        "key": np.random.randint(0, 1_000_000, n_rows),
        "payload_a": np.random.randn(n_rows),
    })
    
    # Dataset B: Metadata to join against
    df_b = pl.LazyFrame({
        "key": np.random.randint(0, 1_000_000, 1_000_000),
        "metadata": np.random.randint(0, 100, 1_000_000),
    })

    # The Query: Join + GroupBy + Complex Sort
    query = (
        df_a.join(df_b, on="key")
        .group_by("metadata")
        .agg([
            pl.col("payload_a").mean().alias("avg_val"),
            pl.col("payload_a").std().alias("std_val"),
            pl.col("payload_a").count().alias("count")
        ])
        .sort(["avg_val", "metadata"], descending=[True, False])
    )

    print("\n--- Running Complex Benchmark ---")

    # CPU Benchmark
    start = time.time()
    cpu_res = query.collect(engine="cpu")
    cpu_time = time.time() - start
    print(f"✅ CPU Time (Ryzen 9950X): {cpu_time:.4f}s")

    # GPU Benchmark

    # Create a specialized engine config
    gpu_engine = pl.GPUEngine(
        device=0, 
        executor_options={
            "max_rows_per_partition": 6_000_000  # Tuning this can resolve the decomposition warning
        },
        raise_on_fail=True  # Ensures it doesn't silently fall back to CPU
    )
    print(f"🔥 Transitioning to GPU (Blackwell RTX 5070 Ti)...")
    start = time.time()
    # Using GPUEngine for 'raise_on_fail' to ensure it doesn't fallback to CPU silently
    gpu_res = query.collect(engine=gpu_engine)
    gpu_time = time.time() - start
    print(f"⚡ GPU Time: {gpu_time:.4f}s")

    print(f"\n📈 Speedup: {cpu_time / gpu_time:.2f}x")

if __name__ == "__main__":
    run_complex_benchmark()