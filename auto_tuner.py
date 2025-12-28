import os
os.environ["POLARS_GPU_MEMORY_RESOURCE"] = "managed-pool"

import polars as pl
import numpy as np
import time

def find_optimum_partition():
    n_rows = 100_000_000
    print(f"📊 Initializing Auto-Tuner for 100M rows on RTX 5070 Ti...")
    
    df = pl.LazyFrame({
        "key": np.random.randint(0, 5_000, n_rows),
        "val": np.random.randn(n_rows)
    })

    # The query that keeps failing to decompose
    query = df.group_by("key").agg([
        pl.col("val").mean().alias("mean"),
        pl.col("val").std().alias("std"),
        (pl.col("val").abs().log1p().sum()).alias("complex_math")
    ])

    # Range of partitions to test (from 1M to 10M)
    test_values = [1_000_000, 2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000]
    results = []

    for val in test_values:
        print(f"Testing max_rows_per_partition = {val}...", end=" ", flush=True)
        try:
            engine = pl.GPUEngine(executor_options={"max_rows_per_partition": val})
            
            start = time.time()
            query.collect(engine=engine)
            duration = time.time() - start
            
            print(f"DONE ({duration:.4f}s)")
            results.append((val, duration))
        except Exception as e:
            print(f"FAILED (likely OOM)")

    # Find the winner
    best_val, best_time = min(results, key=lambda x: x[1])
    print(f"\n🏆 OPTIMUM FOUND: {best_val} rows/partition at {best_time:.4f}s")
    return best_val

if __name__ == "__main__":
    find_optimum_partition()