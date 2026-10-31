"""
Master Benchmark Runner for Delhi Environmental Anomaly Detection.
Executes all 3 experimental suites exclusively for the Delhi Region:
1. Air Quality Anomaly Detection (12 models on 20-station CPCB streaming data)
2. Temperature Anomaly Detection (8 models on hourly heatwaves & coldwaves)
3. Rainfall Anomaly Detection (8 models on extreme & unseasonal precipitation)
Generates unified tables, metrics CSVs, and publication figures.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import time
from experiments.run_air_quality_benchmarks import run_air_quality_experiments
from experiments.run_temperature_benchmarks import run_temperature_experiments
from experiments.run_rainfall_benchmarks import run_rainfall_experiments


def main():
    total_start = time.time()
    print("=" * 90)
    print("STARTING FULL END-TO-END RESEARCH EXPERIMENTS: DELHI ANOMALY DETECTION SUITE")
    print("Domains: 1. Air Quality | 2. Temperature | 3. Rainfall (All for Delhi Region)")
    print("=" * 90)

    # 1. Run Air Quality Benchmark (Table 1)
    t0 = time.time()
    df_air = run_air_quality_experiments()
    t_air = time.time() - t0

    # 2. Run Temperature Anomaly Benchmark (Table 2)
    t0 = time.time()
    df_temp = run_temperature_experiments()
    t_temp = time.time() - t0

    # 3. Run Rainfall Anomaly Benchmark (Table 3)
    t0 = time.time()
    df_rain = run_rainfall_experiments()
    t_rain = time.time() - t0

    total_time = time.time() - total_start
    print("\n" + "=" * 90)
    print(f"DELHI ANOMALY DETECTION BENCHMARK SUITE COMPLETED IN {round(total_time/60, 2)} MINUTES")
    print(f" - Table 1 (Air Quality): {round(t_air, 1)}s")
    print(f" - Table 2 (Temperature): {round(t_temp, 1)}s")
    print(f" - Table 3 (Rainfall):    {round(t_rain, 1)}s")
    print("=" * 90)

    print("\nAll result tables saved under outputs/tables/:")
    print(" 1. outputs/tables/air_quality_results.csv (Table 1)")
    print(" 2. outputs/tables/temperature_results.csv (Table 2)")
    print(" 3. outputs/tables/rainfall_results.csv (Table 3)")

    print("\nAll visualization figures saved under outputs/figures/:")
    print(" 1. outputs/figures/air_quality_anomaly_scores.png")
    print(" 2. outputs/figures/temperature_anomalies.png")
    print(" 3. outputs/figures/rainfall_anomalies.png")


if __name__ == "__main__":
    main()
