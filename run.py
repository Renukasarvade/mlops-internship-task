#!/usr/bin/env python3
"""
MLOps Batch Job: Rolling Mean Signal Pipeline
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    try:
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Metrics written to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write metrics: {e}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    logger.info(f"Loading config from: {config_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping/dictionary")

    required_keys = {"seed", "window", "version"}
    missing = required_keys - set(config.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"Config 'version' must be a string, got: {type(config['version'])}")

    logger.info(
        f"Config validated — seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading dataset from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric, flag non-parseable rows
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    null_count = df["close"].isna().sum()
    if null_count > 0:
        logger.warning(f"{null_count} rows have non-numeric 'close' values and will be dropped")
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning 'close' column")

    logger.info(f"Dataset loaded: {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Computing rolling mean with window={window}")
    # min_periods=window: first (window-1) rows will be NaN — excluded from signal
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    valid = df["rolling_mean"].notna().sum()
    logger.info(
        f"Rolling mean computed. Valid rows (window satisfied): {valid} / {len(df)}"
    )
    return df


def generate_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Generating binary signal: 1 if close > rolling_mean, else 0")
    # Only compute signal where rolling_mean is available
    mask = df["rolling_mean"].notna()
    df.loc[mask, "signal"] = (df.loc[mask, "close"] > df.loc[mask, "rolling_mean"]).astype(int)
    df["signal"] = df["signal"].fillna(np.nan)  # keep NaN for warm-up rows

    signal_rows = df["signal"].notna().sum()
    logger.info(f"Signal generated for {int(signal_rows)} rows")
    return df


def main():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("MLOps Batch Job STARTED")
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"Log:     {args.log_file}")
    logger.info("=" * 60)

    version = "unknown"

    try:
        # 1. Load & validate config
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # 2. Set random seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set to {seed}")

        # 3. Load & validate dataset
        df = load_dataset(args.input, logger)

        # 4. Compute rolling mean
        df = compute_rolling_mean(df, window, logger)

        # 5. Generate signal
        df = generate_signal(df, logger)

        # 6. Compute metrics (only on rows with valid signal)
        valid_df = df[df["signal"].notna()]
        rows_processed = len(valid_df)
        signal_rate = round(float(valid_df["signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info("-" * 40)
        logger.info("METRICS SUMMARY")
        logger.info(f"  rows_processed : {rows_processed}")
        logger.info(f"  signal_rate    : {signal_rate}")
        logger.info(f"  latency_ms     : {latency_ms}")
        logger.info("-" * 40)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics, logger)

        logger.info("MLOps Batch Job COMPLETED — status: success")
        logger.info("=" * 60)

        # Print final metrics JSON to stdout (required for Docker)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Pipeline FAILED: {exc}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, error_metrics, logger)

        logger.info("MLOps Batch Job COMPLETED — status: error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()