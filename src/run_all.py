"""Master runner for the daily automated Gold & Macro ML Analytics pipeline."""

import importlib.util
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def run_module(filename: str):
    path = os.path.join(SRC_DIR, filename)
    spec = importlib.util.spec_from_file_location(filename[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run()


def main():
    steps = [
        "01_fetch_and_validate.py",
        "02_feature_engineering.py",
        "03_train_evaluate_ml.py",
        "04_build_charts_and_readme.py",
    ]
    for step in steps:
        run_module(step)
    print("\n[OK] Full automated Gold & Macro ML pipeline completed successfully.")


if __name__ == "__main__":
    main()
