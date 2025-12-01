#!/usr/bin/env bash
set -e
python src/train.py --data_path data/creditcard.csv --out_dir results
python src/evaluate.py --data_path data/creditcard.csv --model_dir results/models --out_dir results
python src/explain.py --model_path results/models/random_forest.joblib --data_path data/creditcard.csv --out_dir results/plots
