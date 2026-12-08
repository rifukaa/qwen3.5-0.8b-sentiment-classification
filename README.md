# Qwen3.5-0.8B Sentiment Classification
### LoRA Fine-Tuning Experiment & Performance Benchmark

## 1. Overview

This project investigates the impact of Parameter-Efficient Fine-Tuning (PEFT) using Low-Rank Adaptation (LoRA) on the Qwen3.5-0.8B language model for sentiment classification.

The experiment evaluates whether fine-tuning a relatively small language model can improve classification performance while maintaining computational efficiency.

The evaluation compares the base model against its fine-tuned counterpart using accuracy, weighted F1-score, inference latency, and training loss.

## 2. Research Objectives

The primary objectives are:

- Evaluate the effectiveness of LoRA fine-tuning for sentiment classification.
- Measure performance improvements compared to the base model.
- Analyze inference latency before and after fine-tuning.
- Investigate parameter efficiency through trainable parameter counts.
- Establish a reproducible experimental workflow.

## 3. Model & Dataset

| Component | Configuration |
|---|---|
| Base Model | Qwen/Qwen3.5-0.8B |
| Fine-Tuning Method | LoRA |
| Framework | Hugging Face Transformers |
| PEFT Framework | PEFT |
| Dataset | Rotten Tomatoes |
| Training Samples | 800 |
| Test Samples | 200 |
| Training Environment | Google Colab |
| Hardware Accelerator | NVIDIA T4 GPU |

## 4. Experimental Methodology

The experiment consists of two evaluation stages:

**Stage A — Baseline Evaluation**

The original pretrained model is evaluated without task-specific fine-tuning.

**Stage B — LoRA Fine-Tuning**

The base model is fine-tuned using LoRA with a limited training subset. The resulting model is evaluated using the same test dataset and benchmark metrics.

Both stages use the same 200 test samples to maintain evaluation consistency.

## 5. Benchmark Results

### Performance Comparison

| Metric | Baseline | Fine-Tuned |
|---|---:|---:|
| Accuracy | 53.50% | 88.00% |
| Weighted F1 | 0.3729 | 0.8796 |
| Inference Latency | 40.758 ms | 18.962 ms |
| Correct Predictions | 107/200 | 176/200 |

### Performance Improvement

- Accuracy increased by 34.50 percentage points.
- Weighted F1-score increased by 0.5067.
- Inference latency decreased by approximately 53.5%.
- Correct predictions increased from 107 to 176.

### Training Performance

| Metric | Initial | Final |
|---|---:|---:|
| Training Loss | 0.5184 | 0.0991 |
| Validation Loss | 0.1168 | 0.1081 |

## 6. Parameter Efficiency

LoRA reduces the number of trainable parameters by introducing low-rank adaptation matrices instead of updating the entire model.

| Parameter | Value |
|---|---:|
| Trainable Parameters | 540,672 |
| Trainable Parameter Ratio | 0.07% |

This demonstrates that task-specific adaptation can be performed by updating a relatively small fraction of the model's parameters.

## 7. Performance Visualization

### Benchmark Metrics Bar Chart
![Benchmark Metrics Bar Chart](charts/01_bar_metrics_before_after.png)

### Training & Validation Loss Line Graph
![Training & Validation Loss Line Graph](charts/02_line_training_loss.png)

### Prediction Ratio Pie Chart
![Prediction Ratio Pie Chart](charts/03_pie_prediction_ratio.png)

### Confidence Scatter Plot
![Confidence Scatter Plot](charts/04_scatter_length_confidence.png)

## 8. Repository Structure

```text
.
├── README.md
├── data/
│   ├── benchmark_before.csv
│   ├── benchmark_after.csv
│   └── benchmark_comparison.csv
├── graphs/
│   ├── accuracy_comparison.png
│   ├── f1_comparison.png
│   ├── latency_comparison.png
│   └── training_loss.png
└── scripts/
    ├── charts.py
    └── finetune.py
```

## 9. Limitations

This experiment has several limitations:

- The training dataset is limited to 800 samples.
- Evaluation is performed on a relatively small test subset of 200 samples.
- Results may vary depending on random seeds and training configurations.
- The experiment focuses on sentiment classification and does not establish general-purpose language model improvements.
- Inference latency measurements may be affected by hardware, runtime conditions, and measurement methodology.

Therefore, the results should be interpreted within the scope of this specific experimental setup.

## 10. Reproducibility

The repository includes:

- Benchmark datasets in CSV format.
- Python scripts for fine-tuning and graph generation.
- Performance visualization outputs.
- Experimental results and configuration details.

The provided scripts serve as the basis for reproducing and extending the experiment.

## 11. Conclusion

The experiment demonstrates that LoRA fine-tuning substantially improved sentiment classification performance on the selected Rotten Tomatoes test subset.

The fine-tuned model achieved 88.00% accuracy and a weighted F1-score of 0.8796, compared to 53.50% accuracy and 0.3729 weighted F1-score from the baseline model.

The experiment also observed lower inference latency after fine-tuning. However, further controlled experiments are required to determine whether this latency improvement is consistently reproducible.

Overall, these findings support further investigation into parameter-efficient fine-tuning approaches for smaller language models.

---

**Author:** [Rifuka]

**Project Type:** Machine Learning Experiment / Fine-Tuning / Model Benchmarking

**Status:** Experimental Research

**License:** [Specify License]
