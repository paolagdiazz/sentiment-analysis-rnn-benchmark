# Sentiment Analysis with PyTorch: FFNN vs. LSTM vs. GRU Benchmark

A comparative empirical study on sequence modeling architectures for sentiment classification using PyTorch from scratch.

> **Note:** This repository is based on an academic coursework project for university Deep Learning coursework. While this README and project documentation are in English for global accessibility, the interactive notebook comments are in Spanish as per original coursework specifications.
## Project Overview
This project benchmarks three neural network architectures on a multi-class sentiment classification task (Positive, Neutral, Negative) to evaluate the impact of sequential memory on long-text understanding:
1. **Feedforward Neural Network (FFNN)** (Averaged Embedding Baseline)
2. **Long Short-Term Memory (LSTM)**
3. **Gated Recurrent Unit (GRU)**

## Results

| Model | Train Accuracy | Loss | Training Time (s) | Trainable Parameters |
| :--- | :---: | :---: | :---: | :---: |
| **FFNN** | 60.62% | 0.8961 | **1.70s** | **64,451** |
| **LSTM** | 99.25% | **0.0885** | **6.13s** | 74,915 |
| **GRU** | **99.69%** | 0.1085 | 10.74s | 71,779 |

### Key Takeaways
- **Sequential Memory Matters:** FFNN fails to retain contextual information over long sequences due to embedding averaging, capping at ~60.6% accuracy.
- **LSTM vs. GRU Trade-off:** While GRU operates with fewer parameters (~71.8k vs ~74.9k) and achieves slightly higher accuracy (99.69%), LSTM showed better computational speed and lower final loss in this setup.

## Tech Stack & Pipeline
- **Framework:** PyTorch (`torch.nn`, `DataLoader`, `TensorDataset`)
- **Data Processing:** Regular expressions for text cleaning, custom vocabulary indexing with `<PAD>` and `<UNK>` tokens, sequence padding (fixed length = 50).
- **Optimization:** Adam Optimizer, CrossEntropyLoss.
- **Visualization:** Matplotlib.

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/TU_USUARIO/sentiment-analysis-rnn-benchmark.git](https://github.com/paolagdiazz/sentiment-analysis-rnn-benchmark.git)
   cd sentiment-analysis-rnn-benchmark
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   Open and execute `notebooks/sentiment_analysis_benchmark.ipynb` via Jupyter Notebook or Google Colab.