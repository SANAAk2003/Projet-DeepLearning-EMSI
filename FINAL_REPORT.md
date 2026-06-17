# Final Project Report: Deep Learning Final Project - EMSI Casablanca

**Institution**: EMSI Casablanca  
**Program**: Informatique  
**Module**: Deep Learning  
**Academic Year**: 2025-2026  


## 1. Project Overview
This project covers all three parts of the Deep Learning final project:
1. **Part I**: MLP and PyTorch Engineering with Breast Cancer Wisconsin
2. **Part II**: CNN and Computer Vision with FashionMNIST
3. **Part III**: RNN, LSTM, GRU, and Seq2Seq with IMDb and Tatoeba


## 2. Project Structure
```
projet_DL/
├── data/
├── experiments/
├── figures/
│   ├── part1/
│   ├── part2/
│   └── part3/
├── scripts/
│   ├── Part I: part1_experiment_models.py
│   ├── Part II: part2_experiment_mlp_vs_cnn.py
│   ├── Part III: part1_experiment_rnns.py, part3_experiment_gradient_clipping.py
│   └── Inference: predict_sentiment.py, translate_sentence.py
├── src/
│   ├── data/
│   ├── models/
│   ├── trainers/
│   └── utils/
├── PART1_REPORT.md
├── PART2_REPORT.md
├── PART3_REPORT.md
├── PART1_CHECKLIST.md
├── PART2_CHECKLIST.md
├── PART3_CHECKLIST.md
└── this file
```


## 3. Part I: MLP & PyTorch Engineering (100% Complete)
- **Dataset**: Breast Cancer Wisconsin
- **Deliverables**:
  - Sequential MLP and Custom MLP
  - Weight initialization comparison
  - Parameter inspection
  - Comprehensive training and evaluation
  - Visualizations (loss/accuracy, confusion matrix, ROC)
  - Full report and checklist


## 4. Part II: CNN & Computer Vision (100% Complete)
- **Dataset**: FashionMNIST
- **Deliverables**:
  - Manual cross-correlation, max pooling, average pooling
  - LeNet and Improved LeNet
  - MLP vs CNN comparison
  - Kernel and feature map visualization
  - Full report and checklist


## 5. Part III: RNN & Seq2Seq (100% Complete)
- **Datasets**: IMDb (sentiment), Tatoeba (translation)
- **Deliverables**:
  - Manual and PyTorch built-in RNN, LSTM, GRU
  - Seq2Seq with teacher forcing
  - Greedy and beam search decoding
  - RNN/LSTM/GRU comparison
  - Inference scripts
  - Full report and checklist


## 6. Scientific Interpretation: Cross-Part Synthesis
- **MLP for tabular**: Excellent for structured data when features are not spatially/temporally dependent.
- **CNN for images**: Leverages spatial structure, weight sharing, and local receptive fields for better efficiency and performance.
- **RNN/LSTM/GRU/Seq2Seq**: Handles sequential data (text, time series) by maintaining state over time. LSTM/GRU improve on simple RNN by mitigating vanishing gradients.


## 7. Limitations
- All models use relatively small architectures for demonstration.
- Hyperparameter tuning is limited.
- Data augmentation is not used for images.
- No attention mechanism for Seq2Seq.


## 8. Conclusion
All three parts of the project have been implemented according to the official specification. The code follows clean architecture, is modular, reusable, and includes comprehensive documentation, experiments, and visualizations.


## 9. References
Refer to individual part reports for detailed references.
