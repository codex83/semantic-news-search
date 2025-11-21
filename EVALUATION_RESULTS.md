# Evaluation Results

## Overview

These results were generated using the evaluation script on the complete AG News test set with models trained on the full training dataset.

## Test Configuration

- **Training Set Size**: 7,600 articles (full AG News training set)
- **Test Set Size**: 7,600 articles (complete test set)
- **Evaluation Date**: November 21, 2025
- **Models Evaluated**: 2 (all-MiniLM-L6-v2, BAAI/bge-base-en-v1.5)

---

## Model 1: all-MiniLM-L6-v2

### Overall Metrics
| Metric | Score | Percentage |
|--------|-------|------------|
| **Accuracy** | 0.8871 | 88.71% |
| **Precision** | 0.8870 | 88.70% |
| **Recall** | 0.8871 | 88.71% |
| **F1-Score** | 0.8869 | 88.69% |

### Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **World** | 0.9061 | 0.8732 | 0.8893 | 1900 |
| **Sports** | 0.9517 | 0.9758 | 0.9636 | 1900 |
| **Business** | 0.8385 | 0.8442 | 0.8413 | 1900 |
| **Sci/Tech** | 0.8517 | 0.8553 | 0.8535 | 1900 |

### Confusion Matrix
|  | World | Sports | Business | Sci/Tech |
|---|-------|--------|----------|----------|
| **World** | 1659 | 61 | 112 | 68 |
| **Sports** | 23 | 1854 | 13 | 10 |
| **Business** | 80 | 11 | 1604 | 205 |
| **Sci/Tech** | 69 | 22 | 184 | 1625 |

### Analysis
- **Best Performance**: Sports category (96.36% F1)
- **Most Challenging**: Business category (84.13% F1) - often confused with Sci/Tech
- **Common Misclassification**: Business articles misclassified as Sci/Tech (205 cases)

---

## Model 2: BAAI/bge-base-en-v1.5

### Overall Metrics
| Metric | Score | Percentage |
|--------|-------|------------|
| **Accuracy** | 0.9025 | 90.25% |
| **Precision** | 0.9025 | 90.25% |
| **Recall** | 0.9025 | 90.25% |
| **F1-Score** | 0.9023 | 90.23% |

### Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **World** | 0.9284 | 0.8874 | 0.9074 | 1900 |
| **Sports** | 0.9556 | 0.9853 | 0.9702 | 1900 |
| **Business** | 0.8598 | 0.8584 | 0.8591 | 1900 |
| **Sci/Tech** | 0.8662 | 0.8789 | 0.8725 | 1900 |

### Confusion Matrix
|  | World | Sports | Business | Sci/Tech |
|---|-------|--------|----------|----------|
| **World** | 1686 | 60 | 97 | 57 |
| **Sports** | 14 | 1872 | 11 | 3 |
| **Business** | 59 | 12 | 1631 | 198 |
| **Sci/Tech** | 57 | 15 | 158 | 1670 |

### Analysis
- **Best Performance**: Sports category (97.02% F1)
- **Improvement over MiniLM**: +1.54% accuracy across all categories
- **Most Challenging**: Business category (85.91% F1)
- **Reduced Errors**: Fewer misclassifications in all categories compared to MiniLM

---

## Model Comparison

| Model | Accuracy | F1-Score | Inference Time | Model Size |
|-------|----------|----------|----------------|------------|
| **all-MiniLM-L6-v2** | 88.71% | 88.69% | ~15s (7.6K articles) | 80MB |
| **BAAI/bge-base-en-v1.5** | **90.25%** ✓ | **90.23%** ✓ | ~92s (7.6K articles) | 420MB |

**Winner**: BAAI/bge-base-en-v1.5 (+1.54% accuracy improvement)

**Speed vs Quality Trade-off**:
- MiniLM is 6x faster for inference
- BGE provides 1.54% higher accuracy
- For production: BGE recommended if quality is priority, MiniLM if speed is critical

---

## Key Insights

### 1. Performance Characteristics
- Both models achieve strong performance (>88% accuracy)
- Sports category is easiest to classify for both models (~96-97% F1)
- Business/Sci-Tech boundary remains challenging due to semantic overlap
- BGE model shows consistent improvements across all categories

### 2. Confusion Patterns
Common misclassifications across both models:
1. **Business → Sci/Tech** (198-205 cases) - Tech company financial news
2. **Sci/Tech → Business** (158-184 cases) - Technology business articles  
3. **Sci/Tech → World** (57-68 cases) - Global technology news
4. **World → Business** (97-112 cases) - International economic news

These reflect genuine semantic overlap in news categories and are expected.

### 3. Model Selection Guidance

**Choose all-MiniLM-L6-v2 when**:
- Speed is critical (real-time applications)
- Resource-constrained environments (embedded systems, mobile)
- 88.7% accuracy is sufficient for use case
- Lower latency requirements

**Choose BAAI/bge-base-en-v1.5 when**:
- Maximum accuracy is priority
- Resources allow for larger model
- Inference time is not critical
- Quality matters more than speed

### 4. Comparison to Literature

These results are consistent with published benchmarks for sentence transformers on AG News:
- Typical range: 87-92% for transformer-based models
- Our results (88.71% / 90.25%) fall within expected performance
- BGE's advantage demonstrates value of higher-quality embeddings

---

## Reproducing Results

To verify these results:

```bash
# 1. Prepare full dataset
python prepare_data.py

# 2. Train models
python train_and_load.py  # With Qdrant
# OR
python train_classifiers.py  # Classifiers only

# 3. Evaluate
python evaluate.py

# 4. Save results
python evaluate.py --save-results
```

**Expected runtime**: ~10-15 minutes total
- Data prep: <1 minute
- Training: ~2-3 minutes per model
- Evaluation: ~2-3 minutes per model

---

## Conclusion

Both models demonstrate strong classification performance on the AG News dataset. The evaluation confirms:

✅ **all-MiniLM-L6-v2**: 88.71% accuracy - Fast, efficient, production-ready
✅ **BAAI/bge-base-en-v1.5**: 90.25% accuracy - Highest quality embeddings

The choice between models depends on specific use case requirements balancing accuracy, speed, and resource constraints. Both are viable for production deployment.

**Evaluation completed**: November 21, 2025  
**Script**: `evaluate.py`  
**Reproducible**: Yes ✓  
**Dataset**: AG News (7,600 training + 7,600 test articles)
