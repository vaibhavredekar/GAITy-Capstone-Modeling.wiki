- Semi-superviced learning is for datasets with labeled and unlabeld examples
- algorithm goal ist similar to supervised learning 
- learning benefits from adding more unlabled examples



| Approach | Likely Outcome | 
|---------|----------|
| Supervised | Overfits badly, weak generalization, but solid choice (without classification)| 
| Unsupervised | Can cluster healthy vs unusual, but no clinical labels | 
| Semi-Supervised | Best candidate for anomaly detection + classification | 

---

# Semi-supervised learning
## Pros
- Best for scarce labeled but abundant unlabeled data
- Reduces annotation cost
- Can learn robust representations of healthy population
- Helps mitigate overfitting on tiny abnormal dataset
- Often big improvement over pure supervised when labels <5–10%

## Cons
- Assumes unlabeled data follows same distribution
- More complex training
- Risk of propagating wrong labels
- Evaluation & debugging harder
- Sensitive to imbalance (healthy ≫ abnormal)

---

# Unsupervised learning
## Pros
- Needs no labels
- Good for exploratory analysis and clustering of gait patterns
- Can detect anomalies (abnormal walking) via outlier detection
- Useful for dimensionality reduction (e.g., PCA, UMAP, autoencoders)

## Cons
- No explicit task guidance (no “correct answer”)
- Hard to interpret clinically
- Clusters ≠ labels (may not align with pathology)
- Performance metrics subjective
- Harder to benchmark for medical decision making

# Supervised learning
## Pros
- Best predictive accuracy when labels are abundant
- Direct mapping from data → target
- Clear objective, easy evaluation
- Works well for clinical diagnostics if enough labeled data available

## Cons
- Needs many labeled samples (expensive for clinical annotation)
- Can severely overfit with tiny labeled set (your 18 abnormal case)
- Performs poorly when class imbalance is extreme