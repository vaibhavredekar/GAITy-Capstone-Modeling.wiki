- Semi-superviced learning is for datasets with labeled and unlabeld examples
- algorithm goal ist similar to supervised learning 
- learning benefits from adding more unlabled examples

<html><body>
<!--StartFragment--><html><head></head><body>
Approach | Likely Outcome
-- | --
Supervised | Overfits badly, weak generalization
Unsupervised | Can cluster healthy vs unusual, but no clinical labels
Semi-Supervised | Best candidate for anomaly detection + classification

</body></html><!--EndFragment-->
</body>
</html>



# Semi-supervised learning

## Pros
Best for scarce labeled but abundant unlabeled data
Reduces annotation cost
Can learn robust representations of healthy population
Helps mitigate overfitting on tiny abnormal dataset
Often big improvement over pure supervised when labels <5–10%

## Cons
Assumes unlabeled data follows same distribution
More complex training
Risk of propagating wrong labels
Evaluation & debugging harder
Sensitive to imbalance (healthy ≫ abnormal)