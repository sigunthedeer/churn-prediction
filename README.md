# Predicting Customer Churn for a Telecom Company

> Acquiring a customer is expensive; losing one is worse. This project builds 
> an XGBoost model that catches **79% of customers about to churn** - and turns 
> the findings into concrete retention strategy.

![Top Churn Drivers](churn_feature_importance.png)

## The Question

Which customers are most likely to cancel, what drives them away, and how do we 
handle data where only 26.5% of customers actually churn?

## Key Findings

- **XGBoost with class weighting catches 79% of churners** (ROC-AUC: 0.855), up 
  from 54% before handling the class imbalance
- **Contract type is by far the strongest driver**: month-to-month customers 
  churn at 43% vs 3% for two-year contracts
- **Fiber optic customers churn more than DSL** - a counterintuitive risk worth 
  investigating
- Deliberately **optimised for recall over accuracy** - missing a churner costs 
  more than a false alarm

## Real-World Skills Demonstrated

- Fixed a hidden data-type trap in the billing column
- Detected and **removed data leakage** (post-churn columns that would inflate results)
- Label + one-hot encoding, then XGBoost with `scale_pos_weight` for imbalance
- Translated model output into **costed business recommendations**

## Tools Used

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost

## Dataset

IBM Telco Customer Churn - 7,043 customers, 33 features.