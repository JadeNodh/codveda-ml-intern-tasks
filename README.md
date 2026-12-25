# Codveda Machine Learning Internship

Six machine learning tasks from my internship at Codveda Technologies, from preparing data to tuning a model.

**Best result:** a random forest that finds 87% of the customers about to leave a phone company, tested on customers it had never seen.

![Confusion matrix of the churn model](level3/random_forest_churn/outputs/confusion_matrix.png)

## Results

| Task | Method | Result |
| --- | --- | --- |
| [Data preprocessing](level1/data_preprocessing.py) | Filling gaps, scaling, one-hot encoding | 19 raw columns become 71 ready for a model |
| [House prices](level1/linear_regression.py) | Linear regression | R² 0.67 on the test houses, 0.72 on average over five splits |
| [Customer churn](level2/logistic_regression.py) | Logistic regression | Finds 77% of leaving customers, but only 36% of its warnings are right |
| [Customer groups](level2/kmeans_clustering.py) | K-means | 3 groups, with weak separation (silhouette 0.19) |
| [Customer churn](level3/random_forest_churn/churn_model.ipynb) | Random forest | Finds 87% of leaving customers, accuracy 98%, no false alarms among 572 who stayed |
| [Iris flowers](level3/svm/svm_iris.ipynb) | Support vector machine | 96 to 97% accuracy with all four measurements |

## What I learned

- **Accuracy can mislead.** Only 14% of customers leave, so always answering "stays" is already 86% accurate. The plain logistic regression scored 85% and found just 19% of the customers who left.
- **A good column beats tuning.** Adding up each customer's whole bill raised the share of leaving customers found from 65% to 85% in cross-validation.
- **Keep the test data away from the model.** The churn tasks learn from one file and are tested on the other. Scaling is learned from the training rows only.
- **One split can be luck.** With 30 test flowers, one flower moves the score by 3 points. Averaged over 50 splits, the linear and RBF kernels score about the same.
- **Groups are not always deep.** K-means split customers by which phone plan they have. That is still useful: 44% of the international plan group left, against 5% of the voice mail group.

![House prices, actual and predicted](level1/outputs/actual_vs_predicted.png)

## Run it

You need Python 3.12 or newer.

```
pip install -r requirements.txt
python level1/data_preprocessing.py
python level1/linear_regression.py
python level2/logistic_regression.py
python level2/kmeans_clustering.py
jupyter notebook level3
```

Charts are saved in the `outputs` folder beside each task.

## Data

Everything is in `datasets/`. The churn files, `iris.csv` and the house prices are used here. The house prices are the 1970s Boston data, which has a column based on race (`B`), so it is only good for practice. The stock price and sentiment files came with the internship and are not used yet.

## Author

Pasindu Janodh Chandupa Dissanayaka, Software Engineering undergraduate
