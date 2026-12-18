# Data science coursework · UPB

Projects from the Data Science course of Computer Systems Engineering at Universidad Privada Boliviana
(8th semester). Python, pandas, scikit-learn, TensorFlow/Keras and Scrapy. Code comments are in Spanish.

| Folder | Problem | Techniques |
| --- | --- | --- |
| [01-bike-buyer-prediction](01-bike-buyer-prediction) | Predict which prospective customers will buy a bike from customer profiles. | Feature engineering with pandas, label encoding, scaling, a regularized dense neural network in Keras, ROC AUC. |
| [02-international-purchases](02-international-purchases) | Classify whether a customer buys internationally, with an imbalanced target. | Logistic regression, random forest and a neural network with class weights; ROC curve, F1, precision and recall. |
| [03-mnist-digit-recognizer](03-mnist-digit-recognizer) | Recognize handwritten digits drawn on screen. | Dense network trained on MNIST with early stopping and checkpoints, plus a Tkinter drawing app for live prediction. |
| [04-cifar10-cnn](04-cifar10-cnn) | Classify CIFAR-10 images. | Convolutional neural network (Conv2D, pooling, dropout) with data augmentation, trained on GPU. |
| [05-pca-kmeans](05-pca-kmeans) | Group countries by population and area. | Standardization, PCA and K-means clustering with matplotlib plots. |
| [06-web-scraping](06-web-scraping) | Build a country dataset from the web. | A Scrapy spider and a requests + BeautifulSoup scraper that export to CSV. |

## Run

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib scrapy beautifulsoup4 pillow
cd 01-bike-buyer-prediction && python NN-BikeBuyerPredict.py
```

Each script reads the CSV in its own folder. The customer datasets are course material based on the
fictional AdventureWorks sample data.
