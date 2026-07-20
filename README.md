# Cat vs Dog Classifier (SVM) 🐱🐶

This is my third task for the Prodigy InfoTech ML Internship — building a Support
Vector Machine that can tell cats and dogs apart just by looking at their photos.

I used the classic [Kaggle Dogs vs Cats dataset](https://www.kaggle.com/c/dogs-vs-cats/data)
for this (well, a mirror of it, since the original competition is closed and doesn't
let you download data anymore).

## What I actually did

Instead of just running one SVM and calling it done, I wanted to actually compare
approaches and see what works better — so this project does a bit more:

- Tried feeding the model **raw pixel values** vs **HOG features** (Histogram of
  Oriented Gradients — basically captures edges and shapes instead of raw brightness)
- Compared **three different kernels**: linear, rbf, and poly
- Ran `GridSearchCV` to actually tune the best combination instead of guessing
  hyperparameters
- Checked the results properly with a confusion matrix and classification report,
  not just a single accuracy number
- Built a small CLI script so I can just point it at any photo and get a prediction

## How it went

Final accuracy came out to **71%** after tuning. HOG features clearly beat raw
pixels — makes sense, since raw pixels are just brightness values and don't really
"understand" shapes the way HOG does.

The model is a bit better at recognizing cats than dogs (you can see this in
`tuned_svm_confusion_matrix.png`) — something I'd want to dig into more if I revisit
this, maybe with a larger training set.

## Running it yourself

Install what you need:
```bash
pip install opencv-python scikit-learn scikit-image matplotlib joblib
```

Get the dataset so you have `Cat/` and `Dog/` folders sitting next to these scripts,
then:
```bash
python train_svm.py
```

This trains everything, compares features/kernels, tunes the model, and saves it.

To test on a single photo:
```bash
python predict_image.py path/to/any_image.jpg
```

## Why SVM and not a neural network?

Because this task specifically asked for SVM 🙂 A CNN would almost certainly do
better here, but the point of this task was learning how a classical ML model
handles image data — which meant figuring out that raw pixels aren't great features
for images, and that something like HOG helps bridge that gap.