
import os

from src.train_model import (
    load_and_prepare_data,
    train_naive_bayes,
    train_logistic_regression,
    train_svm
)

from src.evaluate_model import evaluate_model
from src.model_selection import save_best_model


def main():

    print("\nLoading and preparing dataset...")

    X_train, X_test, y_train, y_test, vectorizer = load_and_prepare_data()

    print("Dataset loaded successfully!")

    models = {}

    print("\nTraining Naive Bayes...")
    models["Naive Bayes"] = train_naive_bayes(X_train, y_train)

    print("Training Logistic Regression...")
    models["Logistic Regression"] = train_logistic_regression(X_train, y_train)

    print("Training SVM...")
    models["SVM"] = train_svm(X_train, y_train)

    print("\nEvaluating models...")

    results = {}

    for name, model in models.items():

        results[name] = evaluate_model(model, X_test, y_test)

        print(f"\n{name}")
        print(f"Accuracy: {results[name]['accuracy'] * 100:.2f}%")
        print(f"Precision: {results[name]['precision'] * 100:.2f}%")
        print(f"Recall: {results[name]['recall'] * 100:.2f}%")
        print(f"F1 Score: {results[name]['f1_score'] * 100:.2f}%")

    os.makedirs("models", exist_ok=True)

    print("\nSelecting and saving the best model...")

    best_name, best_score = save_best_model(
        models,
        results,
        vectorizer
    )

    print("\nTraining completed successfully!")
    print(f"Best Model: {best_name}")
    print(f"Best F1 Score: {best_score * 100:.2f}%")
    print("\nModel files saved inside the models folder.")


if __name__ == "__main__":
    main()
