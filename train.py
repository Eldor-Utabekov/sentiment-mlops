import mlflow
import mlflow.sklearn
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sentiment_engine.data import load_data

def train():
    """
    Main training routine. 
    Uses GridSearchCV to find the optimal balance between 
    feature count (TF-IDF) and classifier performance.
    """
    mlflow.set_experiment("Baseline_experiment")
    
    # load_data is limited to 5k rows to keep dev cycles fast
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42
    )

    # Pipeline ensures that vectorizer parameters don't leak 
    # information from the validation folds during CV.
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))), 
        ('clf', LinearSVC()) 
    ])

    # Search space covers linear models (fast/interpretable) 
    # and ensemble models (robust).
    param_grid = [
        {
            'clf': [LogisticRegression(max_iter=1000)],
            'tfidf__max_features': [5000, 10000]
        },
        {
            'clf': [LinearSVC(dual=False, max_iter=2000)],
            'clf__C': [0.01, 0.1, 1.0]
        },
        {
            'clf': [RandomForestClassifier(n_estimators=100)],
            'clf__max_depth': [None]
        }
    ]

    grid_search = GridSearchCV(pipe, param_grid, cv=3, n_jobs=-1, verbose=1)

    with mlflow.start_run(run_name="Champion_Search"):
        print("🚀 Tuning hyperparameters...")
        grid_search.fit(X_train, y_train)
        
        # Log metadata to MLflow for experiment tracking
        best_model = grid_search.best_estimator_
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("cv_accuracy", grid_search.best_score_)
        mlflow.sklearn.log_model(best_model, "model")
        
        print(f"📊 Best Score: {grid_search.best_score_:.4f}")
        
        # Save champion for serve.py and local testing
        joblib.dump(best_model, "models/baseline_model.pkl")
        print("✅ Model exported to models/baseline_model.pkl")

if __name__ == "__main__":
    train()