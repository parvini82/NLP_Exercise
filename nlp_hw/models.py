from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


def train_svm(X_train, y_train):
    model = SVC(kernel="rbf", random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def train_knn(X_train, y_train, n_neighbors: int = 5, metric: str = "minkowski"):
    model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric, n_jobs=-1)
    model.fit(X_train, y_train)
    return model
