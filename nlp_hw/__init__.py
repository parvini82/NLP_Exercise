# Re-export convenience APIs
from .data import load_magazine_dataset, prepare_labels
from .rules import build_keyword_dictionary, RuleBasedClassifier
from .embeddings import load_embedding_model, generate_embeddings
from .models import train_svm, train_random_forest, train_knn
from .inference import TextClassifier
