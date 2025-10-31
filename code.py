# Standard Libraries
import numpy as np
from scipy.stats import pearsonr, kurtosis, spearmanr
from scipy.io import loadmat
import warnings
import joblib

# Progress Bar
from tqdm import tqdm

# Data Manipulation and Preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

# Datasets
from sklearn.datasets import make_classification

# Metrics and Performance
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning

# Feature Selection
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
    VarianceThreshold,
    SelectPercentile,
    chi2,
    RFE,
    RFECV,
)
from skfeature.function.similarity_based import lap_score, fisher_score

# Dimensionality Reduction
from sklearn.decomposition import PCA

# Machine Learning Models
from sklearn.linear_model import Lasso, Ridge, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)

# Clustering
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore", category=ConvergenceWarning)

import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")


###############################################################################
# BASE FEATURE SELECTORS
###############################################################################
class FeatureSelectors:
    def __init__(self, X, y):
        """
        Initialize the feature selection algorithms with data.

        Parameters:
        X (array-like): Feature matrix (samples x features)
        y (array-like): Target labels
        """
        self.X = X
        self.y = y
        self.n_features = X.shape[1]

    # def select_relieff(self):
    #     """ReliefF-based feature importance."""
    #     from skrebate import ReliefF
    #     relieff = ReliefF(n_neighbors=10)
    #     relieff.fit(self.X, self.y)
    #     return relieff.feature_importances_

    # def select_permutation_importance(self):
    #     """Permutation importance for feature selection."""
    #     from sklearn.inspection import permutation_importance
    #     model = RandomForestClassifier(n_estimators=100, random_state=42)
    #     model.fit(self.X, self.y)
    #     result = permutation_importance(model, self.X, self.y, random_state=42)
    #     return result.importances_mean

    def select_f_classif(self):
        """ANOVA F-statistic method."""
        selector = SelectKBest(f_classif, k="all")
        selector.fit(self.X, self.y)
        return selector.scores_

    def select_mutual_info(self):
        """Mutual Information method."""
        selector = SelectKBest(mutual_info_classif, k='all')
        selector.fit(self.X, self.y)
        return selector.scores_

    def select_lasso(self):
        """Lasso method (no scaling applied)."""
        lasso = Lasso(alpha=0.01)
        lasso.fit(self.X, self.y)
        return np.abs(lasso.coef_)

    def select_ridge(self):
        """Ridge regression coefficients."""
        ridge = Ridge(alpha=0.01)
        ridge.fit(self.X, self.y)
        return np.abs(ridge.coef_)

    def select_random_forest(self):
        """Random Forest Feature Importance."""
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(self.X, self.y)
        return rf.feature_importances_

    # def select_gradient_boosting(self):
    #     """Gradient Boosting Feature Importance."""
    #     gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    #     gb.fit(self.X, self.y)
    #     return gb.feature_importances_

    def select_extra_trees(self):
        """Extra Trees Feature Importance."""
        extra_trees = ExtraTreesClassifier(n_estimators=100, random_state=42)
        extra_trees.fit(self.X, self.y)
        return extra_trees.feature_importances_

    def select_variance_threshold(self):
        """Variance Threshold method."""
        selector = VarianceThreshold(threshold=0.01)
        selector.fit(self.X)
        return selector.variances_

    # def select_pca(self):
    #     """PCA-based feature importance."""
    #     pca = PCA(n_components=self.n_features)
    #     pca.fit(self.X)
    #     return np.abs(pca.components_[0, :])

    def select_decision_tree(self):
        """Decision Tree-based feature importance."""
        dt = DecisionTreeClassifier(random_state=42)
        dt.fit(self.X, self.y)
        return dt.feature_importances_

    def select_kmeans(self):
        """KMeans clustering-based variance contribution."""
        kmeans = KMeans(n_clusters=len(np.unique(self.y)), random_state=42)
        kmeans.fit(self.X)
        return np.var(kmeans.cluster_centers_, axis=0)

    def select_gini_importance(self):
        """Feature Gini importance from a Decision Tree."""
        dt = DecisionTreeClassifier(criterion="gini", random_state=42)
        dt.fit(self.X, self.y)
        return dt.feature_importances_

    def select_entropy_importance(self):
        """Feature entropy importance from a Decision Tree."""
        dt = DecisionTreeClassifier(criterion='entropy', random_state=42)
        dt.fit(self.X, self.y)
        return dt.feature_importances_

    def select_mean_abs(self):
        """Mean absolute values of features."""
        return np.mean(np.abs(self.X), axis=0)

    def select_median_abs(self):
        """Median absolute values of features."""
        return np.median(np.abs(self.X), axis=0)

    def select_std_dev(self):
        """Standard deviation of features."""
        return np.std(self.X, axis=0)

    def select_min_max_diff(self):
        """Difference between max and min values of features."""
        return np.max(self.X, axis=0) - np.min(self.X, axis=0)

    def select_kurtosis(self):
        """Kurtosis of features."""
        from scipy.stats import kurtosis

        return kurtosis(self.X, axis=0)

method_names = [
    method for method in dir(FeatureSelectors) if method.startswith("select_")
]

###############################################################################
# FUNCTIONS NEEDED FOR NORMAL K-CENTER
###############################################################################
def generate_vectors(n_vectors, random_state=42):
    """
    Generate a set of vectors consisting of simplex vectors (weights for base selectors)
    and uniform vectors (number of features selected and model used).

    Parameters:
    - n_vectors: Number of vectors to generate.
    - random_state: Seed for random number generation to ensure reproducibility.

    Returns:
    - result_vectors: A concatenated array of simplex and uniform vectors.
    """
    global method_names

    # Set random seed for reproducibility
    np.random.seed(random_state)

    dim = len(method_names)

    # Calculate the number of repeats for basis vectors
    repeats = n_vectors

    # Generate basis vectors (identity matrix repeated)
    basis_vectors = np.eye(dim)
    basis_vectors = np.repeat(basis_vectors, repeats, axis=0)

    # Generate remaining vectors using Dirichlet distribution
    concentration = np.ones(dim)
    remaining_vectors = np.random.dirichlet(concentration, size=n_vectors)

    # Combine basis vectors and remaining vectors
    simplex_vectors = np.vstack((basis_vectors, remaining_vectors))

    # Generate uniform vectors (for #features selected and model used)
    uniform_vectors = np.random.uniform(0, 1, size=(simplex_vectors.shape[0], 2))

    # Concatenate simplex and uniform vectors
    result_vectors = np.hstack((simplex_vectors, uniform_vectors))

    return result_vectors

import numpy as np

def k_center_algorithm(points, k, random_state=42):
    np.random.seed(random_state)
    n_points = points.shape[0]
    initial_idx = np.random.randint(n_points)
    centers = [points[initial_idx]]
    if k == 1:
        return np.array(centers)
    
    # Track the closest distance of each point to any selected center
    min_distances = np.sum(np.abs(points - centers[0]), axis=1)  # L1 norm
    
    for _ in tqdm(range(k - 1), desc="k-Center", unit="set"):
        # Find the point farthest from all currently selected centers
        farthest_idx = np.argmax(min_distances)
        new_center = points[farthest_idx]
        centers.append(new_center)
        
        # Compute distance from all points to the NEW center only
        dist_to_new_center = np.sum(np.abs(points - new_center), axis=1)
        
        # Update min_distances: keep the smaller of current min or new distance
        min_distances = np.minimum(min_distances, dist_to_new_center)
    
    return np.array(centers)

def get_weights(n_total, n_center):
    functions_finite = generate_vectors(n_total)
    centers = k_center_algorithm(functions_finite, n_center)
    return centers

###############################################################################
# ENHANCED K-CENTER
###############################################################################
def enhanced_k_center_algorithm(
    k, points, epsilon, X, y, all_scores, random_state=42
):
    global method_names
    dim = len(method_names)

    centers = []
    center_scores = []
    remaining_points = points.copy()

    best_mean_score = 0
    best_std_score = 0
    best_center = None

    np.random.seed(random_state)
    

    with tqdm(total=k, desc="ENHANCED K...", unit="set") as pbar:
        while k >= 1 and remaining_points.shape[0] > 0:
            # Step 1: Select the farthest point from existing centers
            if len(centers) == 0:
                idx = np.random.randint(remaining_points.shape[0])
                new_center = remaining_points[idx]
            else:
                distances = np.min(
                    np.linalg.norm(
                        remaining_points[:, np.newaxis] - np.array(centers), axis=2
                    ),
                    axis=1,
                )
                farthest_idx = np.argmax(distances)
                new_center = remaining_points[farthest_idx]

            # Step 2: Evaluate the new center

            # could be changed
            num_features = 20 + int(30 * new_center[dim])
            top_k_indices = get_weighted_top_k_indices(all_scores, new_center, num_features)
            X_selected = X[:, top_k_indices]

            # could be changed
            k_for_knn = int(new_center[dim + 1] * 10) + 1

            model = KNeighborsClassifier(n_neighbors=k_for_knn)

            cv_scores = cross_val_score(model, X_selected, y, cv=10, scoring="accuracy")

            mean_score, std_score = np.mean(cv_scores), np.std(cv_scores)

            # Step 3: Update the best center, score, and standard deviation
            if mean_score > best_mean_score:
                best_mean_score = mean_score
                best_std_score = std_score
                best_center = new_center

            # Step 4: Add the new center and its score to the lists
            centers.append(new_center)
            center_scores.append(mean_score)
            k -= 1

            # Update the progress bar
            pbar.update(1)

            # Step 5: Eliminate points that cannot improve the best score
            for c_prime, c_prime_score in zip(centers, center_scores):
                if not np.array_equal(c_prime, best_center):
                    # Compute the elimination radius
                    R_c_prime = (best_mean_score - c_prime_score) / (
                        epsilon * best_mean_score
                    )
                    distances_to_c_prime = np.linalg.norm(
                        remaining_points - c_prime, axis=1
                    )
                    remaining_points = remaining_points[
                        distances_to_c_prime > R_c_prime
                    ]

    best_k_for_knn = 3 + int(10 * best_center[dim + 1])
    best_num_features =  20 + int(30 * best_center[dim])

    return best_mean_score, best_std_score, best_k_for_knn, best_num_features, best_center, len(centers)

def evaluate_model(X_selected, y, classifier):
    if classifier == "SVM":
        model = SVC(kernel="linear", random_state=42)
    elif classifier == "LR":
        model = LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=42
        )
    elif classifier == "RF":
        model = RandomForestClassifier(
            n_estimators=100, criterion="entropy", random_state=42, max_depth=3
        )
    else:
        raise ValueError(
            f"Invalid classifier '{classifier}'. Valid options are: 'SVM', 'LR', 'RF'."
        )

    cv_scores = cross_val_score(model, X_selected, y, cv=10, scoring="accuracy")
    return np.mean(cv_scores), np.std(cv_scores)


###############################################################################
# FUNCTIONS TO GET BASE SCORES
###############################################################################
def scale_to_unit_range(scores):
    min_score = np.min(scores)
    max_score = np.max(scores)
    return (scores - min_score) / (max_score - min_score)

def get_selector_scores(X, y):
    global method_names

    feature_selectors = FeatureSelectors(X, y)

    # Apply each feature selector and get their scores
    all_scores = []
    for method_name in tqdm(method_names, desc="Getting scores", unit="set"):
        selector_method = getattr(feature_selectors, method_name)  # Get the method
        scores = selector_method()
        scores_scaled = scale_to_unit_range(scores)
        all_scores.append(scores_scaled)

    return all_scores


###############################################################################
# FUNCTIONS TO APPLY AFTER NORMAL K-CENTER
###############################################################################
def get_weighted_top_k_indices(all_scores, weights, num_features):
    global method_names

    dim = len(method_names)
    weighted_scores = []

    for idx in range(dim):
        weight = weights[idx]
        weighted_scores.append(weight * all_scores[idx])

    combined_scores = np.sum(weighted_scores, axis=0)

    top_k_indices = np.argsort(combined_scores)[::-1][:num_features]

    return top_k_indices

def get_best_weights(X, y, all_scores, weights_list):
    max_mean_score = 0
    max_std_score = 0
    best_weights = None

    global method_names
    dim = len(method_names)

    for weights in tqdm(weights_list, desc="NORMAL K...", unit="set"):

        # could be changed
        num_features = 20 + int(30 * weights[dim])
        top_k_indices = get_weighted_top_k_indices(all_scores, weights, num_features)
        X_selected = X[:, top_k_indices]

        # could be changed
        k_for_knn = int(weights[dim + 1] * 10) + 1

        model = KNeighborsClassifier(n_neighbors=k_for_knn)

        cv_scores = cross_val_score(model, X_selected, y, cv=10, scoring="accuracy")

        mean_score, std_score = np.mean(cv_scores), np.std(cv_scores)

        # print("Evaluating k:",k_for_knn)
        # print("Evaluating #:", num_features)
        # print("Score:", np.round(mean_score), 3)

        if mean_score > max_mean_score:
            max_mean_score = mean_score
            max_std_score = std_score
            best_weights = weights

    best_k_for_knn = 3 + int(10 * best_weights[dim + 1])
    best_num_features =  20 + int(30 * best_weights[dim])

    return max_mean_score, max_std_score, best_k_for_knn, best_num_features, best_weights


###############################################################################
# GET BASE ACCURACIES
###############################################################################
def get_selector_accuracies(X, y, all_scores):
    mean_cvs = []
    std_cvs = []
    best_ks = []
    best_ns = []

    total_num_features = X.shape[1]

    counter = 0

    for score in tqdm(all_scores, desc="BASES...", unit="set"):
        max_mean_score = 0
        max_std_score = 0

        best_k_for_knn = None
        best_num_features = None

        

        for k_for_knn in range(3, 14):
            # 0.005 could be changed
            for num_features in range(20, 50, 5):

                top_k_indices = np.argsort(score)[::-1][:num_features]
                X_selected = X[:, top_k_indices]

                model = KNeighborsClassifier(n_neighbors=k_for_knn)

                cv_scores = cross_val_score(model, X_selected, y, cv=10, scoring="accuracy")

                mean_score, std_score = np.mean(cv_scores), np.std(cv_scores)

                counter += 1

                # print("Evaluating k:",k_for_knn)
                # print("Evaluating #:", num_features)
                # print("Score:", np.round(mean_score), 3)

                if mean_score > max_mean_score:
                    max_mean_score = mean_score
                    max_std_score = std_score

                    best_k_for_knn = k_for_knn
                    best_num_features = num_features

        mean_cvs.append(max_mean_score)
        std_cvs.append(max_std_score)
        best_ks.append(best_k_for_knn)
        best_ns.append(best_num_features)

    print("Count = ", counter)

    return mean_cvs, std_cvs, best_ks, best_ns


###############################################################################
# GET DATASET
###############################################################################
def get_dataset(dataset_name):
    if dataset_name == "synthetic":
        n_samples = 5000
        n_features = 50
        n_informative = 20
        n_redundant = 20
        n_classes = 4

        # Create synthetic data
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_classes=n_classes,
            random_state=42,
        )
    elif (
        dataset_name == "spambase"
        and dataset_name == "students"
        and dataset_name == "digits"
        and dataset_name == "breast"
        and dataset_name == "ionosphere"
    ):
        X = joblib.load(f"{dataset_name}_X.pkl")
        y = joblib.load(f"{dataset_name}_y.pkl")
    else:
        data = loadmat(f"{dataset_name}.mat")
        X = data["X"]  # Feature matrix
        y = data["Y"].ravel()  # Labels (flattened to 1D array)

    n_classes = len(set(y))

    return X, y, X.shape, y.shape, n_classes


###############################################################################
# MAIN METHODS
###############################################################################
def get_statistics(
    n_center,
    n_total,
    epsilon,
    num_features,
    classifier,
    selector_scores,
    X,
    y,
    weights_list,
):

    # best_enhanced_mean, best_enhanced_std, k_picked = enhanced_k_center_algorithm(
    #     k=n_center,
    #     points=weights_list,
    #     epsilon=epsilon,
    #     X=X,
    #     y=y,
    #     all_scores=selector_scores,
    #     num_features=num_features,
    #     classifier=classifier,
    # )

    best_mean_score, best_std_score, _, _ = get_best_weights(
        X,
        y,
        selector_scores,
        weights_list,
        num_features,
        classifier=classifier,
    )

    mean_cv, std_cv = get_selector_accuracies(
        X,
        y,
        selector_scores,
        num_features,
        classifier=classifier,
    )

    idx = np.argmax(mean_cv)

    print(
        "OUR METHOD MEAN:",
        np.round(best_mean_score, 4),
        "    OUR METHOD STD:",
        np.round(best_std_score, 4),
    )

    # print(
    #     "ENHANCED METHOD MEAN:",
    #     np.round(best_enhanced_mean, 4),
    #     "    ENHANCED METHOD STD:",
    #     np.round(best_enhanced_std, 4),
    # )

    print(
        "BEST METHOD MEAN:",
        np.round(mean_cv[idx], 4),
        "    BEST METHOD STD:",
        np.round(std_cv[idx], 4),
    )

    return best_mean_score, mean_cv[idx]


def get_selector_scores_from_dataset(dataset_name):

    global method_names

    X, y, X_shape, y_shape, n_classes = get_dataset(dataset_name=dataset_name)

    print("Shape of X (features):", X_shape)
    print("Shape of y (target):", y_shape)
    print("Number of classes:", n_classes)

    selector_scores = get_selector_scores(X, y)
    return selector_scores, X, y


n_total = 10000
epsilon = 0.3

dataset_names = [
    "C:/Users/ASUS/Desktop/Uni/research/COIL20",
    "SMK_CAN_187",
    "lung",
    "ORL"
]

def f1(n_center, selector_scores, X, y):

    print()
    print("NUM CENTERS:", n_center)
    print()

    weights_list = get_weights(
        n_total=n_total, n_center=n_center
    )

    best_mean_score, best_std_score, best_k, best_n, best_weights = get_best_weights(
        X,
        y,
        selector_scores,
        weights_list
    )

    print(np.round(best_weights, 3))

    print(
            "OUR METHOD MEAN:",
            np.round(best_mean_score, 4),
            "    OUR METHOD STD:",
            np.round(best_std_score, 4),
            "    Best K OUR METHOD:",
            best_k,
            "    Best N OUR METHOD:",
            best_n
    )

def f2(n_center, selector_scores, X, y, epsilon):
    print()
    print("NUM CENTERS:", n_center)
    print()

    points = generate_vectors(n_total)

    best_mean_score, best_std_score, best_k, best_n, best_weights, _ = enhanced_k_center_algorithm(
        n_center,
        points,
        epsilon,
        X,
        y,
        selector_scores,
    )

    print(np.round(best_weights, 3))

    print(
            "ENHANCED METHOD MEAN:",
            np.round(best_mean_score, 4),
            "    ENHANCED METHOD STD:",
            np.round(best_std_score, 4),
            "    Best K ENHANCED METHOD:",
            best_k,
            "    Best N ENHANCED METHOD:",
            best_n
    )

def f3(selector_scores, X, y):
    mean_cvs, std_cvs, best_ks, best_ns = get_selector_accuracies(
        X,
        y,
        selector_scores
    )

    idx = np.argmax(mean_cvs)
    print(np.round(mean_cvs, 3))

    print(
            "BEST METHOD MEAN:",
            np.round(mean_cvs[idx], 4),
            "    BEST METHOD STD:",
            np.round(std_cvs[idx], 4),
            "    Best K:",
            best_ks[idx],
            "    Best N:",
            best_ns[idx]
    )

def test_f1(idx):
    selector_scores, X, y = get_selector_scores_from_dataset(dataset_name=dataset_names[idx])
    for i in range(1, 16):
        f1(i * 100, selector_scores, X, y)

def test_f2(idx):
    selector_scores, X, y = get_selector_scores_from_dataset(dataset_name=dataset_names[idx])
    epsilons = [0.5]
    for i in range(1, 16):
        for epsilon in epsilons:
            f2(i * 100, selector_scores, X, y, epsilon)

def test_f3(idx):
    selector_scores, X, y = get_selector_scores_from_dataset(dataset_name=dataset_names[idx])
    f3(selector_scores, X, y)

test_f1(0)
# test_f2(1)
# test_f3(1)