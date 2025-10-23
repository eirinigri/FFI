# train_personality_model.py

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# --- 1. ΡΥΘΜΙΣΕΙΣ (ΑΠΑΡΑΙΤΗΤΕΣ ΑΛΛΑΓΕΣ) ---

# !!! ΑΛΛΑΞΕ ΑΥΤΟ !!!
# Βάλε τα ονόματα των αρχείων σου
TRAIN_FILE_PATH = 'train_data.pkl'  # π.χ. 'data/train_features.pkl'
TEST_FILE_PATH = 'test_data.pkl'    # π.χ. 'data/test_features.pkl'

# !!! ΑΛΛΑΞΕ ΑΥΤΟ !!!
# Βάλε τα ΑΚΡΙΒΗ ονόματα των 5 στηλών-στόχων (Y)
# όπως είναι μέσα στα αρχεία .pkl σου
TARGET_COLUMNS = [
    'O'
    'C'
    'E'
    'A'
    'N'
]

# ---------------------------------------------------


def load_data(train_path, test_path):
    """Φορτώνει τα train και test .pkl αρχεία."""
    print(f"Φόρτωση δεδομένων εκπαίδευσης από {train_path}...")
    try:
        with open(train_path, 'rb') as f:
            train_data = pickle.load(f)
        
        print(f"Φόρτωση δεδομένων δοκιμής από {test_path}...")
        with open(test_path, 'rb') as f:
            test_data = pickle.load(f)
            
        print("Η φόρτωση ολοκληρώθηκε.")
        
        # Υποθέτουμε ότι τα pkl περιέχουν DataFrames. 
        # Αν όχι, αυτό το σημείο χρειάζεται αλλαγή.
        if not (isinstance(train_data, pd.DataFrame) and isinstance(test_data, pd.DataFrame)):
            print("ΠΡΟΕΙΔΟΠΟΙΗΣΗ: Τα δεδομένα δεν είναι pandas DataFrames.")
            print("Ίσως χρειαστεί να αλλάξεις τον κώδικα για να τα διαχειριστείς.")
            
        return train_data, test_data
        
    except FileNotFoundError as e:
        print(f"ΣΦΑΛΜΑ: Δεν βρέθηκε το αρχείο {e.filename}. Έλεγξε τα μονοπάτια (paths).")
        return None, None
    except Exception as e:
        print(f"Προέκυψε σφάλμα κατά τη φόρτωση: {e}")
        return None, None


def separate_features_targets(data, target_cols):
    """Ξεχωρίζει τα X (features) από τα Y (targets)."""
    try:
        Y = data[target_cols]
        X = data.drop(columns=target_cols)
        return X, Y
    except KeyError as e:
        print(f"ΣΦΑΛΜΑ: Η στήλη {e} (πιθανόν από τις TARGET_COLUMNS) δεν βρέθηκε στο DataFrame.")
        print("Έλεγξε ότι τα ονόματα στο TARGET_COLUMNS είναι 100% σωστά.")
        return None, None


def scale_features(X_train, X_test):
    """Εφαρμόζει StandardScaler (fit στο train, transform σε train/test)."""
    print("Εφαρμογή StandardScaler...")
    scaler = StandardScaler()
    
    # Fit ΜΟΝΟ στο train set
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform ΚΑΙ στα δύο sets
    X_test_scaled = scaler.transform(X_test)
    
    print("Scaling ολοκληρώθηκε.")
    return X_train_scaled, X_test_scaled, scaler


def train_baseline_model(X_train, Y_train):
    """Εκπαιδεύει ένα RandomForestRegressor ως baseline."""
    print("Ξεκινά η εκπαίδευση του RandomForestRegressor...")
    
    # n_jobs=-1 για να χρησιμοποιήσει όλους τους πυρήνες
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    model.fit(X_train, Y_train)
    
    print("Η εκπαίδευση ολοκληρώθηκε.")
    return model


def evaluate_model(model, X_test, Y_test, target_cols):
    """Αξιολογεί το μοντέλο στο test set και τυπώνει το MAE."""
    print("\n--- ΑΞΙΟΛΟΓΗΣΗ ΜΟΝΤΕΛΟΥ (στο Test Set) ---")
    
    # Κάνε προβλέψεις
    Y_pred = model.predict(X_test)
    
    # 1. Συνολικό MAE
    total_mae = mean_absolute_error(Y_test, Y_pred)
    print(f"Συνολικό Μέσο Απόλυτο Σφάλμα (MAE): {total_mae:.4f}")
    print(f"(Κατά μ.ό., η πρόβλεψη στην κλίμακα 1-5 πέφτει έξω κατά {total_mae:.4f} μονάδες)")
    
    # 2. MAE ανά χαρακτηριστικό προσωπικότητας
    print("\n--- MAE ανά Χαρακτηριστικό ---")
    
    # Εάν το Y_test είναι DataFrame
    if isinstance(Y_test, pd.DataFrame):
        for i, trait in enumerate(target_cols):
            mae_trait = mean_absolute_error(Y_test[trait], Y_pred[:, i])
            print(f"{trait}: {mae_trait:.4f}")
    else: 
        # Εάν το Y_test είναι numpy array
        for i, trait in enumerate(target_cols):
            mae_trait = mean_absolute_error(Y_test[:, i], Y_pred[:, i])
            print(f"{trait}: {mae_trait:.4f}")


def analyze_feature_importance(model, feature_names):
    """Αναλύει και οπτικοποιεί τη σημαντικότητα των χαρακτηριστικών."""
    print("\n--- ΑΝΑΛΥΣΗ ΣΗΜΑΝΤΙΚΟΤΗΤΑΣ ΧΑΡΑΚΤΗΡΙΣΤΙΚΩΝ ---")
    
    importances = model.feature_importances_
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("Τα 15 πιο σημαντικά χαρακτηριστικά:")
    print(importance_df.head(15))
    
    # Οπτικοποίηση
    print("\nΔημιουργία γραφήματος feature importance...")
    plt.figure(figsize=(10, 8))
    sns.barplot(
        x='Importance', 
        y='Feature', 
        data=importance_df.head(20) # Δείξε τα top 20
    )
    plt.title('Σημαντικότητα Χαρακτηριστικών (Random Forest)')
    plt.xlabel('Βαθμός Σημαντικότητας')
    plt.ylabel('Χαρακτηριστικό')
    plt.tight_layout()
    
    # Αποθήκευση του γραφήματος
    plot_filename = 'feature_importance.png'
    plt.savefig(plot_filename)
    print(f"Το γράφημα αποθηκεύτηκε ως '{plot_filename}'")
    # plt.show() # Απο-σχολίασε αυτό αν τρέχεις σε περιβάλλον όπως Jupyter


def main():
    """Κύρια ροή εκτέλεσης του script."""
    
    # Βήμα 1: Φόρτωση
    train_data, test_data = load_data(TRAIN_FILE_PATH, TEST_FILE_PATH)
    if train_data is None or test_data is None:
        return # Σταμάτα αν η φόρτωση απέτυχε
        
    # Βήμα 2: Διαχωρισμός X/Y
    X_train, Y_train = separate_features_targets(train_data, TARGET_COLUMNS)
    X_test, Y_test = separate_features_targets(test_data, TARGET_COLUMNS)
    if X_train is None or X_test is None:
        return # Σταμάτα αν ο διαχωρισμός απέτυχε
        
    # Αποθήκευσε τα ονόματα των features ΠΡΙΝ το scaling (χρήσιμο για μετά)
    feature_names = X_train.columns
    
    # Βήμα 3: Scaling
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Βήμα 4: Εκπαίδευση
    model = train_baseline_model(X_train_scaled, Y_train)
    
    # Βήμα 5: Αξιολόγηση
    evaluate_model(model, X_test_scaled, Y_test, TARGET_COLUMNS)
    
    # Βήμα 6: Ανάλυση Χαρακτηριστικών
    analyze_feature_importance(model, feature_names)
    
    print("\nΗ διαδικασία ολοκληρώθηκε.")


if __name__ == "__main__":
    main()