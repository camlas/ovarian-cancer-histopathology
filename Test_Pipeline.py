import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import joblib
import cv2
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, roc_curve, \
    auc
import warnings

# Filter warnings
warnings.filterwarnings("ignore")

# Base directories
BASE_DIR = "ovarian_cancer_analysis"
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
VIS_DIR = os.path.join(BASE_DIR, "visualizations")
FEATURES_DIR = os.path.join(BASE_DIR, "extracted_features")
TEST_DIR = os.path.join(BASE_DIR, "test_results")

# Create test results directory
os.makedirs(TEST_DIR, exist_ok=True)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


# =====================================================
# 1. MODEL ARCHITECTURES (Same as training)
# =====================================================

class OvarianCancerDataset(Dataset):
    def __init__(self, dataset_dir, transform=None):
        self.transform = transform
        self.dataset_dir = dataset_dir
        self.cancer_dir = os.path.join(dataset_dir, "Ovarian_Cancer")
        self.non_cancer_dir = os.path.join(dataset_dir, "Ovarian_Non_Cancer")

        self.cancer_images = [(os.path.join(self.cancer_dir, img), 1)
                              for img in os.listdir(self.cancer_dir)
                              if img.endswith(('.png', '.jpg', '.jpeg'))]
        self.non_cancer_images = [(os.path.join(self.non_cancer_dir, img), 0)
                                  for img in os.listdir(self.non_cancer_dir)
                                  if img.endswith(('.png', '.jpg', '.jpeg'))]

        self.all_images = self.cancer_images + self.non_cancer_images

    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, idx):
        img_path, label = self.all_images[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label, img_path


class CLAHE(object):
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        img_np = np.array(img)

        if len(img_np.shape) == 3:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
            cl = clahe.apply(l)
            updated_lab = cv2.merge((cl, a, b))
            img_np = cv2.cvtColor(updated_lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
            img_np = clahe.apply(img_np)

        return Image.fromarray(img_np)


class BilateralFilter(object):
    def __init__(self, d=9, sigma_color=75, sigma_space=75):
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def __call__(self, img):
        img_np = np.array(img)
        filtered = cv2.bilateralFilter(img_np, self.d, self.sigma_color, self.sigma_space)
        return Image.fromarray(filtered)


class AttentionBlock(nn.Module):
    def __init__(self, in_features):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_features, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        attention_map = self.attention(x)
        return x * attention_map, attention_map


class AttentionResNet50(nn.Module):
    def __init__(self, num_classes=2):
        super(AttentionResNet50, self).__init__()
        from torchvision import models
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.attention = AttentionBlock(2048)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)

    def extract_features(self, x):
        features = self.features(x)
        attended_features, attention_map = self.attention(features)
        pooled_features = self.gap(attended_features)
        flattened_features = pooled_features.view(pooled_features.size(0), -1)
        return flattened_features, features, attention_map

    def forward(self, x):
        features = self.features(x)
        attended_features, attention_map = self.attention(features)
        pooled_features = self.gap(attended_features)
        pooled_features = pooled_features.view(pooled_features.size(0), -1)
        output = self.fc(pooled_features)
        return output


class AttCNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super(AttCNNClassifier, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        attention_weights = self.attention(x)
        attended_features = x * attention_weights
        logits = self.classifier(attended_features)
        return logits, attention_weights


# =====================================================
# 2. MODEL LOADING FUNCTIONS
# =====================================================

def load_saved_models():
    """Load all saved models and components"""
    print("Loading saved models and components...")

    # Check if all required files exist
    required_files = [
        'feature_extractor_resnet50.pth',
        'rf_feature_selector.pkl',
        'selected_features.pkl',
        'feature_scaler.pkl',
        'best_attcnn_classifier.pth',
        'train_indices.npy',
        'val_indices.npy',
        'test_indices.npy'
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(MODELS_DIR, file)):
            missing_files.append(file)

    if missing_files:
        raise FileNotFoundError(f"Missing required model files: {missing_files}")

    # Load feature extractor
    feature_extractor = AttentionResNet50().to(device)
    checkpoint = torch.load(os.path.join(MODELS_DIR, 'feature_extractor_resnet50.pth'), map_location=device)
    feature_extractor.load_state_dict(checkpoint['model_state_dict'])
    feature_extractor.eval()

    # Load feature selector (Random Forest)
    rf_selector = joblib.load(os.path.join(MODELS_DIR, 'rf_feature_selector.pkl'))

    # Load selected features list
    with open(os.path.join(MODELS_DIR, 'selected_features.pkl'), 'rb') as f:
        selected_features = pickle.load(f)

    # Load feature scaler
    scaler = joblib.load(os.path.join(MODELS_DIR, 'feature_scaler.pkl'))

    # Load AttCNN classifier
    classifier_checkpoint = torch.load(os.path.join(MODELS_DIR, 'best_attcnn_classifier.pth'), map_location=device)
    input_dim = classifier_checkpoint['input_dim']
    classifier = AttCNNClassifier(input_dim).to(device)
    classifier.load_state_dict(classifier_checkpoint['model_state_dict'])
    classifier.eval()

    # Load data splits
    train_indices = np.load(os.path.join(MODELS_DIR, 'train_indices.npy'))
    val_indices = np.load(os.path.join(MODELS_DIR, 'val_indices.npy'))
    test_indices = np.load(os.path.join(MODELS_DIR, 'test_indices.npy'))

    print("All models loaded successfully!")

    return {
        'feature_extractor': feature_extractor,
        'rf_selector': rf_selector,
        'selected_features': selected_features,
        'scaler': scaler,
        'classifier': classifier,
        'train_indices': train_indices,
        'val_indices': val_indices,
        'test_indices': test_indices,
        'input_dim': input_dim
    }


# =====================================================
# 3. TESTING FUNCTIONS
# =====================================================

def test_single_image(image_path, models_dict, dataset_path="../dataset"):
    """Test a single image through the complete pipeline with CORRECT feature selection"""
    print(f"Testing single image: {os.path.basename(image_path)}")

    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
        BilateralFilter(d=9, sigma_color=75, sigma_space=75),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Step 1: Feature extraction
    feature_extractor = models_dict['feature_extractor']
    with torch.no_grad():
        features, _, attention_map = feature_extractor.extract_features(image_tensor)
        features = features.cpu().numpy()

    print(f"Extracted features shape: {features.shape}")

    # Step 2: CRITICAL FIX - Use the exact SHAP-selected feature indices
    selected_feature_indices = models_dict['selected_features']  # These are the SHAP-selected indices
    print(f"Using SHAP-selected feature indices: {len(selected_feature_indices)} features")
    print(f"First 10 indices: {selected_feature_indices[:10]}")

    # Select the specific features identified by SHAP
    if all(idx < features.shape[1] for idx in selected_feature_indices):
        selected_feature_values = features[:, selected_feature_indices]
        print(f"Selected features using SHAP indices, shape: {selected_feature_values.shape}")
    else:
        print("Error: Some SHAP indices are out of bounds")
        return None

    # Step 3: Scale features
    scaler = models_dict['scaler']
    scaled_features = scaler.transform(selected_feature_values)
    print(f"Scaled features shape: {scaled_features.shape}")

    # Step 4: Classification
    classifier = models_dict['classifier']
    features_tensor = torch.FloatTensor(scaled_features).to(device)

    with torch.no_grad():
        logits, attention_weights = classifier(features_tensor)
        probability = torch.sigmoid(logits).cpu().numpy()[0, 0]
        prediction = 1 if probability > 0.5 else 0

    result = {
        'image_path': image_path,
        'prediction': 'Cancer' if prediction == 1 else 'Non-Cancer',
        'probability': float(probability),
        'confidence': float(abs(probability - 0.5) * 2),  # Distance from decision boundary
        'features': features,
        'selected_features': selected_feature_values,
        'attention_map': attention_map.cpu().numpy(),
        'debug_info': {
            'extracted_features_shape': features.shape,
            'selected_features_shape': selected_feature_values.shape,
            'scaled_features_shape': scaled_features.shape,
            'used_shap_indices': True,
            'num_shap_indices': len(selected_feature_indices)
        }
    }

    print(f"Prediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Confidence: {result['confidence']:.4f}")

    return result


def test_multiple_images(image_paths, models_dict, save_results=True):
    """Test multiple images and generate comprehensive report"""
    print(f"Testing {len(image_paths)} images...")

    results = []

    for image_path in tqdm(image_paths, desc="Processing images"):
        try:
            result = test_single_image(image_path, models_dict)
            results.append(result)
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            continue

    if save_results:
        # Save results summary
        summary_data = []
        for result in results:
            summary_data.append({
                'image_path': result['image_path'],
                'prediction': result['prediction'],
                'probability': result['probability'],
                'confidence': result['confidence']
            })

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(os.path.join(TEST_DIR, 'test_results_summary.csv'), index=False)

        # Save detailed results
        with open(os.path.join(TEST_DIR, 'detailed_test_results.pkl'), 'wb') as f:
            pickle.dump(results, f)

    return results


def test_on_holdout_set(models_dict, dataset_path="../dataset"):
    """Test on the holdout test set used during training"""
    print("Testing on holdout test set...")

    # Load test indices
    test_indices = models_dict['test_indices']

    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
        BilateralFilter(d=9, sigma_color=75, sigma_space=75),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create dataset
    dataset = OvarianCancerDataset(dataset_path, transform=transform)

    # Get test images
    test_image_paths = []
    true_labels = []

    for idx in test_indices:
        img_path, label = dataset.all_images[idx]
        test_image_paths.append(img_path)
        true_labels.append(label)

    # Test all images
    results = test_multiple_images(test_image_paths, models_dict, save_results=False)

    # Calculate metrics
    predictions = [1 if r['prediction'] == 'Cancer' else 0 for r in results]
    probabilities = [r['probability'] for r in results]

    # Calculate performance metrics
    cm = confusion_matrix(true_labels, predictions)
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = f1_score(true_labels, predictions)
    mcc = matthews_corrcoef(true_labels, predictions)

    # ROC curve
    fpr, tpr, _ = roc_curve(true_labels, probabilities)
    roc_auc = auc(fpr, tpr)

    # Save test results
    test_results = {
        'accuracy': accuracy,
        'precision': precision,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'f1_score': f1,
        'mcc': mcc,
        'auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'true_labels': true_labels,
        'predictions': predictions,
        'probabilities': probabilities,
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist()
    }

    with open(os.path.join(TEST_DIR, 'holdout_test_results.pkl'), 'wb') as f:
        pickle.dump(test_results, f)

    # Print results
    print("\nHoldout Test Set Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"AUC: {roc_auc:.4f}")

    # Generate visualizations
    plt.figure(figsize=(15, 10))

    # Confusion Matrix
    plt.subplot(2, 3, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    # ROC Curve
    plt.subplot(2, 3, 2)
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)

    # Metrics Bar Plot
    plt.subplot(2, 3, 3)
    metrics = ['Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'MCC']
    values = [accuracy, precision, sensitivity, specificity, f1, mcc]
    plt.bar(metrics, values, color='skyblue')
    plt.title('Performance Metrics')
    plt.ylabel('Score')
    plt.xticks(rotation=45)

    # Probability Distribution
    plt.subplot(2, 3, 4)
    cancer_probs = [probabilities[i] for i in range(len(probabilities)) if true_labels[i] == 1]
    non_cancer_probs = [probabilities[i] for i in range(len(probabilities)) if true_labels[i] == 0]

    plt.hist(cancer_probs, alpha=0.7, label='Cancer', bins=20, color='red')
    plt.hist(non_cancer_probs, alpha=0.7, label='Non-Cancer', bins=20, color='blue')
    plt.xlabel('Prediction Probability')
    plt.ylabel('Frequency')
    plt.title('Probability Distribution')
    plt.legend()
    plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')

    # Prediction Confidence
    plt.subplot(2, 3, 5)
    confidences = [abs(p - 0.5) * 2 for p in probabilities]
    correct_conf = [confidences[i] for i in range(len(confidences)) if predictions[i] == true_labels[i]]
    incorrect_conf = [confidences[i] for i in range(len(confidences)) if predictions[i] != true_labels[i]]

    plt.hist(correct_conf, alpha=0.7, label='Correct', bins=20, color='green')
    plt.hist(incorrect_conf, alpha=0.7, label='Incorrect', bins=20, color='red')
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Frequency')
    plt.title('Confidence Distribution')
    plt.legend()

    # Feature Importance (if available)
    plt.subplot(2, 3, 6)
    if os.path.exists(os.path.join(RESULTS_DIR, 'feature_importance_shap.csv')):
        importance_df = pd.read_csv(os.path.join(RESULTS_DIR, 'feature_importance_shap.csv'))
        top_features = importance_df.head(10)
        plt.barh(top_features['Feature'], top_features['Importance'])
        plt.xlabel('SHAP Importance')
        plt.title('Top 10 Feature Importance')
    else:
        plt.text(0.5, 0.5, 'Feature importance\nnot available',
                 ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Feature Importance')

    plt.tight_layout()
    plt.savefig(os.path.join(TEST_DIR, 'holdout_test_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

    return test_results


def compare_with_training_results():
    """Compare test results with training results"""
    print("Comparing test results with training results...")

    # Load training results if available
    training_results_path = os.path.join(RESULTS_DIR, 'evaluation_results.pkl')
    test_results_path = os.path.join(TEST_DIR, 'holdout_test_results.pkl')

    if not os.path.exists(training_results_path):
        print("Training results not found. Skipping comparison.")
        return

    if not os.path.exists(test_results_path):
        print("Test results not found. Run holdout test first.")
        return

    # Load results
    with open(training_results_path, 'rb') as f:
        training_results = pickle.load(f)

    with open(test_results_path, 'rb') as f:
        test_results = pickle.load(f)

    # Create comparison table
    comparison_data = {
        'Metric': ['Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'MCC', 'AUC'],
        'Training': [
            training_results['accuracy'],
            training_results['precision'],
            training_results['sensitivity'],
            training_results['specificity'],
            training_results['f1_score'],
            training_results['mcc'],
            training_results['auc']
        ],
        'Testing': [
            test_results['accuracy'],
            test_results['precision'],
            test_results['sensitivity'],
            test_results['specificity'],
            test_results['f1_score'],
            test_results['mcc'],
            test_results['auc']
        ]
    }

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df['Difference'] = comparison_df['Testing'] - comparison_df['Training']
    comparison_df['Difference (%)'] = (comparison_df['Difference'] / comparison_df['Training']) * 100

    # Save comparison
    comparison_df.to_csv(os.path.join(TEST_DIR, 'training_vs_testing_comparison.csv'), index=False)

    # Visualize comparison
    plt.figure(figsize=(12, 8))

    x = np.arange(len(comparison_df['Metric']))
    width = 0.35

    plt.bar(x - width / 2, comparison_df['Training'], width, label='Training', alpha=0.8)
    plt.bar(x + width / 2, comparison_df['Testing'], width, label='Testing', alpha=0.8)

    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('Training vs Testing Performance')
    plt.xticks(x, comparison_df['Metric'], rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # Add difference annotations
    for i, diff in enumerate(comparison_df['Difference (%)']):
        plt.annotate(f'{diff:+.1f}%',
                     xy=(i, max(comparison_df['Training'][i], comparison_df['Testing'][i]) + 0.01),
                     ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(TEST_DIR, 'training_vs_testing_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print("Training vs Testing comparison completed!")
    print(comparison_df)

    return comparison_df


def run_demo_test(models_dict, dataset_path="../dataset"):
    """Run a demo test with sample images"""
    print("Running demo test...")

    # Load test indices
    test_indices = models_dict['test_indices']

    # Create dataset to get image paths
    dataset = OvarianCancerDataset(dataset_path, transform=None)

    # Select sample images (5 cancer, 5 non-cancer)
    cancer_samples = []
    non_cancer_samples = []

    for idx in test_indices:
        img_path, label = dataset.all_images[idx]
        if label == 1 and len(cancer_samples) < 5:
            cancer_samples.append(img_path)
        elif label == 0 and len(non_cancer_samples) < 5:
            non_cancer_samples.append(img_path)

        if len(cancer_samples) == 5 and len(non_cancer_samples) == 5:
            break

    sample_images = cancer_samples + non_cancer_samples

    # Test sample images
    print(f"Testing {len(sample_images)} sample images...")
    demo_results = test_multiple_images(sample_images, models_dict)

    # Only proceed if we have results
    if not demo_results:
        print("No demo results obtained. Cannot proceed.")
        return []

    # Create demo summary
    demo_summary = {
        'total_samples': len(demo_results),
        'cancer_samples': len(cancer_samples),
        'non_cancer_samples': len(non_cancer_samples),
        'correct_predictions': sum(1 for r in demo_results if
                                   (r['prediction'] == 'Cancer' and r['image_path'] in cancer_samples) or
                                   (r['prediction'] == 'Non-Cancer' and r['image_path'] in non_cancer_samples)),
        'average_confidence': np.mean([r['confidence'] for r in demo_results]) if demo_results else 0.0
    }

    demo_accuracy = demo_summary['correct_predictions'] / demo_summary['total_samples'] if demo_summary[
                                                                                               'total_samples'] > 0 else 0.0

    print(f"\nDemo Results:")
    print(f"Total samples: {demo_summary['total_samples']}")
    print(f"Correct predictions: {demo_summary['correct_predictions']}")
    print(f"Demo accuracy: {demo_accuracy:.4f}")
    print(f"Average confidence: {demo_summary['average_confidence']:.4f}")

    # Save demo results
    with open(os.path.join(TEST_DIR, 'demo_results.pkl'), 'wb') as f:
        pickle.dump({
            'demo_summary': demo_summary,
            'demo_results': demo_results
        }, f)

    return demo_results


def create_test_report():
    """Create a comprehensive test report"""
    print("Creating comprehensive test report...")

    report = {
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_info': {},
        'test_results': {},
        'demo_results': {},
        'comparison': {}
    }

    # Load model info
    if os.path.exists(os.path.join(RESULTS_DIR, 'pipeline_summary.pkl')):
        with open(os.path.join(RESULTS_DIR, 'pipeline_summary.pkl'), 'rb') as f:
            report['model_info'] = pickle.load(f)

    # Load test results
    test_files = [
        ('holdout_test_results.pkl', 'holdout_test'),
        ('demo_results.pkl', 'demo_test'),
        ('training_vs_testing_comparison.csv', 'comparison')
    ]

    for file_name, key in test_files:
        file_path = os.path.join(TEST_DIR, file_name)
        if os.path.exists(file_path):
            if file_name.endswith('.pkl'):
                with open(file_path, 'rb') as f:
                    report['test_results'][key] = pickle.load(f)
            else:
                report['test_results'][key] = pd.read_csv(file_path).to_dict()

    # Save comprehensive report
    with open(os.path.join(TEST_DIR, 'comprehensive_test_report.pkl'), 'wb') as f:
        pickle.dump(report, f)

    # Create text summary
    with open(os.path.join(TEST_DIR, 'test_report_summary.txt'), 'w') as f:
        f.write("OVARIAN CANCER DETECTION - TEST REPORT\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Report Generated: {report['timestamp']}\n\n")

        if 'holdout_test' in report['test_results']:
            results = report['test_results']['holdout_test']
            f.write("HOLDOUT TEST RESULTS:\n")
            f.write("-" * 25 + "\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Precision: {results['precision']:.4f}\n")
            f.write(f"Sensitivity: {results['sensitivity']:.4f}\n")
            f.write(f"Specificity: {results['specificity']:.4f}\n")
            f.write(f"F1 Score: {results['f1_score']:.4f}\n")
            f.write(f"MCC: {results['mcc']:.4f}\n")
            f.write(f"AUC: {results['auc']:.4f}\n\n")

        if 'demo_test' in report['test_results']:
            demo = report['test_results']['demo_test']['demo_summary']
            f.write("DEMO TEST RESULTS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total samples: {demo['total_samples']}\n")
            f.write(f"Correct predictions: {demo['correct_predictions']}\n")
            f.write(f"Demo accuracy: {demo['correct_predictions'] / demo['total_samples']:.4f}\n")
            f.write(f"Average confidence: {demo['average_confidence']:.4f}\n\n")

        f.write("FILES GENERATED:\n")
        f.write("-" * 16 + "\n")
        for root, dirs, files in os.walk(TEST_DIR):
            for file in files:
                relative_path = os.path.relpath(os.path.join(root, file), TEST_DIR)
                f.write(f"- {relative_path}\n")

    print(f"Comprehensive test report saved to {TEST_DIR}")
    return report


# =====================================================
# 4. MAIN TESTING INTERFACE
# =====================================================

def main():
    """Main testing interface"""
    print("OVARIAN CANCER DETECTION - MODEL TESTING")
    print("=" * 50)

    try:
        # Load all saved models
        models_dict = load_saved_models()

        print("\nAvailable testing options:")
        print("1. Test on holdout set (comprehensive evaluation)")
        print("2. Run demo test (sample images)")
        print("3. Test single image")
        print("4. Compare with training results")
        print("5. Generate test report")
        print("6. Run all tests")

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == '1':
            # Test on holdout set
            results = test_on_holdout_set(models_dict)

        elif choice == '2':
            # Run demo test
            demo_results = run_demo_test(models_dict)

        elif choice == '3':
            # Test single image
            image_path = input("Enter path to image: ").strip()
            if os.path.exists(image_path):
                result = test_single_image(image_path, models_dict)
            else:
                print("Image file not found!")

        elif choice == '4':
            # Compare results
            comparison = compare_with_training_results()

        elif choice == '5':
            # Generate test report
            report = create_test_report()

        elif choice == '6':
            # Run all tests
            print("Running comprehensive testing suite...")

            # Test on holdout set
            test_results = test_on_holdout_set(models_dict)

            # Run demo test
            demo_results = run_demo_test(models_dict)

            # Compare results
            comparison = compare_with_training_results()

            # Generate comprehensive report
            report = create_test_report()

            print("\n" + "=" * 50)
            print("ALL TESTS COMPLETED SUCCESSFULLY!")
            print("=" * 50)
            print(f"Results saved in: {TEST_DIR}")

        else:
            print("Invalid choice!")

    except Exception as e:
        print(f"Error during testing: {str(e)}")
        print("Make sure you have run the analysis pipeline first to generate the required model files.")


if __name__ == "__main__":
    main()