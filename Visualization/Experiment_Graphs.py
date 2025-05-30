import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import matplotlib as mpl
from matplotlib import rcParams
import os

# Load your data into a pandas DataFrame
data = {
    "Feature Extractor": ["ResNet50", "ResNet50", "ResNet50", "ResNet50", "ResNet50",
                          "VGG16", "VGG16", "VGG16", "VGG16", "VGG16",
                          "Xception", "Xception", "Xception", "Xception", "Xception"],
    "Classifier": ["DT", "RF", "XGBoost", "AdaBoost", "AttCNN",
                   "DT", "RF", "XGBoost", "AdaBoost", "AttCNN",
                   "DT", "RF", "XGBoost", "AdaBoost", "AttCNN"],
    "ACC": [0.8176, 0.9686, 0.9777, 0.9737, 0.9878,
            0.8105, 0.9108, 0.9534, 0.9443, 0.9848,
            0.6798, 0.9220, 0.9240, 0.9402, 0.9676],
    "AUC": [0.8165, 0.9956, 0.9976, 0.9972, 0.9995,
            0.8099, 0.9841, 0.9945, 0.9934, 0.9973,
            0.6766, 0.9823, 0.9829, 0.9860, 0.9815],
    "PRE": [0.8413, 0.9500, 0.9655, 0.9541, 0.9835,
            0.8196, 0.9645, 0.9780, 0.9863, 0.9916,
            0.7273, 0.9430, 0.9319, 0.9360, 0.9610],
    "SP": [0.7713, 0.9875, 0.9896, 0.9938, 0.9917,
           0.7838, 0.8482, 0.9252, 0.8981, 0.9771,
           0.5489, 0.8940, 0.9106, 0.9418, 0.9730],
    "SN": [0.8617, 0.9506, 0.9664, 0.9545, 0.9842,
           0.8360, 0.9704, 0.9802, 0.9881, 0.9921,
           0.8043, 0.9486, 0.9368, 0.9387, 0.9625],
    "F1": [0.8048, 0.9684, 0.9774, 0.9735, 0.9876,
           0.8013, 0.9027, 0.9509, 0.9402, 0.9843,
           0.6256, 0.9178, 0.9211, 0.9389, 0.9669],
    "MCC": [0.6364, 0.9379, 0.9557, 0.9481, 0.9757,
            0.6210, 0.8268, 0.9079, 0.8916, 0.9697,
            0.3661, 0.8448, 0.8481, 0.8804, 0.9352]
}

df = pd.DataFrame(data)

# Print available fonts for debugging
print("Available fonts:")
fonts = sorted([f.name for f in fm.fontManager.ttflist])
if 'Times New Roman' in fonts:
    print("Times New Roman is available!")
else:
    print("Times New Roman is not in the available fonts list.")
    # Try to find similar font names
    times_fonts = [f for f in fonts if 'time' in f.lower() or 'roman' in f.lower()]
    print(f"Similar fonts found: {times_fonts}")

# Reset matplotlib settings to default
mpl.rcParams.update(mpl.rcParamsDefault)

# Method 1: Try different font setting approaches
# Try explicit family-level approach with a fallback list
plt.rcParams['font.family'] = ['Times New Roman', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'  # Mathematical font that matches Times New Roman

# Seaborn should respect matplotlib's rcParams
sns.set_style("whitegrid", {'font.family': ['Times New Roman', 'serif']})

# Set global plot style with Times New Roman and much larger font sizes
plt.rcParams['font.size'] = 32  # Substantially increased base font size
plt.rcParams['axes.labelsize'] = 36  # Larger axis labels
plt.rcParams['axes.titlesize'] = 40  # Larger title 
plt.rcParams['xtick.labelsize'] = 30  # Larger tick labels
plt.rcParams['ytick.labelsize'] = 30  # Larger tick labels
plt.rcParams['legend.fontsize'] = 28  # Larger legend
plt.rcParams['figure.dpi'] = 1000  # Lower for testing
plt.rcParams['savefig.dpi'] = 1000  # Lower for testing
plt.rcParams['figure.facecolor'] = 'white'

# Enhanced color palettes
metric_palettes = {
    'ACC': 'viridis',
    'AUC': 'plasma',
    'PRE': 'magma',
    'SP': 'cividis',
    'SN': 'rocket',
    'F1': 'mako',
    'MCC': 'flare'
}

classifier_palette = {
    'DT': '#4E79A7',  # Muted blue
    'RF': '#F28E2B',  # Orange
    'XGBoost': '#E15759',  # Red
    'AdaBoost': '#76B7B2',  # Teal
    'AttCNN': '#59A14F'  # Green
}

# Function to save figures in both PNG and PDF in a dedicated folder
def save_figure(fig, filename):
    # Create the output folder if it doesn't exist
    output_folder = "experiment_output_figures/model_comparison"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Full paths for both formats
    png_path = os.path.join(output_folder, f"{filename}.png")
    pdf_path = os.path.join(output_folder, f"{filename}.pdf")
    
    # Add title with font information for verification
    plt.figtext(0.5, 0.01, "Using Times New Roman Font", ha="center", fontsize=12)
    
    # Save with tight layout and white background - both formats
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', format='png')
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    
    print(f"Saved: {png_path} and {pdf_path}")
    plt.close(fig)

# Test plot to verify font settings
def test_font_plot():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title('Font Test Plot')
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.text(0.5, 0.5, 'This should be in Times New Roman', 
            horizontalalignment='center', verticalalignment='center',
            transform=ax.transAxes, fontsize=16)
    save_figure(fig, "font_test_plot")
    
    # Also print font properties for debugging
    print(f"Current font family: {plt.rcParams['font.family']}")
    
# Run the test plot first
test_font_plot()

# Now run one of each plot type to check if they have the correct font

# 1. Generate a test bar plot
metric = 'ACC'
fig, ax = plt.subplots(figsize=(18, 12))
sns.barplot(data=df, x="Feature Extractor", y=metric, hue="Classifier", 
            palette=classifier_palette, ax=ax, edgecolor='none')
ax.set_title(f"{metric} Comparison by Feature Extractor and Classifier", pad=30)
ax.set_xlabel("Feature Extractor", labelpad=25)
ax.set_ylabel(metric, labelpad=25)
ax.legend(title="Classifier", title_fontsize=32, fontsize=28, bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
save_figure(fig, f"{metric}_comparison_test")

# 2. Generate a test heatmap
pivot_df = df.pivot(index='Feature Extractor', columns='Classifier', values=metric)
fig, ax = plt.subplots(figsize=(16, 12))
heatmap = sns.heatmap(pivot_df, annot=True, fmt=".3f", cmap=metric_palettes[metric], 
            cbar_kws={'label': metric}, ax=ax, 
            linewidths=0.5, linecolor='white',             annot_kws={'size': 26})

# Set colorbar label size separately
cbar = heatmap.collections[0].colorbar
cbar.set_label(metric, size=20)
cbar.ax.tick_params(labelsize=18)

ax.set_title(f"{metric} Scores Heatmap", pad=30, fontsize=26)
ax.set_xlabel("Classifier", fontsize=24, labelpad=25)
ax.set_ylabel("Feature Extractor", fontsize=24, labelpad=25)
plt.tight_layout()
save_figure(fig, f"{metric}_heatmap_test")

# 3. Generate a test violin plot
fig, ax = plt.subplots(figsize=(18, 12))
sns.violinplot(data=df, x="Feature Extractor", y=metric, hue="Feature Extractor",
              palette=metric_palettes[metric], ax=ax, legend=False)
ax.set_title(f"{metric} Distribution by Feature Extractor", fontsize=40, pad=30)
ax.set_xlabel("Feature Extractor", fontsize=36, labelpad=25)
ax.set_ylabel(metric, fontsize=36, labelpad=25)
save_figure(fig, f"violin_plot_{metric}_test")

# Function to generate all plots
def generate_all_plots():
    # All metrics
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # 1. Generate individual metric comparison plots
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(18, 12))
        sns.barplot(data=df, x="Feature Extractor", y=metric, hue="Classifier", 
                    palette=classifier_palette, ax=ax, edgecolor='none')
        ax.set_title(f"{metric} Comparison by Feature Extractor and Classifier", pad=30)
        ax.set_xlabel("Feature Extractor", labelpad=25)
        ax.set_ylabel(metric, labelpad=25)
        ax.legend(title="Classifier", title_fontsize=32, fontsize=28, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        save_figure(fig, f"{metric}_comparison")
    
    # 2. Heatmaps for all metrics
    for metric in metrics:
        pivot_df = df.pivot(index='Feature Extractor', columns='Classifier', values=metric)
        fig, ax = plt.subplots(figsize=(16, 12))
        
        heatmap = sns.heatmap(pivot_df, annot=True, fmt=".3f", cmap=metric_palettes[metric], 
                    cbar_kws={'label': metric}, ax=ax, 
                    linewidths=0.5, linecolor='white',         annot_kws={'size': 26})
        
        cbar = heatmap.collections[0].colorbar
        cbar.set_label(metric, size=34)
        cbar.ax.tick_params(labelsize=28)
        
        ax.set_title(f"{metric} Scores Heatmap", pad=30, fontsize=40)
        ax.set_xlabel("Classifier", fontsize=36, labelpad=25)
        ax.set_ylabel("Feature Extractor", fontsize=36, labelpad=25)
        plt.tight_layout()
        save_figure(fig, f"{metric}_heatmap")
    
    # 3. Violin plots
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(18, 12))
        sns.violinplot(data=df, x="Feature Extractor", y=metric, hue="Feature Extractor",
                      palette=metric_palettes[metric], ax=ax, legend=False)
        ax.set_title(f"{metric} Distribution by Feature Extractor", fontsize=40, pad=30)
        ax.set_xlabel("Feature Extractor", fontsize=36, labelpad=25)
        ax.set_ylabel(metric, fontsize=36, labelpad=25)
        save_figure(fig, f"violin_plot_{metric}")
    
    # 4. Combined evaluation metrics plot
    melted_df = pd.melt(df, id_vars=['Feature Extractor', 'Classifier'], 
                        value_vars=metrics, var_name='Metric', value_name='Score')
    
    mean_scores = melted_df.groupby(['Classifier', 'Metric'])['Score'].mean().reset_index()
    
    fig, ax = plt.subplots(figsize=(24, 14))
    sns.barplot(data=mean_scores, x='Metric', y='Score', hue='Classifier',
               palette=classifier_palette, edgecolor='none', ax=ax)
    
    ax.set_title('Combined Evaluation Metrics by Classifier', fontsize=44, pad=35)
    ax.set_xlabel('Evaluation Metric', fontsize=40, labelpad=25)
    ax.set_ylabel('Average Score', fontsize=40, labelpad=25)
    ax.legend(title='Classifier', title_fontsize=36, fontsize=34, 
              bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.xticks(ha='right')
    plt.tight_layout()
    save_figure(fig, "combined_metrics_by_classifier")

generate_all_plots()

print("All plots have been generated with Times New Roman font in both PNG and PDF formats!")
print(f"Files are saved in the '{os.path.abspath('output_figures')}' folder")