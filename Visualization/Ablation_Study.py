import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
import os
import numpy as np
from matplotlib import rcParams

# Create a DataFrame from Table 7 data
data = {
    "Model": [
        "Complete AttCNN (baseline)",
        "Without attention mechanism",
        "Without dropout layers",
        "Without first dropout (0.5)",
        "Without second dropout (0.3)",
        "With reduced hidden dimension (128)",
        "With increased hidden dimension (512)"
    ],
    "ACC": [0.9838, 0.5127, 0.9625, 0.5127, 0.9899, 0.5127, 0.9797],
    "AUC": [0.9964, 0.5127, 0.9736, 0.4955, 0.9996, 0.5038, 0.9987],
    "PRE": [0.9854, 0.0000, 0.9286, 0.0000, 0.9856, 0.0000, 0.9714],
    "SP": [0.9862, 1.0000, 0.9269, 1.0000, 0.9862, 1.0000, 0.9723],
    "SN": [0.9813, 0.0000, 1.0000, 0.0000, 0.9938, 0.0000, 0.9875],
    "F1": [0.9833, 0.0000, 0.9630, 0.0000, 0.9896, 0.0000, 0.9794],
    "MCC": [0.9676, 0.0000, 0.9277, 0.0000, 0.9798, 0.0000, 0.9596],
    "Learning_Rate": [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
    "Training_Time": [31.2424, 26.0270, 29.8449, 29.9635, 30.3521, 30.4024, 35.7141],
    "Testing_Time": [0.0066, 0.0037, 0.0054, 0.0053, 0.0064, 0.0065, 0.0071],
    "Final_Train_Loss": [0.4876, 0.6937, 0.6056, 0.6937, 0.3738, 0.6938, 0.1737],
    "Final_Val_Loss": [0.2491, 0.6929, 0.2230, 0.6928, 0.0291, 0.6929, 0.0519]
}

df = pd.DataFrame(data)

# Let's add short names for the models for better visualization
short_names = {
    "Complete AttCNN (baseline)": "Baseline",
    "Without attention mechanism": "No Attention",
    "Without dropout layers": "No Dropout",
    "Without first dropout (0.5)": "No Dropout1",
    "Without second dropout (0.3)": "No Dropout2",
    "With reduced hidden dimension (128)": "Hidden-128",
    "With increased hidden dimension (512)": "Hidden-512"
}

df['Short_Name'] = df['Model'].map(short_names)

# Create a 'Model_Type' column to group similar models
df['Model_Type'] = pd.Categorical(
    ["Baseline", "Attention", "Dropout", "Dropout", "Dropout", "Dimension", "Dimension"],
    categories=["Baseline", "Attention", "Dropout", "Dimension"]
)

# Reset matplotlib settings to default
plt.rcParams.update(plt.rcParamsDefault)

# Set Times New Roman font with fallback
plt.rcParams['font.family'] = ['Times New Roman', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'

# Set global plot style with large font sizes
plt.rcParams['font.size'] = 32
plt.rcParams['axes.labelsize'] = 36
plt.rcParams['axes.titlesize'] = 40
plt.rcParams['xtick.labelsize'] = 30
plt.rcParams['ytick.labelsize'] = 30
plt.rcParams['legend.fontsize'] = 22  # Reduced legend font size
plt.rcParams['figure.dpi'] = 1000
plt.rcParams['savefig.dpi'] = 1000
plt.rcParams['figure.facecolor'] = 'white'

# Enhanced color palette for model types
model_palette = {
    "Baseline": "#4C72B0",      # Blue
    "No Attention": "#C44E52",  # Red
    "No Dropout": "#55A868",    # Green
    "No Dropout1": "#64B5CD",   # Light Blue
    "No Dropout2": "#8172B3",   # Purple
    "Hidden-128": "#CCB974",    # Gold
    "Hidden-512": "#B47CC7"     # Pink
}

# Function to save figures in both PNG and PDF in a dedicated folder
def save_figure(fig, filename):
    output_folder = "experiment_output_figures/ablation"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Full paths for both formats
    png_path = os.path.join(output_folder, f"{filename}.png")
    pdf_path = os.path.join(output_folder, f"{filename}.pdf")
    
    # Save with tight layout and white background - both formats
    fig.savefig(png_path, dpi=1000, bbox_inches='tight', facecolor='white', format='png')
    fig.savefig(pdf_path, dpi=1000, bbox_inches='tight', facecolor='white', format='pdf')
    
    print(f"Saved: {png_path} and {pdf_path}")
    plt.close(fig)

# Function to generate the violin plot visualization - focusing on models that work
def generate_violin_plot():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # Filter to include only working models (those with non-zero F1 score)
    working_models = df[df['F1'] > 0]
    
    # Prepare data in long format for seaborn
    melted_df = pd.melt(working_models, id_vars=['Short_Name'], 
                        value_vars=metrics, 
                        var_name='Metric', 
                        value_name='Score')
    
    # Create a violin plot showing distribution of scores across metrics for each technique
    fig, ax = plt.subplots(figsize=(20, 14))
    
    # Create the violin plot without black points
    sns.violinplot(x='Short_Name', y='Score', data=melted_df, 
                  palette=[model_palette[model] for model in working_models['Short_Name']], 
                  inner='box', linewidth=2, ax=ax)
    
    # Customize the plot
    ax.set_title('Distribution of Performance Scores by Model Variant', 
                fontsize=44, pad=30)
    ax.set_xlabel('Model Variant', fontsize=40, labelpad=25)
    ax.set_ylabel('Score Distribution Across Metrics', fontsize=40, labelpad=25)
    
    # Set y-axis limits for better focus on the relevant range
    ax.set_ylim(0.875, 1.05)
    
    # Add grid lines for better readability
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_violin_plot")

# Function to generate the loss comparison plot
def generate_loss_comparison():
    # Create a grouped bar chart for Final Train Loss and Final Val Loss
    fig, ax = plt.subplots(figsize=(20, 12))
    
    # Set width of bars
    barWidth = 0.35
    
    # Sort models for better visualization
    sorted_df = df.sort_values(by=['Final_Val_Loss'], ascending=True)
    
    # Set position of bar on X axis
    r1 = np.arange(len(sorted_df['Short_Name']))
    r2 = [x + barWidth for x in r1]
    
    # Make the plot
    train_bars = ax.bar(r1, sorted_df['Final_Train_Loss'], width=barWidth, label='Final Train Loss', 
                        color=[model_palette[opt] for opt in sorted_df['Short_Name']], alpha=0.8)
    val_bars = ax.bar(r2, sorted_df['Final_Val_Loss'], width=barWidth, label='Final Val Loss', 
                      color=[model_palette[opt] for opt in sorted_df['Short_Name']], alpha=0.5)
    
    # Add labels and title
    ax.set_title('Final Training and Validation Loss by Model Variant', fontsize=44, pad=30)
    ax.set_xlabel('Model Variant', fontsize=40, labelpad=25)
    ax.set_ylabel('Loss', fontsize=40, labelpad=25)
    ax.set_xticks([r + barWidth/2 for r in range(len(sorted_df['Short_Name']))])
    ax.set_xticklabels(sorted_df['Short_Name'], rotation=45, ha='right')
    
    # Add legend outside the plot
    ax.legend(fontsize=22, loc='upper left', bbox_to_anchor=(1, 1))
    
    # Add grid lines
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add top padding to the plot
    max_loss = max(df['Final_Train_Loss'].max(), df['Final_Val_Loss'].max())
    ax.set_ylim(0, max_loss * 1.2)  # Add 20% padding to the top
    
    # Add overall padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_loss_comparison")

# Function to generate the timing comparison plot
def generate_timing_comparison():
    # Create a horizontal bar chart for training time
    fig, ax = plt.subplots(figsize=(20, 14))
    
    # Sort by training time
    sorted_df = df.sort_values(by='Training_Time', ascending=True)
    
    # Create horizontal bars for training time
    bars = ax.barh(sorted_df['Short_Name'], sorted_df['Training_Time'], 
                  color=[model_palette[model] for model in sorted_df['Short_Name']], 
                  height=0.6)
    
    # Add small annotations for testing time (without showing the training time values)
    for i, model in enumerate(sorted_df['Short_Name']):
        test_time = sorted_df[sorted_df['Short_Name'] == model]['Testing_Time'].values[0]
        ax.text(3, i, f'Test: {test_time:.4f}s', ha='left', va='center', 
                fontsize=22, color='white')
    
    # Set title and labels
    ax.set_title('Training and Testing Time by Model Variant', fontsize=40, pad=30)
    ax.set_xlabel('Training Time (seconds)', fontsize=36, labelpad=25)
    ax.set_ylabel('Model Variant', fontsize=36, labelpad=25)
    
    # Add padding to the left and right of the plot
    max_time = sorted_df['Training_Time'].max()
    ax.set_xlim(0, max_time * 1.2)  # Add 20% padding to the right
    
    # Add grid lines
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_timing_comparison")

# Function to generate a performance comparison chart
def generate_performance_comparison():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # For this particular visualization, filter out models with zero performance
    working_models = df[df['F1'] > 0]
    
    # Get the data in a format suitable for a grouped bar chart
    melted_df = pd.melt(working_models, id_vars=['Short_Name'], 
                    value_vars=metrics, 
                    var_name='Metric', 
                    value_name='Score')
    
    # Create a grouped bar chart
    fig, ax = plt.subplots(figsize=(20, 14))
    
    # Use seaborn to create a grouped bar chart
    sns.barplot(x='Metric', y='Score', hue='Short_Name', 
                data=melted_df, 
                palette=[model_palette[model] for model in working_models['Short_Name']], 
                ax=ax, edgecolor='none')
    
    # Customize the plot
    ax.set_title('Comparison of Model Variants across Metrics', fontsize=44, pad=30)
    ax.set_xlabel('Evaluation Metric', fontsize=40, labelpad=25)
    ax.set_ylabel('Score', fontsize=40, labelpad=25)
    ax.set_ylim(0.9, 1.0)  # Set y-axis to focus on the relevant range for working models
    
    # Create a smaller legend and place it outside the plot
    ax.legend(title='Model Variant', title_fontsize=24, fontsize=22, 
              bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add grid lines for better readability
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_performance_comparison_grouped_bar")

# Function to generate a radar chart for working models
def generate_radar_chart():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # Filter to include only working models (those with non-zero F1 score)
    working_models = df[df['F1'] > 0]
    
    # Prepare the data
    categories = metrics
    N = len(categories)
    
    # Compute the angle for each metric
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    # Create the figure
    fig, ax = plt.subplots(figsize=(16, 16), subplot_kw=dict(polar=True))
    
    # Add lines for each model variant
    for i, idx in enumerate(working_models.index):
        model = working_models.loc[idx]
        values = model[metrics].values.tolist()
        values += values[:1]  # Close the loop
        
        # Plot the line
        ax.plot(angles, values, linewidth=4, label=model['Short_Name'], 
                color=model_palette[model['Short_Name']])
        ax.fill(angles, values, alpha=0.1, color=model_palette[model['Short_Name']])
    
    # Fix axis to go from 0.9 to 1.0 for working models
    ax.set_ylim(0.9, 1.0)
    
    # Set category labels
    plt.xticks(angles[:-1], categories, fontsize=36)
    
    # Add legend outside the plot with smaller font size
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=22)
    
    # Add title
    plt.title('Model Variants Comparison (Radar Chart)', 
              fontsize=44, pad=40, y=1.08)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_radar_chart")

def generate_heatmap():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # Select only the performance metrics for the heatmap
    heatmap_df = df[['Short_Name'] + metrics].set_index('Short_Name')
    
    # Create the heatmap
    fig, ax = plt.subplots(figsize=(20, 14))
    
    # Use seaborn to create the heatmap
    heatmap = sns.heatmap(heatmap_df, annot=True, fmt=".4f", cmap="YlGnBu", 
                          linewidths=0.5, linecolor='white', annot_kws={'size': 26})
    
    # Set colorbar label size
    cbar = heatmap.collections[0].colorbar
    cbar.set_label('Score', size=34)
    cbar.ax.tick_params(labelsize=28)
    
    # Set title and labels
    ax.set_title('Model Variants Performance Heatmap', 
                 fontsize=44, pad=30)
    ax.set_xlabel('Evaluation Metrics', fontsize=40, labelpad=25)
    ax.set_ylabel('Model Variant', fontsize=40, labelpad=25)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_heatmap")

def generate_individual_metric_charts():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(16, 12))
        
        # Sort data by metric value in descending order
        sorted_df = df.sort_values(by=metric, ascending=False)
        
        # Create a bar chart
        bars = ax.bar(sorted_df['Short_Name'], sorted_df[metric], 
                     color=[model_palette[model] for model in sorted_df['Short_Name']], width=0.6)
        
        # Set title and labels
        ax.set_title(f'{metric} Scores by Model Variant', 
                    fontsize=40, pad=30)
        ax.set_xlabel('Model Variant', fontsize=36, labelpad=25)
        ax.set_ylabel(f'{metric} Score', fontsize=36, labelpad=25)
        
        # Set x-tick labels with rotation for better readability
        plt.xticks(rotation=45, ha='right')
        
        # Set y-axis limits - handle special case for metrics with zero values
        min_val = sorted_df[metric].min()
        if min_val > 0:
            ax.set_ylim(min(0.9, min_val - 0.05), 1.01)
        else:
            ax.set_ylim(-0.05, 1.01)  # Some scores are zero
        
        # Add grid lines for the y-axis
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add padding to the plot margins
        plt.tight_layout(pad=3.0)
        
        # Save the figure
        save_figure(fig, f"ablation_{metric}_comparison")

def generate_working_vs_nonworking():
    # Create categories for working vs non-working models
    df['Working'] = df['F1'] > 0
    working_label = {True: 'Working Models', False: 'Failed Models'}
    df['Working_Label'] = df['Working'].map(working_label)
    
    # Calculate average performance for working models
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # Create a summary dataframe
    summary = []
    for is_working in [True, False]:
        subset = df[df['Working'] == is_working]
        if not subset.empty:
            for metric in metrics:
                avg_val = subset[metric].mean()
                summary.append({
                    'Working': working_label[is_working],
                    'Metric': metric,
                    'Value': avg_val
                })
    
    summary_df = pd.DataFrame(summary)
    
    # Create a grouped bar chart
    fig, ax = plt.subplots(figsize=(18, 12))
    
    # Use seaborn to create the grouped bar chart
    sns.barplot(x='Metric', y='Value', hue='Working', data=summary_df, 
                palette={'Working Models': '#55A868', 'Failed Models': '#C44E52'}, 
                ax=ax)
    
    # Customize the plot
    ax.set_title('Performance Comparison: Working vs Failed Models', 
                fontsize=44, pad=30)
    ax.set_xlabel('Evaluation Metric', fontsize=40, labelpad=25)
    ax.set_ylabel('Average Score', fontsize=40, labelpad=25)
    
    # Create a smaller legend placed outside the plot
    ax.legend(fontsize=22, loc='upper left', bbox_to_anchor=(1, 1))
    
    # Add grid lines for better readability
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add padding to the plot margins
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "ablation_working_vs_failed_comparison")

# Execute all the visualization functions
generate_violin_plot()
generate_loss_comparison()
generate_timing_comparison()
generate_performance_comparison()
generate_radar_chart()
generate_heatmap()
generate_individual_metric_charts()
generate_working_vs_nonworking()

print("All ablation study visualizations have been generated!")
print(f"Files are saved in the 'experiment_output_figures/ablation' folder")