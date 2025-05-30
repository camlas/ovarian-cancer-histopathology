import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Create a DataFrame from Table 5 data
data = {
    "Feature_Count": [200, 300, 500, 700, 900],
    "ACC": [0.9605, 0.9848, 0.9909, 0.9889, 0.9777],
    "AUC": [0.9970, 0.9982, 0.9985, 0.9955, 0.9987],
    "PRE": [0.9933, 0.9957, 0.9917, 0.9876, 0.9873],
    "SP": [0.9252, 0.9730, 0.9896, 0.9896, 0.9667],
    "SN": [0.9941, 0.9960, 0.9921, 0.9881, 0.9881],
    "F1": [0.9580, 0.9842, 0.9906, 0.9886, 0.9769],
    "MCC": [0.9229, 0.9698, 0.9818, 0.9777, 0.9556]
}

df = pd.DataFrame(data)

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
plt.rcParams['legend.fontsize'] = 28
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['figure.autolayout'] = True  # Enable auto layout

# Color palette for Feature Count
colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#FF7F0E']
feature_count_palette = dict(zip([200, 300, 500, 700, 900], colors))

# Metric palette
metric_palettes = {
    'ACC': 'viridis',
    'AUC': 'plasma',
    'PRE': 'magma',
    'SP': 'cividis',
    'SN': 'rocket',
    'F1': 'mako',
    'MCC': 'flare'
}

# Function to save figures in both PNG and PDF in a dedicated folder
def save_figure(fig, filename):
    # Create the output folder if it doesn't exist
    output_folder = "experiment_output_figures/feature_count"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Full paths for both formats
    png_path = os.path.join(output_folder, f"{filename}.png")
    pdf_path = os.path.join(output_folder, f"{filename}.pdf")
    
    # Save with tight layout and white background - both formats
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', format='png')
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    
    print(f"Saved: {png_path} and {pdf_path}")
    plt.close(fig)

# Function to generate the violin plot visualization
def generate_violin_plot():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # Prepare data in long format for seaborn
    melted_df = pd.melt(df, id_vars=['Feature_Count'], 
                        value_vars=metrics, 
                        var_name='Metric', 
                        value_name='Score')
    
    # Create a violin plot showing distribution of scores across metrics for each feature count
    fig, ax = plt.subplots(figsize=(24, 16))  # Increased figure size
    
    # Fix for newer seaborn versions - explicitly add hue parameter
    sns.violinplot(x='Feature_Count', y='Score', hue='Feature_Count', data=melted_df, 
                  palette=colors, inner='box', linewidth=2, ax=ax, legend=False)
    
    # Customize the plot
    ax.set_title('Distribution of Performance Scores by Feature Count', 
                fontsize=44, pad=40)  # Increased padding
    ax.set_xlabel('Feature Count', fontsize=40, labelpad=30)
    ax.set_ylabel('Score Distribution Across Metrics', fontsize=40, labelpad=30)
    
    # Set y-axis limits as requested (0.8 to 1.1)
    ax.set_ylim(0.85, 1.05)
    
    # Add grid lines for better readability
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Adjust layout to prevent overlap
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_violin_plot")

# Function to generate visualizations
def generate_feature_count_visualizations():
    metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
    
    # 1. Line chart showing trends across feature counts for each metric
    fig, ax = plt.subplots(figsize=(24, 16))  # Increased figure size
    
    for metric in metrics:
        ax.plot(df['Feature_Count'], df[metric], marker='o', linewidth=3, 
               markersize=12, label=metric)
    
    # Customize the plot
    ax.set_title('Performance Metrics Trends Across Feature Counts', 
                fontsize=44, pad=40)
    ax.set_xlabel('Feature Count', fontsize=40, labelpad=30)
    ax.set_ylabel('Score', fontsize=40, labelpad=30)
    
    # Set y-axis limits for better focus on the relevant range
    ax.set_ylim(0.92, 1.0)
    
    # Add grid lines for better readability
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add legend with better positioning and padding
    ax.legend(title='Metrics', title_fontsize=36, fontsize=34, 
             bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=1.0)
    
    # Ensure x-axis shows all feature counts
    ax.set_xticks(df['Feature_Count'])
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_metrics_trends")
    
    # 2. Bar chart comparing all feature counts across metrics
    # Get the data in a format suitable for a grouped bar chart
    melted_df = pd.melt(df, id_vars=['Feature_Count'], 
                        value_vars=metrics, 
                        var_name='Metric', 
                        value_name='Score')
    
    # Create a grouped bar chart
    fig, ax = plt.subplots(figsize=(24, 16))  # Increased figure size
    
    # Use seaborn to create a grouped bar chart with explicit hue
    sns.barplot(x='Metric', y='Score', hue='Feature_Count', 
                data=melted_df, palette=colors, 
                ax=ax, edgecolor='none')
    
    # Customize the plot
    ax.set_title('Comparison of Feature Counts across Metrics', 
                fontsize=44, pad=40)
                
    # Add padding to prevent text overlap
    ax.set_xlabel('Evaluation Metric', fontsize=40, labelpad=30)
    ax.set_ylabel('Score', fontsize=40, labelpad=30)
    ax.set_ylim(0.92, 1.0)  # Set y-axis to focus on the relevant range
    
    # Create a more prominent legend with padding
    ax.legend(title='Feature Count', title_fontsize=36, fontsize=34, 
             bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=1.0)
    
    # Add grid lines for better readability
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_comparison_grouped_bar")
    
    # 3. Radar/Spider Chart for each Feature Count
    # Prepare the data
    categories = metrics
    N = len(categories)
    
    # Compute the angle for each metric
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    # Create the figure
    fig, ax = plt.subplots(figsize=(20, 20), subplot_kw=dict(polar=True))  # Increased figure size
    
    # Add lines for each feature count
    for i, count in enumerate(df['Feature_Count']):
        values = df.loc[i, metrics].values.tolist()
        values += values[:1]  # Close the loop
        
        # Plot the line
        ax.plot(angles, values, linewidth=4, label=str(count), 
                color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])
    
    # Fix axis to go from 0.92 to 1.0
    ax.set_ylim(0.92, 1.0)
    
    # Set category labels with padding
    plt.xticks(angles[:-1], categories, fontsize=36, ha='center', va='center')
    
    # Add legend with padding
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=34, 
              title='Feature Count', title_fontsize=36, borderaxespad=1.0)
    
    # Add title with padding
    plt.title('Feature Count Comparison (Radar Chart)', 
              fontsize=44, pad=50, y=1.08)  # Increased padding
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_radar_chart")
    
    # 4. Heatmap showing all scores
    # Create a pivot table for the heatmap
    pivot_df = df.set_index('Feature_Count')
    
    # Create the heatmap
    fig, ax = plt.subplots(figsize=(22, 14))  # Increased figure size
    
    # Use seaborn to create the heatmap
    heatmap = sns.heatmap(pivot_df, annot=True, fmt=".4f", cmap="YlGnBu", 
                          linewidths=0.5, linecolor='white', annot_kws={'size': 28})
    
    # Set colorbar label size
    cbar = heatmap.collections[0].colorbar
    cbar.set_label('Score', size=34)
    cbar.ax.tick_params(labelsize=28)
    
    # Set title and labels with padding
    ax.set_title('Feature Count Performance Heatmap', 
                 fontsize=40, pad=40)
    ax.set_xlabel('Evaluation Metrics', fontsize=36, labelpad=30)
    ax.set_ylabel('Feature Count', fontsize=36, labelpad=30)
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_heatmap")
    
    # 5. Individual line charts for each metric comparing the feature counts
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(18, 12))  # Increased figure size
        
        # Plot the trend line
        ax.plot(df['Feature_Count'], df[metric], marker='o', linewidth=3, 
               markersize=12, color='#4C72B0')
        
        # Add data labels with padding
        for i, count in enumerate(df['Feature_Count']):
            ax.text(count, df[metric].iloc[i] + 0.002, 
                   f'{df[metric].iloc[i]:.4f}', ha='center', va='bottom', 
                   fontsize=28, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))
        
        # Highlight the best performance
        best_idx = df[metric].idxmax()
        best_count = df['Feature_Count'].iloc[best_idx]
        best_value = df[metric].iloc[best_idx]
        
        ax.scatter(best_count, best_value, s=300, color='red', 
                  edgecolor='black', zorder=10, label=f'Best: {best_count} ({best_value:.4f})')
        
        # Set title and labels with padding
        ax.set_title(f'{metric} Scores by Feature Count', 
                    fontsize=40, pad=40)
        ax.set_xlabel('Feature Count', fontsize=36, labelpad=30)
        ax.set_ylabel(f'{metric} Score', fontsize=36, labelpad=30)
        
        # Set x-axis ticks to show all feature counts
        ax.set_xticks(df['Feature_Count'])
        
        # Set y-axis limits for better focus on the differences
        y_min = max(df[metric].min() - 0.01, 0.92)
        ax.set_ylim(y_min, 1.005)
        
        # Add grid lines
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Add legend with padding
        ax.legend(fontsize=28, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=1.0)
        
        # Adjust layout
        plt.tight_layout(pad=3.0)
        
        # Save the figure
        save_figure(fig, f"feature_count_{metric}_trend")
    
    # 6. Create a summary bar chart showing the average performance
    # Calculate average performance across all metrics
    df['Average'] = df[metrics].mean(axis=1)
    
    # Create a bar chart for average performance
    fig, ax = plt.subplots(figsize=(20, 12))  # Increased figure size
    
    # Sort by feature count
    sorted_df = df.sort_values(by='Feature_Count')
    
    # Create bars
    bars = ax.bar(sorted_df['Feature_Count'].astype(str), sorted_df['Average'], 
                 color=[colors[i % len(colors)] for i in range(len(sorted_df))], 
                 width=0.6)
    
    # Add data labels on top of bars with padding
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
               f'{height:.4f}', ha='center', va='bottom', fontsize=28,
               bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))
    
    # Set title and labels with padding
    ax.set_title('Average Performance by Feature Count', 
                fontsize=40, pad=40)
    ax.set_xlabel('Feature Count', fontsize=36, labelpad=30)
    ax.set_ylabel('Average Score Across All Metrics', fontsize=36, labelpad=30)
    
    # Set y-axis limits
    ax.set_ylim(0.95, 0.99)
    
    # Add grid lines
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save the figure
    save_figure(fig, "feature_count_average_performance")
    
    # 7. Find the best performing feature count for each metric
    best_counts = {}
    for metric in metrics:
        best_idx = df[metric].idxmax()
        best_counts[metric] = {
            'Best Feature Count': df['Feature_Count'].iloc[best_idx],
            'Best Score': df[metric].iloc[best_idx]
        }
    
    # Create and display a summary table of best feature counts
    best_df = pd.DataFrame.from_dict(best_counts, orient='index')
    print("\nBest Feature Count for Each Metric:")
    print(best_df)
    
    # Save the best feature counts to a CSV file
    best_output_folder = "experiment_output_figures/feature_count"
    if not os.path.exists(best_output_folder):
        os.makedirs(best_output_folder)
    best_df.to_csv(os.path.join(best_output_folder, "best_feature_counts.csv"))
    print(f"Best feature counts saved to {os.path.join(best_output_folder, 'best_feature_counts.csv')}")

# Execute the visualization functions
print("Generating visualizations for ResNet50 + SHAP feature count analysis...")

# Generate the violin plot
generate_violin_plot()

# Generate all visualizations
generate_feature_count_visualizations()

print("All visualizations have been generated!")
print("Files are saved in the 'experiment_output_figures/feature_count' folder")