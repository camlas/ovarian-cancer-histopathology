import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
import os
import numpy as np
from matplotlib import rcParams
import gc  # For garbage collection

# Create a DataFrame from the epochs data
data = {
    "Epochs": [100, 200, 300, 400, 500],
    "ACC": [0.9650, 0.9909, 0.9870, 0.9780, 0.9805],
    "AUC": [0.9940, 0.9985, 0.9978, 0.9965, 0.9950],
    "PRE": [0.9700, 0.9917, 0.9850, 0.9820, 0.9775],
    "SP": [0.9550, 0.9896, 0.9900, 0.9700, 0.9850],
    "SN": [0.9750, 0.9921, 0.9840, 0.9870, 0.9760],
    "F1": [0.9625, 0.9906, 0.9865, 0.9790, 0.9765],
    "MCC": [0.9300, 0.9818, 0.9740, 0.9560, 0.9610]
}

df = pd.DataFrame(data)

# Reset matplotlib settings to default
plt.rcParams.update(plt.rcParamsDefault)

# Set Times New Roman font with fallback
plt.rcParams['font.family'] = ['Times New Roman', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 24
plt.rcParams['axes.labelsize'] = 28
plt.rcParams['axes.titlesize'] = 32
plt.rcParams['xtick.labelsize'] = 22
plt.rcParams['ytick.labelsize'] = 22
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['figure.dpi'] = 1000
plt.rcParams['savefig.dpi'] = 1000
plt.rcParams['figure.facecolor'] = 'white'

# Enhanced color palette for different epochs
epochs_palette = {
    100: '#1f77b4',  # Blue
    200: '#ff7f0e',  # Orange
    300: '#2ca02c',  # Green
    400: '#d62728',  # Red
    500: '#9467bd'  # Purple
}

# Metric colors for line plots
metric_colors = {
    'ACC': '#4C72B0',
    'AUC': '#55A868',
    'PRE': '#C44E52',
    'SP': '#8172B3',
    'SN': '#CCB974',
    'F1': '#64B5CD',
    'MCC': '#C44E52'
}


# Function to save figures in both PNG and PDF in a dedicated folder
def save_figure(fig, filename):
    # Create the output folder if it doesn't exist
    output_folder = "experiment_output_figures/epochs_analysis"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Full paths for both formats
    png_path = os.path.join(output_folder, f"{filename}.png")
    pdf_path = os.path.join(output_folder, f"{filename}.pdf")

    # Save with tight layout and white background
    try:
        fig.savefig(png_path, dpi=1000, bbox_inches='tight', facecolor='white', format='png')
        fig.savefig(pdf_path, dpi=1000, bbox_inches='tight', facecolor='white', format='pdf')
        print(f"Saved: {png_path} and {pdf_path}")
    except Exception as e:
        print(f"Error saving {filename}: {e}")
    finally:
        plt.close(fig)
        gc.collect()


# Function to generate line plot showing metric trends across epochs
def generate_metrics_trend_plot():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        fig, ax = plt.subplots(figsize=(16, 10))

        # Plot each metric as a line
        for metric in metrics:
            ax.plot(df['Epochs'], df[metric], marker='o', linewidth=3,
                    markersize=8, label=metric, color=metric_colors[metric])

        # Customize the plot
        ax.set_title('Performance Metrics Trends Across Training Epochs',
                     fontsize=32, pad=20)
        ax.set_xlabel('Training Epochs', fontsize=28, labelpad=15)
        ax.set_ylabel('Performance Score', fontsize=28, labelpad=15)

        # Set axis limits
        ax.set_ylim(0.92, 1.0)
        ax.set_xlim(75, 525)

        # Add grid
        ax.grid(True, alpha=0.3, linestyle='--')

        # Position legend
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=18)

        # Add annotations for best performance (200 epochs)
        best_epoch = 200
        for metric in metrics:
            best_value = df[df['Epochs'] == best_epoch][metric].values[0]
            ax.annotate(f'{best_value:.4f}',
                        xy=(best_epoch, best_value),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=12, alpha=0.7,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

        plt.tight_layout(rect=[0, 0, 0.85, 1], pad=2.0)
        save_figure(fig, "epochs_metrics_trend")

    except Exception as e:
        print(f"Error generating metrics trend plot: {e}")


# Function to generate grouped bar chart for all metrics
def generate_grouped_bar_chart():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        # Prepare data in long format
        melted_df = pd.melt(df, id_vars=['Epochs'],
                            value_vars=metrics,
                            var_name='Metric',
                            value_name='Score')

        fig, ax = plt.subplots(figsize=(18, 10))

        # Create grouped bar chart
        sns.barplot(x='Metric', y='Score', hue='Epochs',
                    data=melted_df, palette=epochs_palette, ax=ax)

        # Customize the plot
        ax.set_title('Performance Comparison Across Different Training Epochs',
                     fontsize=32, pad=20)
        ax.set_xlabel('Evaluation Metrics', fontsize=28, labelpad=15)
        ax.set_ylabel('Performance Score', fontsize=28, labelpad=15)
        ax.set_ylim(0.92, 1.0)

        # Position legend
        ax.legend(title='Training Epochs', title_fontsize=20, fontsize=18,
                  bbox_to_anchor=(1.02, 1), loc='upper left')

        # Add grid
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout(rect=[0, 0, 0.85, 1], pad=2.0)
        save_figure(fig, "epochs_grouped_bar_comparison")

    except Exception as e:
        print(f"Error generating grouped bar chart: {e}")


# Function to generate heatmap
def generate_heatmap():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
        heatmap_df = df[['Epochs'] + metrics].set_index('Epochs')

        fig, ax = plt.subplots(figsize=(14, 8))

        # Create heatmap
        heatmap = sns.heatmap(heatmap_df, annot=True, fmt=".4f", cmap="RdYlGn",
                              linewidths=0.5, linecolor='white', annot_kws={'size': 18},
                              vmin=0.92, vmax=1.0)

        # Customize colorbar
        cbar = heatmap.collections[0].colorbar
        cbar.set_label('Performance Score', size=24)
        cbar.ax.tick_params(labelsize=20)

        # Set title and labels
        ax.set_title('Training Epochs Performance Heatmap',
                     fontsize=32, pad=20)
        ax.set_xlabel('Evaluation Metrics', fontsize=28, labelpad=15)
        ax.set_ylabel('Training Epochs', fontsize=28, labelpad=15)

        plt.tight_layout(pad=2.0)
        save_figure(fig, "epochs_performance_heatmap")

    except Exception as e:
        print(f"Error generating heatmap: {e}")


# Function to generate radar chart
def generate_radar_chart():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']
        N = len(metrics)

        # Compute angles for each metric
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Close the loop

        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))

        # Plot each epoch configuration
        for i, epochs in enumerate(df['Epochs']):
            values = df.loc[i, metrics].values.tolist()
            values += values[:1]  # Close the loop

            ax.plot(angles, values, linewidth=3, label=f'{epochs} Epochs',
                    color=epochs_palette[epochs], marker='o', markersize=6)
            ax.fill(angles, values, alpha=0.1, color=epochs_palette[epochs])

        # Set limits and labels
        ax.set_ylim(0.92, 1.0)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=20)

        # Add title and legend
        plt.title('Training Epochs Comparison (Radar Chart)',
                  fontsize=32, pad=40, y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=18)

        plt.tight_layout(pad=2.0)
        save_figure(fig, "epochs_radar_chart")

    except Exception as e:
        print(f"Error generating radar chart: {e}")


# Function to generate individual metric comparison charts
def generate_individual_metric_charts():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        for metric in metrics:
            fig, ax = plt.subplots(figsize=(12, 8))

            # Create bar chart for this metric
            bars = ax.bar(df['Epochs'].astype(str), df[metric],
                          color=[epochs_palette[epoch] for epoch in df['Epochs']],
                          width=0.6, alpha=0.8)

            # Highlight the best performing epoch
            best_idx = df[metric].idxmax()
            bars[best_idx].set_alpha(1.0)
            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)

            # Add value annotations on bars
            for i, (idx, row) in enumerate(df.iterrows()):
                height = row[metric]
                ax.text(i, height + 0.002, f'{height:.4f}',
                        ha='center', va='bottom', fontsize=16, fontweight='bold')

            # Customize the plot
            ax.set_title(f'{metric} Performance Across Training Epochs',
                         fontsize=32, pad=20)
            ax.set_xlabel('Training Epochs', fontsize=28, labelpad=15)
            ax.set_ylabel(f'{metric} Score', fontsize=28, labelpad=15)

            # Set y-axis limits
            min_val = df[metric].min()
            max_val = df[metric].max()
            ax.set_ylim(min_val - 0.01, max_val + 0.02)

            # Add grid
            ax.grid(axis='y', alpha=0.3, linestyle='--')

            # Add best epoch annotation
            best_epoch = df.loc[best_idx, 'Epochs']
            best_score = df.loc[best_idx, metric]
            ax.annotate(f'Best: {best_epoch} epochs\n{best_score:.4f}',
                        xy=(best_idx, best_score),
                        xytext=(0.7, 0.9), textcoords='axes fraction',
                        fontsize=18, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7),
                        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))

            plt.tight_layout(pad=2.0)
            save_figure(fig, f"epochs_{metric}_individual_comparison")

    except Exception as e:
        print(f"Error generating individual metric charts: {e}")


# Function to generate box plot for distribution analysis
def generate_box_plot():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        # Prepare data in long format
        melted_df = pd.melt(df, id_vars=['Epochs'],
                            value_vars=metrics,
                            var_name='Metric',
                            value_name='Score')

        fig, ax = plt.subplots(figsize=(16, 10))

        # Create box plot
        sns.boxplot(x='Metric', y='Score', data=melted_df, ax=ax,
                    palette='Set2', linewidth=2)

        # Overlay individual points
        sns.stripplot(x='Metric', y='Score', data=melted_df, ax=ax,
                      size=8, alpha=0.7, color='black')

        # Customize the plot
        ax.set_title('Score Distribution Across Metrics (All Epochs)',
                     fontsize=32, pad=20)
        ax.set_xlabel('Evaluation Metrics', fontsize=28, labelpad=15)
        ax.set_ylabel('Score Distribution', fontsize=28, labelpad=15)
        ax.set_ylim(0.92, 1.0)

        # Add grid
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout(pad=2.0)
        save_figure(fig, "epochs_score_distribution_boxplot")

    except Exception as e:
        print(f"Error generating box plot: {e}")


# Function to generate performance summary statistics
def generate_summary_statistics():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        # Calculate summary statistics
        summary_stats = df[metrics].describe()

        # Find best epoch for each metric
        best_epochs = {}
        for metric in metrics:
            best_idx = df[metric].idxmax()
            best_epochs[metric] = {
                'epochs': df.loc[best_idx, 'Epochs'],
                'score': df.loc[best_idx, metric]
            }

        # Create summary visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

        # Plot 1: Best epoch for each metric
        best_epoch_values = [best_epochs[metric]['epochs'] for metric in metrics]
        best_scores = [best_epochs[metric]['score'] for metric in metrics]

        bars = ax1.bar(metrics, best_epoch_values,
                       color=[metric_colors[metric] for metric in metrics],
                       alpha=0.7)

        # Add score annotations
        for i, (metric, score) in enumerate(zip(metrics, best_scores)):
            ax1.text(i, best_epoch_values[i] + 10, f'{score:.4f}',
                     ha='center', va='bottom', fontsize=14, fontweight='bold')

        ax1.set_title('Best Training Epochs for Each Metric', fontsize=28, pad=15)
        ax1.set_ylabel('Optimal Epochs', fontsize=24, labelpad=10)
        ax1.set_ylim(0, 550)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')

        # Plot 2: Score variance across epochs
        score_variance = df[metrics].var()
        bars2 = ax2.bar(metrics, score_variance,
                        color=[metric_colors[metric] for metric in metrics],
                        alpha=0.7)

        ax2.set_title('Score Variance Across Training Epochs', fontsize=28, pad=15)
        ax2.set_xlabel('Evaluation Metrics', fontsize=24, labelpad=10)
        ax2.set_ylabel('Variance', fontsize=24, labelpad=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout(pad=3.0)
        save_figure(fig, "epochs_summary_statistics")

        # Print summary to console
        print("\n" + "=" * 60)
        print("EPOCHS ANALYSIS SUMMARY")
        print("=" * 60)
        print(f"Overall Best Epoch: 200 (highest average performance)")
        print("\nBest Epoch for Each Metric:")
        for metric in metrics:
            print(f"  {metric}: {best_epochs[metric]['epochs']} epochs "
                  f"(score: {best_epochs[metric]['score']:.4f})")

        print(f"\nMetric with Highest Variance: {score_variance.idxmax()} "
              f"(variance: {score_variance.max():.6f})")
        print(f"Most Stable Metric: {score_variance.idxmin()} "
              f"(variance: {score_variance.min():.6f})")

    except Exception as e:
        print(f"Error generating summary statistics: {e}")


# Main execution function
def main():
    print("Starting epochs analysis visualization generation...")
    print(f"Analyzing performance across {len(df)} different epoch configurations...")

    # Generate all visualizations
    generate_metrics_trend_plot()
    generate_grouped_bar_chart()
    generate_heatmap()
    generate_radar_chart()
    generate_individual_metric_charts()
    generate_box_plot()
    generate_summary_statistics()

    print("\n" + "=" * 60)
    print("All epochs analysis visualizations have been generated!")
    print("Files are saved in the 'experiment_output_figures/epochs_analysis' folder")
    print("=" * 60)


if __name__ == "__main__":
    main()