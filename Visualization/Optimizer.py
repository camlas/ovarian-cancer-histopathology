import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
import os
import numpy as np
from matplotlib import rcParams
import gc

# Create a DataFrame from Table 6 data
data = {
    "Optimizer": ["adam", "sgd", "rmsprop", "adamw"],
    "ACC": [0.9838, 0.9777, 0.9686, 0.9605],
    "AUC": [0.9982, 0.9988, 0.9983, 0.9972],
    "PRE": [0.9814, 0.9713, 0.9956, 0.9846],
    "SP": [0.9854, 0.9834, 0.9397, 0.9335],
    "SN": [0.9822, 0.9723, 0.9960, 0.9862],
    "F1": [0.9834, 0.9773, 0.9668, 0.9584],
    "MCC": [0.9676, 0.9555, 0.9385, 0.9220],
    "Learning_Rate": [0.001, 0.001, 0.001, 0.001],
    "Training_Time": [30.1001, 24.0389, 27.1115, 30.7972],
    "Testing_Time": [0.0074, 0.0068, 0.0071, 0.0068],
    "Final_Train_Loss": [0.0417, 0.1117, 0.0176, 0.0238],
    "Final_Val_Loss": [0.0502, 0.0523, 0.1980, 0.1644]
}

df = pd.DataFrame(data)

# Reset matplotlib settings to default
plt.rcParams.update(plt.rcParamsDefault)

# Set Times New Roman font with fallback - reduced DPI to save memory
plt.rcParams['font.family'] = ['Times New Roman', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 24  # Reduced from 32
plt.rcParams['axes.labelsize'] = 28  # Reduced from 36
plt.rcParams['axes.titlesize'] = 32  # Reduced from 40
plt.rcParams['xtick.labelsize'] = 22  # Reduced from 30
plt.rcParams['ytick.labelsize'] = 22  # Reduced from 30
plt.rcParams['legend.fontsize'] = 18  # Reduced from 22
plt.rcParams['figure.dpi'] = 1000  # Reduced from 1000
plt.rcParams['savefig.dpi'] = 1000  # Reduced from 1000
plt.rcParams['figure.facecolor'] = 'white'

# Enhanced color palette for Optimizer techniques
optimizer_palette = {
    'adam': '#4C72B0',  # Blue
    'sgd': '#55A868',  # Green
    'rmsprop': '#C44E52',  # Red
    'adamw': '#8172B3'  # Purple
}


# Function to save figures in both PNG and PDF in a dedicated folder
def save_figure(fig, filename):
    # Create the output folder if it doesn't exist
    output_folder = "experiment_output_figures/optimizer_3"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Full paths for both formats
    png_path = os.path.join(output_folder, f"{filename}.png")
    pdf_path = os.path.join(output_folder, f"{filename}.pdf")

    # Save with tight layout and white background - both formats
    try:
        fig.savefig(png_path, dpi=1000, bbox_inches='tight', facecolor='white', format='png')
        fig.savefig(pdf_path, dpi=1000, bbox_inches='tight', facecolor='white', format='pdf')
        print(f"Saved: {png_path} and {pdf_path}")
    except Exception as e:
        print(f"Error saving {filename}: {e}")
    finally:
        plt.close(fig)
        gc.collect()  # Force garbage collection


# Function to generate the violin plot visualization
def generate_violin_plot():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        # Prepare data in long format for seaborn
        melted_df = pd.melt(df, id_vars=['Optimizer'],
                            value_vars=metrics,
                            var_name='Metric',
                            value_name='Score')

        # Create a violin plot showing distribution of scores across metrics for each technique
        fig, ax = plt.subplots(figsize=(16, 10))  # Reduced figure size

        # Fixed deprecated palette usage
        sns.violinplot(x='Optimizer', y='Score', hue='Optimizer', data=melted_df,
                       palette=optimizer_palette, inner='box',
                       linewidth=2, ax=ax, legend=False)

        # Customize the plot
        ax.set_title('Distribution of Performance Scores by Optimizer',
                     fontsize=32, pad=20)
        ax.set_xlabel('Optimizer', fontsize=28, labelpad=15)
        ax.set_ylabel('Score Distribution Across Metrics', fontsize=28, labelpad=15)

        # Set y-axis limits for better focus on the relevant range
        ax.set_ylim(0.875, 1.05)

        # Add padding to the plot margins
        plt.tight_layout(pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_violin_plot")
    except Exception as e:
        print(f"Error generating violin plot: {e}")


# Function to generate the loss comparison plot
def generate_loss_comparison():
    try:
        # Create a grouped bar chart for Final Train Loss and Final Val Loss
        fig, ax = plt.subplots(figsize=(12, 8))  # Reduced figure size

        # Set width of bars
        barWidth = 0.35

        # Set position of bar on X axis
        r1 = np.arange(len(df['Optimizer']))
        r2 = [x + barWidth for x in r1]

        # Make the plot
        train_bars = ax.bar(r1, df['Final_Train_Loss'], width=barWidth, label='Final Train Loss',
                            color=[optimizer_palette[opt] for opt in df['Optimizer']], alpha=0.8)
        val_bars = ax.bar(r2, df['Final_Val_Loss'], width=barWidth, label='Final Val Loss',
                          color=[optimizer_palette[opt] for opt in df['Optimizer']], alpha=0.5)

        # Add labels and title
        ax.set_title('Final Training and Validation Loss by Optimizer', fontsize=32, pad=20)
        ax.set_xlabel('Optimizer', fontsize=28, labelpad=15)
        ax.set_ylabel('Loss', fontsize=28, labelpad=15)
        ax.set_xticks([r + barWidth / 2 for r in range(len(df['Optimizer']))])
        ax.set_xticklabels(df['Optimizer'])

        # Add legend
        ax.legend(fontsize=18, loc='upper left')

        # Add grid lines
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        # Add top padding to the plot
        max_loss = max(df['Final_Train_Loss'].max(), df['Final_Val_Loss'].max())
        ax.set_ylim(0, max_loss * 1.3)

        # Add overall padding to the plot margins
        plt.tight_layout(pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_loss_comparison")
    except Exception as e:
        print(f"Error generating loss comparison: {e}")


# Function to generate the timing comparison plot
def generate_timing_comparison():
    try:
        # Create a horizontal bar chart for training time
        fig, ax = plt.subplots(figsize=(14, 8))  # Reduced figure size

        # Sort by training time
        sorted_df = df.sort_values(by='Training_Time', ascending=True)

        # Create horizontal bars for training time
        bars = ax.barh(sorted_df['Optimizer'], sorted_df['Training_Time'],
                       color=[optimizer_palette[opt] for opt in sorted_df['Optimizer']],
                       height=0.6)

        # Add annotations for training time
        for i, (idx, row) in enumerate(sorted_df.iterrows()):
            ax.text(row['Training_Time'] + 0.5, i, f'{row["Training_Time"]:.2f}s',
                    ha='left', va='center', fontsize=18)

        # Set title and labels
        ax.set_title('Training Time by Optimizer', fontsize=32, pad=20)
        ax.set_xlabel('Training Time (seconds)', fontsize=28, labelpad=15)
        ax.set_ylabel('Optimizer', fontsize=28, labelpad=15)

        # Add padding to the right of the plot
        max_time = sorted_df['Training_Time'].max()
        ax.set_xlim(0, max_time * 1.3)

        # Add padding to the plot margins
        plt.tight_layout(pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_training_comparison")
    except Exception as e:
        print(f"Error generating training time comparison: {e}")


# Function to generate the testing time comparison plot
def generate_testing_comparison():
    try:
        # Create a horizontal bar chart for testing time
        fig, ax = plt.subplots(figsize=(14, 8))  # Reduced figure size

        # Sort by testing time
        sorted_df = df.sort_values(by='Testing_Time', ascending=True)

        # Create horizontal bars for testing time
        bars = ax.barh(sorted_df['Optimizer'], sorted_df['Testing_Time'],
                       color=[optimizer_palette[opt] for opt in sorted_df['Optimizer']],
                       height=0.6)

        # Add annotations for testing time
        for i, (idx, row) in enumerate(sorted_df.iterrows()):
            ax.text(row['Testing_Time'] + 0.0001, i, f'{row["Testing_Time"]:.4f}s',
                    ha='left', va='center', fontsize=18)

        # Set title and labels
        ax.set_title('Testing Time by Optimizer', fontsize=32, pad=20)
        ax.set_xlabel('Testing Time (seconds)', fontsize=28, labelpad=15)
        ax.set_ylabel('Optimizer', fontsize=28, labelpad=15)

        # Add padding to the right of the plot
        max_time = sorted_df['Testing_Time'].max()
        ax.set_xlim(0, max_time * 1.3)

        # Add padding to the plot margins
        plt.tight_layout(pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_testing_comparison")
    except Exception as e:
        print(f"Error generating testing time comparison: {e}")


# Function to generate comprehensive visualizations
def generate_optimizer_visualizations():
    try:
        metrics = ['ACC', 'AUC', 'PRE', 'SP', 'SN', 'F1', 'MCC']

        # 1. Bar chart comparing all optimizer techniques across metrics
        melted_df = pd.melt(df, id_vars=['Optimizer'],
                            value_vars=metrics,
                            var_name='Metric',
                            value_name='Score')

        # Create a grouped bar chart
        fig, ax = plt.subplots(figsize=(16, 10))  # Reduced figure size

        # Use seaborn to create a grouped bar chart
        sns.barplot(x='Metric', y='Score', hue='Optimizer',
                    data=melted_df, palette=optimizer_palette,
                    ax=ax, edgecolor='none')

        # Customize the plot
        ax.set_title('Comparison of Optimizers across Metrics', fontsize=32, pad=20)
        ax.set_xlabel('Evaluation Metric', fontsize=28, labelpad=15)
        ax.set_ylabel('Score', fontsize=28, labelpad=15)
        ax.set_ylim(0.90, 1)

        # Position legend properly
        ax.legend(title='Optimizer', title_fontsize=20, fontsize=18,
                  bbox_to_anchor=(1.02, 1), loc='upper left')

        # Add padding to the plot margins
        plt.tight_layout(rect=[0, 0, 0.85, 1], pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_comparison_grouped_bar")

    except Exception as e:
        print(f"Error generating grouped bar chart: {e}")

    try:
        # 2. Heatmap showing all scores
        heatmap_df = df[['Optimizer'] + metrics].set_index('Optimizer')

        # Create the heatmap
        fig, ax = plt.subplots(figsize=(14, 8))  # Reduced figure size

        # Use seaborn to create the heatmap
        heatmap = sns.heatmap(heatmap_df, annot=True, fmt=".4f", cmap="YlGnBu",
                              linewidths=0.5, linecolor='white', annot_kws={'size': 18},
                              vmin=0.92, vmax=1.0)

        # Set colorbar label size
        cbar = heatmap.collections[0].colorbar
        cbar.set_label('Score', size=24)
        cbar.ax.tick_params(labelsize=20)

        # Set title and labels
        ax.set_title('Optimizer Performance Heatmap',
                     fontsize=32, pad=20)
        ax.set_xlabel('Evaluation Metrics', fontsize=28, labelpad=15)
        ax.set_ylabel('Optimizer', fontsize=28, labelpad=15)

        # Add padding to the plot margins
        plt.tight_layout(pad=2.0)

        # Save the figure
        save_figure(fig, "optimizer_heatmap")

    except Exception as e:
        print(f"Error generating heatmap: {e}")


# Main execution function
def main():
    print("Starting optimizer visualization generation...")

    # Generate visualizations one by one with error handling
    generate_violin_plot()
    generate_loss_comparison()
    generate_timing_comparison()
    generate_testing_comparison()
    generate_optimizer_visualizations()

    print("All optimizer visualizations have been generated!")
    print(f"Files are saved in the 'experiment_output_figures/optimizer_2' folder")


if __name__ == "__main__":
    main()