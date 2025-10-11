#!/usr/bin/env python3
"""
Generate histogram of silhouette scores from saved results.
"""
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import sys

# Add the local modules to path
sys.path.append(os.path.join(os.getcwd(), 'semantic_uncertainty'))
from uncertainty.utils import utils

def load_and_plot_silhouette_histogram(results_file='uncertainty_measures.pkl'):
    """
    Load results from pickle file and create silhouette score histogram.
    
    Args:
        results_file: Path to the saved results pickle file
    """
    
    if not os.path.exists(results_file):
        print(f"❌ Results file '{results_file}' not found!")
        print("Available files in current directory:")
        for f in os.listdir('.'):
            if f.endswith('.pkl'):
                print(f"  - {f}")
        return False
    
    print(f"📊 Loading results from {results_file}...")
    
    try:
        # Load the results
        with open(results_file, 'rb') as f:
            result_dict = pickle.load(f)
            
        print("✓ Results loaded successfully!")
        
        # Check if silhouette scores exist
        if 'uncertainty_measures' not in result_dict:
            print("❌ No 'uncertainty_measures' found in results!")
            return False
            
        uncertainty_measures = result_dict['uncertainty_measures']
        
        if 'avg_silhouette_score' not in uncertainty_measures:
            print("❌ No 'avg_silhouette_score' found in uncertainty measures!")
            print("Available measures:")
            for key in uncertainty_measures.keys():
                print(f"  - {key}")
            return False
        
        silhouette_scores = uncertainty_measures['avg_silhouette_score']
        print(f"📈 Found {len(silhouette_scores)} silhouette scores")
        
        # Remove NaN values for plotting
        valid_scores = [score for score in silhouette_scores if not np.isnan(score)]
        nan_count = len(silhouette_scores) - len(valid_scores)
        
        print(f"📊 Valid scores: {len(valid_scores)}, NaN values: {nan_count}")
        
        if not valid_scores:
            print("❌ No valid silhouette scores found for plotting!")
            return False
            
        # Create the histogram
        plt.figure(figsize=(12, 8))
        
        # Main histogram
        n, bins, patches = plt.hist(valid_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        
        # Statistics
        mean_score = np.mean(valid_scores)
        median_score = np.median(valid_scores)
        std_score = np.std(valid_scores)
        min_score = np.min(valid_scores)
        max_score = np.max(valid_scores)
        
        # Add vertical lines for statistics
        plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.3f}')
        plt.axvline(median_score, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_score:.3f}')
        
        # Labels and title
        plt.title(f'Distribution of Average Silhouette Scores\\n(n={len(valid_scores)} questions, {nan_count} NaN values excluded)', fontsize=14)
        plt.xlabel('Average Silhouette Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        
        # Add text box with statistics
        stats_text = f'''Statistics:
Mean: {mean_score:.3f}
Median: {median_score:.3f}
Std: {std_score:.3f}
Min: {min_score:.3f}
Max: {max_score:.3f}
Range: [{min_score:.3f}, {max_score:.3f}]'''
        
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Save the plots
        output_files = [
            'silhouette_scores_histogram.png',
            'silhouette_scores_histogram.pdf'
        ]
        
        for output_file in output_files:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"💾 Saved histogram: {output_file}")
        
        # Show the plot
        plt.show()
        
        # Print detailed statistics
        print("\\n📊 Detailed Statistics:")
        print(f"  Total questions: {len(silhouette_scores)}")
        print(f"  Valid scores: {len(valid_scores)}")
        print(f"  NaN values: {nan_count}")
        print(f"  Mean silhouette score: {mean_score:.4f}")
        print(f"  Median silhouette score: {median_score:.4f}")
        print(f"  Standard deviation: {std_score:.4f}")
        print(f"  Min score: {min_score:.4f}")
        print(f"  Max score: {max_score:.4f}")
        print(f"  Score range: [{min_score:.4f}, {max_score:.4f}]")
        
        # Percentiles
        percentiles = [10, 25, 75, 90]
        print("  Percentiles:")
        for p in percentiles:
            val = np.percentile(valid_scores, p)
            print(f"    {p}th percentile: {val:.4f}")
            
        return True
        
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        import traceback
        traceback.print_exc()
        return False

def find_latest_uncertainty_measures():
    """Find the latest uncertainty_measures.pkl file in the current directory and subdirectories."""
    import glob
    from pathlib import Path
    
    # Search patterns for uncertainty_measures.pkl files
    search_patterns = [
        'uncertainty_measures.pkl',
        '*/uncertainty_measures.pkl',
        '**/uncertainty_measures.pkl',
        'semantic_uncertainty/uncertainty_measures.pkl',
        'praveen/uncertainty/wandb/*/files/uncertainty_measures.pkl',
        'praveen/uncertainty/wandb/**/uncertainty_measures.pkl'
    ]
    
    all_files = []
    
    for pattern in search_patterns:
        files = glob.glob(pattern, recursive=True)
        all_files.extend(files)
    
    if not all_files:
        return None
    
    # Remove duplicates and get file info
    unique_files = list(set(all_files))
    
    # Sort by modification time (newest first)
    file_info = []
    for f in unique_files:
        try:
            stat = os.stat(f)
            file_info.append((f, stat.st_mtime))
        except OSError:
            continue
    
    if not file_info:
        return None
    
    # Sort by modification time (newest first)
    file_info.sort(key=lambda x: x[1], reverse=True)
    
    return [f[0] for f in file_info]  # Return list of files sorted by newest first

def main():
    """Main function to generate histogram."""
    print("🎯 Silhouette Score Histogram Generator")
    print("=" * 50)
    
    # Find all uncertainty_measures.pkl files
    results_files = find_latest_uncertainty_measures()
    
    if not results_files:
        print("❌ No uncertainty_measures.pkl files found!")
        print("Searched in:")
        print("  - Current directory")
        print("  - semantic_uncertainty/ subdirectory") 
        print("  - praveen/uncertainty/wandb/ subdirectories")
        
        # List all available pickle files as fallback
        pkl_files = []
        for root, dirs, files in os.walk('.'):
            for file in files:
                if file.endswith('.pkl'):
                    pkl_files.append(os.path.join(root, file))
        
        if pkl_files:
            print("\\nOther pickle files found:")
            for f in pkl_files[:10]:  # Show first 10
                print(f"  - {f}")
            if len(pkl_files) > 10:
                print(f"  ... and {len(pkl_files) - 10} more")
        
        return
    
    # Show found files with timestamps
    print(f"📁 Found {len(results_files)} uncertainty_measures.pkl file(s):")
    for i, f in enumerate(results_files):
        try:
            mtime = os.path.getmtime(f)
            import datetime
            timestamp = datetime.datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
            size = os.path.getsize(f) / (1024*1024)  # Size in MB
            print(f"  {i+1}. {f}")
            print(f"     Modified: {timestamp}, Size: {size:.1f} MB")
        except OSError:
            print(f"  {i+1}. {f} (cannot read file info)")
    
    # Use the latest one by default
    results_file = results_files[0]
    print(f"\\n🎯 Using LATEST file: {results_file}")
    
    # Option to choose a different file
    if len(results_files) > 1:
        try:
            choice = input(f"\\nPress Enter to use latest, or enter number (1-{len(results_files)}) to choose different file: ").strip()
            if choice:
                idx = int(choice) - 1
                if 0 <= idx < len(results_files):
                    results_file = results_files[idx]
                    print(f"✓ Selected: {results_file}")
                else:
                    print("Invalid choice! Using latest file.")
        except (ValueError, KeyboardInterrupt):
            print("\\nUsing latest file.")
    
    if results_file:
        success = load_and_plot_silhouette_histogram(results_file)
        if success:
            print("\\n🎉 Histogram generated successfully!")
        else:
            print("\\n❌ Failed to generate histogram!")

if __name__ == "__main__":
    main()