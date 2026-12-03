import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import curve_fit
from scipy.stats import mannwhitneyu
import seaborn as sns
import joblib
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import pickle
from scipy.stats import kruskal, mannwhitneyu
import scikit_posthocs as sp
import itertools
from scipy.spatial import Delaunay
from scipy.ndimage import map_coordinates
from numpy.polynomial.polynomial import Polynomial
from scipy.stats import linregress
import matplotlib.pyplot as plt
import numpy as np

def find_pickles(directory='.'):
    all_folders = []
    has_subfolders = False

    for root, dirs, _ in os.walk(directory):
        # Check if there are subfolders
        if dirs:
            has_subfolders = True
            for dir in dirs:
                folder_path = os.path.join(root, dir)
                # Exclude folders that end with 'z', contain 'z_analysis_results' or 'tiling_results'
                if not folder_path.endswith('z') and 'z_analysis_results' not in folder_path and 'tiling_results' not in folder_path:
                    file_path = os.path.join(folder_path, "F1.pkl")
                    all_folders.append(file_path)
        else:
            # If no subfolders are present, take the F1.pkl file in the given directory
            file_path = os.path.join(root, "F1.pkl")
            all_folders.append(file_path)
            break

    # If there were subfolders, sort the collected file paths
    if has_subfolders:
        all_folders.sort(key=lambda x: x.count(os.sep), reverse=True)
    
    return all_folders

def gaussian(x, amp, mean, stddev):
    return amp * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))

def find_pickles(directory='.'):
    all_folders = []

    for root, dirs, _ in os.walk(directory):
        # Remove unwanted directories from dirs in-place to prevent os.walk from entering them
        dirs[:] = [d for d in dirs if not (d.endswith('z') or 'z_analysis_results' in d or 'tiling_results' in d)]
        
        # Check if current root is excluded, if not, check for F1.pkl
        if not (root.endswith('z') or 'z_analysis_results' in root or 'tiling_results' in root):
            file_path = os.path.join(root, "F1.pkl")
            if os.path.exists(file_path):
                all_folders.append(file_path)

    # Sort the collected file paths by directory depth
    all_folders.sort(key=lambda x: x.count(os.sep), reverse=True)
    
    return all_folders

def load_and_concatenate_pickles(pickle_paths):
    if type(pickle_paths) == str:
        print("se")
        return pd.read_pickle(pickle_paths)
    elif type(pickle_paths) == list:
        # Load and concatenate multiple DataFrames
        dataframes = [pd.read_pickle(path) for path in pickle_paths]
        concatenated_df = pd.concat(dataframes, ignore_index=True)
        return concatenated_df
    else:
        raise ValueError("No pickle files found in the specified paths.")

def calculate_derivative(row):
    intensities = np.array(row['Intensities'])
    areas = np.array(row['Areas'])
    
    d_intensities = np.diff(intensities)
    d_areas = np.diff(areas)
    
    derivative = d_intensities / d_areas
    norm_derivative = derivative/np.max(derivative)
    return norm_derivative

def replace_nan_in_arrays(obj, smooth=True, window_size=1):
    def replace_nan(arr):
        if isinstance(arr, np.ndarray):
            arr = arr / np.nanmax(arr)
            arr = np.nan_to_num(arr, nan=0.0)
        return arr

    def smooth_data(series, window_size):
        if isinstance(series, pd.Series):
            #return series.rolling(window=window_size, center=True).mean().to_numpy()
            return series.rolling(window=window_size, center=False).mean().shift(-(window_size-1)).fillna(0).to_numpy()
        return series
    
    if isinstance(obj, pd.DataFrame):
        for col in obj.columns:
            if smooth:
                obj[col] = obj[col].apply(lambda x: smooth_data(pd.Series(x), window_size))
            obj[col] = obj[col].apply(replace_nan)
            
    elif isinstance(obj, pd.Series):
        if smooth:
            obj = obj.apply(lambda x: smooth_data(pd.Series(x), window_size))
        obj = obj.apply(replace_nan)
    
    return obj

def process_pickles(directory_path, cutoff=50, MaxSize=100):
    
    pickles = find_pickles(directory_path)
    concatenated_dataframe = load_and_concatenate_pickles(pickles)
    concatenated_dataframe.rename(columns={'Least_Squares_Center_Intensity': 'Intensities'}, inplace=True)
    concatenated_dataframe.rename(columns={'Least_Squares_Center_Area': 'Areas'}, inplace=True)
    concatenated_dataframe['der'] = concatenated_dataframe.apply(calculate_derivative, axis=1)
    indices_to_drop = concatenated_dataframe[concatenated_dataframe['Least_Squares_Radius'] > cutoff].index
    concatenated_dataframe = concatenated_dataframe.drop(indices_to_drop)

    indices_to_drop = concatenated_dataframe[concatenated_dataframe['ClusterSize'] > MaxSize].index
    concatenated_dataframe = concatenated_dataframe.drop(indices_to_drop)

    concatenated_array = np.vstack(replace_nan_in_arrays(concatenated_dataframe['der']))
    
    return concatenated_dataframe

def gaussian(x, amp, cen, wid):
    return amp * np.exp(-(x - cen) ** 2 / (2 * wid ** 2))

def plot_arrays_in_subplots(array1, array2, array3):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    arrays = [array1, array2, array3]
    titles = ["Cond1", "Cond2", "Cond3"]
    maxima = []

    for i, array in enumerate(arrays):
        max_values = []
        for x in array:
            axs[i].plot(x, color="black", linewidth=0.4, alpha=0.008)
            max_values.append(np.argmax(x))
        
        median_curve = np.median(array, axis=0)
        axs[i].plot(median_curve, color="red", linewidth=1, label='Median Curve')
        
        x_data = np.arange(len(median_curve))
        popt, _ = curve_fit(gaussian, x_data, median_curve, p0=[1, np.mean(x_data), np.std(x_data)])
        axs[i].plot(x_data, gaussian(x_data, *popt), color="blue", linewidth=1, linestyle='--', label='Gaussian Fit')
        
        axs[i].set_title(titles[i])
        axs[i].annotate(f'Count: {len(array)}', xy=(0.05, 0.95), xycoords='axes fraction', fontsize=12, 
                        verticalalignment='top', bbox=dict(boxstyle='round,pad=0.3', edgecolor='black', facecolor='white'))
        
        gaussian_params_text = f'Amp: {popt[0]:.2f}\nCen: {popt[1]:.2f}\nWid: {popt[2]:.2f}'
        axs[i].annotate(gaussian_params_text, xy=(0.95, 0.95), xycoords='axes fraction', fontsize=10, 
                        verticalalignment='top', horizontalalignment='right', bbox=dict(boxstyle='round,pad=0.3', edgecolor='black', facecolor='white'))
        
        maxima.append(max_values)

    plt.tight_layout()
    plt.show()
    return maxima

def plot_and_analyze_radii(maxima, bins=30):
    fig, ax = plt.subplots(figsize=(10, 6))
    fit_params = []
    peak_positions = []
    labels = ["Cond1", "Cond2", "Cond3"]
    colors = ['black', 'blue', 'red']
    
    for data, color, label in zip(maxima, colors, labels):
        counts, bin_edges, _ = ax.hist(data, bins=bins, density=True, alpha=0.6, color=color, label=f'{label}')
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

        # Fit Gaussian to the data
        popt, _ = curve_fit(gaussian, bin_centers, counts, p0=[0.05, 40, 1.])
        
        fit_params.append(popt)
        
        # Generate data for the Gaussian curve
        x_fit = np.linspace(bin_centers[0], bin_centers[-1], 100)
        y_fit = gaussian(x_fit, *popt)

        # Plot Gaussian fit
        ax.plot(x_fit, y_fit, color=color, linewidth=2)

        # Store the mean position for the annotation later
        peak_positions.append((label, popt[1]))

    # Perform statistical tests
    cond1_maxima = maxima[0]
    cond2_maxima = maxima[1]
    cond3_maxima = maxima[2]

    u_stat_cond2, p_value_cond2 = mannwhitneyu(cond1_maxima, cond2_maxima)
    u_stat_cond3, p_value_cond3 = mannwhitneyu(cond1_maxima, cond3_maxima)

    # Add legends and labels
    ax.set_xlabel('Maximum Radius')
    ax.set_ylabel('Probability Density')
    plt.legend()

    # Adding annotations for peak positions
    for idx, (label, pos) in enumerate(peak_positions):
        ax.text(0.95, 0.75 - idx * 0.07, f'{label} Peak: {pos:.2f}', transform=ax.transAxes, horizontalalignment='right', verticalalignment='top', fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

    # Adding statistical test results
    ax.text(0.95, 0.3, f'Mann-Whitney U Test\Cond1 vs Cond2: p = {p_value_cond2:.3e}\nCond1 vs Cond3: p = {p_value_cond3:.3e}', transform=ax.transAxes, horizontalalignment='right', verticalalignment='top', fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

    plt.show()

def naiveClustering(cond1_array, cond2_array, cond3_array):
    threshold_index = 20

    datasets = {'Control': pd.DataFrame(cond1_array), 'Hyper': pd.DataFrame(cond2_array), 'Hypo': pd.DataFrame(cond3_array)}
    colors = {'Control': 'green', 'Hyper': 'blue', 'Hypo': 'red'}

    fig, axs = plt.subplots(3, 3, figsize=(9, 9))
    maxima = []
    for i, (title, data) in enumerate(datasets.items()):
        X = np.arange(len(data.iloc[0]))
        
        # Convert Series of numpy arrays to 2D numpy array for plotting
        data_values = np.stack(data.values)

        # Plot each curve in the first row
        for x in data_values:
            axs[0, i].plot(X[:threshold_index + 1], x[:threshold_index + 1], color=colors[title], linewidth=0.4, alpha=0.004)
            axs[0, i].plot(X[threshold_index:], x[threshold_index:], color='black', linewidth=0.4, alpha=0.004)

        # Calculate and plot mean lines
        mean_pre_threshold = np.mean(np.mean(data_values[:, :threshold_index + 1]))
        mean_post_threshold = np.mean(np.mean(data_values[:, threshold_index:]))

        axs[0, i].axhline(y=mean_pre_threshold, xmin=0, xmax=threshold_index, color=colors[title], linestyle='--', linewidth=1)
        axs[0, i].text(threshold_index / 2, mean_pre_threshold, f'{mean_pre_threshold:.2f}', color='black', ha='center', va='bottom')
        axs[0, i].set_title(f'{title} Der')
        axs[0, i].set_xlabel('Index')
        axs[0, i].set_ylabel('Intensity')

        # Separate data based on the mean threshold for the control condition
        control_values = np.stack(datasets['Control'].values)
        control_mean_pre_threshold = np.mean(np.mean(control_values[:, :threshold_index + 1]))
        above_threshold = data_values[np.mean(data_values[:, :threshold_index + 1], axis=1) > 0.22]

        max_indices = np.mean(data_values[:, :threshold_index + 1], axis=1) <= 0.22
        below_threshold = data_values[max_indices]
        maxima.append(max_indices)
        # Plot curves above the threshold in the first subplot of the second row
        
        for x in above_threshold:
            axs[1, i].plot(X, x, color=colors[title], linewidth=0.4, alpha=0.008)
        axs[1, i].set_title(f'{title} Above Threshold')
        axs[1, i].set_xlabel('Index')
        axs[1, i].set_ylabel('Intensity')
        axs[1, i].text(0.95, 0.95, f'Count: {len(above_threshold)}\nFraction: {len(above_threshold) / len(data_values):.2f}', transform=axs[1, i].transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right')

        # Plot curves below the threshold in the second subplot of the second row
        for x in below_threshold:
            axs[2, i].plot(X, x, color=colors[title], linewidth=0.4, alpha=0.008)
        axs[2, i].set_title(f'{title} Below Threshold')
        axs[2, i].set_xlabel('Index')
        axs[2, i].set_ylabel('Intensity')
        axs[2, i].text(0.95, 0.95, f'Count: {len(below_threshold)}\nFraction: {len(below_threshold) / len(data_values):.2f}', transform=axs[2, i].transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right')

    plt.tight_layout()
    plt.show()
    return(maxima)


def naiveClustering(data, threshold_index=20, title='Dataset', color='blue'):
   
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    maxima = []
    
    X = np.arange(len(data.der.iloc[0]))
    
    # Convert Series of numpy arrays to 2D numpy array for plotting
    data_values = np.stack(data.der)
    
    # Plot each curve in the first row
    l = len(data_values)
    a = 1/l*10
    for x in data_values:
        axs[0].plot(X[:threshold_index + 1], x[:threshold_index + 1], color=color, linewidth=0.4, alpha=a)
        axs[0].plot(X[threshold_index:], x[threshold_index:], color='black', linewidth=0.4, alpha=a)
    
    # Calculate and plot mean lines
    mean_pre_threshold = np.mean(np.mean(data_values[:, :threshold_index + 1]))
    mean_post_threshold = np.mean(np.mean(data_values[:, threshold_index:]))
    
    axs[0].axhline(y=mean_pre_threshold, xmin=0, xmax=threshold_index, color=color, linestyle='--', linewidth=1)
    axs[0].text(threshold_index / 2, mean_pre_threshold, f'{mean_pre_threshold:.2f}', color='black', ha='center', va='bottom')
    axs[0].set_title(f'{title} Der')
    axs[0].set_xlabel('Index')
    axs[0].set_ylabel('Intensity')
    
    # Separate data based on the mean threshold
    above_threshold = data_values[np.mean(data_values[:, :threshold_index + 1], axis=1) > 0.20]
    
    max_indices = np.mean(data_values[:, :threshold_index + 1], axis=1) <= 0.20
    below_threshold = data_values[max_indices]
    maxima.append(max_indices)
    
    # Plot curves above the threshold in the second subplot
    for x in above_threshold:
        axs[1].plot(X, x, color=color, linewidth=0.4, alpha=a*2)
        
    axs[1].set_title(f'{title} Above Threshold')
    axs[1].set_xlabel('Index')
    axs[1].set_ylabel('Intensity')
    fraction_above = len(above_threshold) / len(data_values)
    fraction_below = len(below_threshold) / len(data_values)
    axs[1].text(0.95, 0.95, f'Count: {len(above_threshold)}\nFraction: {fraction_above:.2f}', transform=axs[1].transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right')
    
    # Plot curves below the threshold in the third subplot
    for x in below_threshold:
        axs[2].plot(X, x, color=color, linewidth=0.4, alpha=a*2)
    axs[2].set_title(f'{title} Below Threshold')
    axs[2].set_xlabel('Index')
    axs[2].set_ylabel('Intensity')
    axs[2].text(0.95, 0.95, f'Count: {len(below_threshold)}\nFraction: {fraction_below:.2f}', transform=axs[2].transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right')
    
    output_dir = "Cluster_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    condition_info = data.FileName.iloc[0].split('\\')[-3:-1]
    # Create the file name from the condition_info list
    condition_name = "_".join(condition_info)
    file_name = condition_name + ".png"
    file_path = os.path.join(output_dir, file_name)
    
    # Save the figure
    plt.savefig(file_path)
    plt.close()
    return condition_name, fraction_below, len(data_values), maxima

    
def mean_values(data,threshold_index = 20):
   
    data_values = np.stack(data.der)
    mean_pre_threshold = np.mean(data_values[:, :threshold_index + 1], axis=1)

    condition_info = data.FileName.iloc[0].split('\\')[-3:-1]
    condition_name = "_".join(condition_info)
   
    return condition_name, mean_pre_threshold, len(data_values)

def process_derivative(df):
    fit_results = []

    for i, array in enumerate(df['der']):
        # Create a pandas Series to use the rolling function
        series = pd.Series(array)
        
        # Apply a rolling average with a window size of 5 (for example)
        rolling_avg = series.rolling(window=15, center=True).mean().to_numpy()

        # Replace NaNs with 0
        array = np.nan_to_num(rolling_avg)
        
        
        x = np.arange(len(array))
        min = 5
        mask = (x >= min) & (x <= 50)
        x_selected = x[mask]
        y_selected = array[mask]
        
        try:
            #popt, _ = curve_fit(gaussian, x_selected, y_selected, p0=[1, 45, 10])
            peak = np.argmax(y_selected) + min
            fit_results.append([1, peak, 1])
            #plt.figure()
            #plt.plot(x_selected, y_selected)
            #plt.scatter(x_selected[peak], y_selected[peak])
            #plt.savefig(f"{i}.png")
            #plt.close()
        except RuntimeError:
            fit_results.append([np.nan, np.nan, np.nan])
            #plt.plot(x_selected, y_selected)
    
    return fit_results


def plot_umap_clustered_data(control_array_copy, embedding, full_cluster_labels, initial_centers, new_centers, new_cluster_clusters, folder_name):
        
    color_map = {0: 'black', 1: 'blue', 2: 'green', 3: 'red'}
    colors = np.array([color_map[label] for label in full_cluster_labels])

    # Create 2x3 subplots (2 rows, 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(21, 10))  # Landscape orientation

    # Plot UMAP with sub-clusters highlighted in the top-left subplot (0,0)
    ax = axes[0, 0]
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=colors, s=5)
    legend_handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10, label=f'Cluster {key}') for key, color in color_map.items()]
    ax.legend(handles=legend_handles, title='Clusters')
    ax.set_title('UMAP projection with sub-clusters in cluster "1"')

    # Plot initial cluster centers
    ax.scatter(initial_centers[:, 0], initial_centers[:, 1], c='red', marker='x', s=100, linewidths=3, label='Initial Centers')
    ax.scatter(new_centers[:, 0], new_centers[:, 1], c='red', marker='o', s=100, linewidths=3, label='Initial Centers')


    # Plot the curves corresponding to the initial cluster 0 in the top-middle subplot (0,1)
    ax = axes[0, 1]

    cluster_0_indices = np.where(full_cluster_labels == 0)[0]
    num_curves_in_cluster_0 = len(cluster_0_indices)

    for idx in cluster_0_indices:
        x_values = np.arange(len(control_array_copy[idx]))
        y_values = control_array_copy[idx]
        ax.plot(x_values, y_values, color='black', alpha=0.15)

    percent_total_0 = num_curves_in_cluster_0 / len(control_array_copy) * 100
    ax.set_title(f'Initial Cluster 0 ({num_curves_in_cluster_0}/{len(control_array_copy)}, {percent_total_0:.2f}% of total)')
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')

    # Plot the curves corresponding to the new clusters in the remaining subplots
    curve_colors = ['blue', 'green', 'red']
    sub_cluster_count = len(np.unique(new_cluster_clusters))

    total_curves = len(control_array_copy)
    total_cluster_1_curves = len(np.where(~(full_cluster_labels == 0))[0])

    for i, cluster in enumerate(np.unique(new_cluster_clusters)):
        row = (i + 2) // 3
        col = (i + 2) % 3
        ax = axes[row, col]

        cluster_indices = np.where(full_cluster_labels == cluster + 1)[0]
        num_curves_in_cluster = len(cluster_indices)

        for idx in cluster_indices:
            x_values = np.arange(len(control_array_copy[idx]))
            y_values = control_array_copy[idx]
            ax.plot(x_values, y_values, color=curve_colors[cluster], alpha=0.1)

        percent_total = num_curves_in_cluster / total_curves * 100
        percent_cluster_1 = num_curves_in_cluster / total_cluster_1_curves * 100
        ax.set_title(f'Cluster {cluster} ({num_curves_in_cluster}/{total_curves}, {percent_total:.2f}% of total, {percent_cluster_1:.2f}% of cluster 1)')
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')

    # Hide the empty subplot if any
    if sub_cluster_count < 3:
        axes[1, 2].axis('off')

    output_folder = os.path.join("Result_sampling", folder_name)
    os.makedirs(output_folder, exist_ok=True)
    file_path = os.path.join(output_folder, "umap_clustered_data.png")

    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()
    #plt.show()

def assign_clusters_by_centers(embedding, centers):
    """
    Assign each point in the embedding to the nearest center.
    """
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(centers)
    distances, indices = nn.kneighbors(embedding)
    return indices.flatten()

def plot_cluster_percentages(control_array_copy, full_cluster_labels, folder_name):
    total_curves = len(control_array_copy)
    total_cluster_1_curves = len(np.where(~(full_cluster_labels == 0))[0])
    cluster_0_indices = np.where(full_cluster_labels == 0)[0]
    num_curves_in_cluster_0 = len(cluster_0_indices)
    
    cluster_labels = ['Initial Cluster 0', 'Cluster 1', 'Cluster 2', 'Cluster 3']
    num_curves_in_clusters = [
        num_curves_in_cluster_0,
        len(np.where(full_cluster_labels == 1)[0]),
        len(np.where(full_cluster_labels == 2)[0]),
        len(np.where(full_cluster_labels == 3)[0])
    ]
    percent_total = [
        num_curves_in_cluster_0 / total_curves * 100,
        len(np.where(full_cluster_labels == 1)[0]) / total_curves * 100,
        len(np.where(full_cluster_labels == 2)[0]) / total_curves * 100,
        len(np.where(full_cluster_labels == 3)[0]) / total_curves * 100
    ]

    # Data for the second bar plot
    cluster_labels_no_0 = ['Cluster 1', 'Cluster 2', 'Cluster 3']
    num_curves_in_clusters_no_0 = num_curves_in_clusters[1:]
    total_non_cluster_0 = total_curves - num_curves_in_cluster_0
    percent_total_no_0 = [
        len(np.where(full_cluster_labels == 1)[0]) / total_non_cluster_0 * 100,
        len(np.where(full_cluster_labels == 2)[0]) / total_non_cluster_0 * 100,
        len(np.where(full_cluster_labels == 3)[0]) / total_non_cluster_0 * 100
    ]

    # Create bar plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    # First bar plot
    bars1 = ax1.bar(cluster_labels, percent_total, color=['black', 'blue', 'green', 'red'])
    for bar, count, percent in zip(bars1, num_curves_in_clusters, percent_total):
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{percent:.2f}% ({count})', ha='center', va='bottom')

    ax1.set_xlabel('Clusters')
    ax1.set_ylabel('Percentage of Total Curves (%)')
    ax1.set_title('Control')
    ax1.set_ylim(0, 80)

    # Second bar plot
    bars2 = ax2.bar(cluster_labels_no_0, percent_total_no_0, color=['blue', 'green', 'red'])
    for bar, count, percent in zip(bars2, num_curves_in_clusters_no_0, percent_total_no_0):
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{percent:.2f}% ({count})', ha='center', va='bottom')

    ax2.set_xlabel('Clusters')
    ax2.set_ylabel('Percentage of Non-Cluster 0 Curves (%)')
    ax2.set_title('Control (Excluding Initial Cluster 0)')
    ax2.set_ylim(0, 60)

    output_folder = os.path.join("Result_sampling", folder_name)
    os.makedirs(output_folder, exist_ok=True)
    file_path = os.path.join(output_folder, "cluster_percentages.png")

    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()
    return(percent_total)
    #plt.show()

def calculate_mean_radii(row):
    radii = np.array(row['radii'])
    mask = np.array(row['clean_peak_indices'])
    filtered_radii = radii[mask]
    return np.nanmean(filtered_radii)

def cluster_data(original_array, initial_centers=None, new_centers=None, random_seed=42, scaler=None, umap_model=None, reference = True, keep = 0, n_neighbors=15, min_dist=0.1, n_components=2, metric = 'euclidean'):

    # Scale the data
    if scaler is None:
        scaler = StandardScaler()
        scaled_array = scaler.fit_transform(original_array)
        if reference:
            joblib.dump(scaler, 'control_scaler_referece.pkl')
    else:
        scaled_array = scaler.transform(original_array)

    # UMAP embedding
    if umap_model is None:
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, n_components=2, metric= metric, random_state=random_seed)
        embedding = reducer.fit_transform(scaled_array)
        if reference:
            joblib.dump(reducer, 'control_umap_model_referece.pkl')
    else:
        
        reducer = umap_model
        embedding = reducer.transform(scaled_array)

    # Perform initial clustering using UMAP embedding as initial positions for KMeans

    if initial_centers is None:
        kmeans_initial = KMeans(n_clusters=2, random_state=random_seed, init='k-means++')
        initial_cluster_clusters = kmeans_initial.fit_predict(embedding)
        initial_centers = kmeans_initial.cluster_centers_
    else:
        initial_cluster_clusters = assign_clusters_by_centers(embedding, initial_centers)


    # Filter the data to keep only points in cluster "1"
    cluster_1_indices = np.where(initial_cluster_clusters == keep)[0]
    subset_scaled_array = scaled_array[cluster_1_indices]
    subset_original_array = original_array[cluster_1_indices]
    subset_embedding = embedding[cluster_1_indices]

    # Perform new clustering on the subset data with 3 clusters using UMAP embedding
    if new_centers is None:
        kmeans_new = KMeans(n_clusters=3, random_state=random_seed, init='k-means++')
        new_cluster_clusters = kmeans_new.fit_predict(subset_embedding)
        new_centers = kmeans_new.cluster_centers_
    else:
        new_cluster_clusters = assign_clusters_by_centers(subset_embedding, new_centers)


    # Create a new array for the full embedding with sub-cluster labels
    full_cluster_labels = np.full_like(initial_cluster_clusters, fill_value=0)  # Default to grey for initial cluster 0
    full_cluster_labels[cluster_1_indices] = new_cluster_clusters + 1  # Ensure sub-clusters start from 1

    if reference:
        joblib.dump(initial_centers, 'initial_centers_referece.pkl')
        joblib.dump(new_centers, 'new_centers_referece.pkl')

    return embedding, full_cluster_labels, initial_centers, new_centers, new_cluster_clusters

def Analyse(raw_data, folder_name, reference_dir=None):

    condition_info = raw_data.FileName.iloc[0].split('\\')[-3:-1]
    # Create the file name from the condition_info list
    condition_name = "_".join(condition_info)

    keep=1
    raw_data.rename(columns={'Least_Squares_Center_Intensity': 'Intensities'}, inplace=True)
    raw_data.rename(columns={'Least_Squares_Center_Area': 'Areas'}, inplace=True)
    raw_data['der'] = 1
    raw_data["der"] = raw_data.apply(calculate_derivative, axis=1)
    

    indices_to_drop = raw_data[raw_data['Least_Squares_Radius'] > 60].index
    
    raw_data = raw_data.drop(indices_to_drop)
    
    indices_to_drop = raw_data[raw_data['CluserSize'] < 100].index

    raw_data = raw_data.drop(indices_to_drop)


    raw_array = np.vstack(replace_nan_in_arrays(raw_data.der))
    raw_array_copy = raw_array.copy()

    reference_dir = Path(reference_dir) if reference_dir is not None else Path.cwd() / 'reference_models'

    reducer = joblib.load(reference_dir / 'control_umap_model_referece.pkl')
    scaler = joblib.load(reference_dir / 'control_scaler_referece.pkl')

    initial_centers = joblib.load(reference_dir / 'initial_centers_referece.pkl')
    new_centers = joblib.load(reference_dir / 'new_centers_referece.pkl')
        
    raw_embedding, raw_full_cluster_labels, raw_initial_centers, raw_new_centers, raw_new_cluster_clusters = cluster_data(raw_array_copy,  initial_centers=initial_centers, new_centers=new_centers, scaler=scaler, umap_model=reducer, reference=False,  keep= keep)

    plot_umap_clustered_data(raw_array_copy, raw_embedding, raw_full_cluster_labels, raw_initial_centers, raw_new_centers, raw_new_cluster_clusters, folder_name)
    percentages = plot_cluster_percentages(raw_array_copy, raw_full_cluster_labels, folder_name)
    raw_data['Cluster'] = raw_full_cluster_labels

    return(condition_name, percentages, len(raw_data), raw_data)

def CompareConditions_violin(df_results_complex, column):
    df_results_complex[['condition', 'sub_condition']] = df_results_complex['condition_name'].str.split('_', expand=True)

    df_melted = df_results_complex.melt(id_vars=['condition', 'sub_condition'], value_vars=[column], 
                        var_name='Columns', value_name='Values')

    plt.figure(figsize=(10, 6))
    sns.violinplot(x='condition', y='Values', data=df_melted, inner=None, color='lightgrey')
    ax = sns.stripplot(x='condition', y='Values', data=df_melted, jitter=True, color='blue')

    for i in range(df_melted.shape[0]):
        plt.text(x=ax.get_xticks()[list(df_melted['condition'].unique()).index(df_melted['condition'][i])], 
                y=df_melted['Values'][i], s=df_melted['sub_condition'][i], 
                color='black', ha='center', va='bottom', fontsize=8)

    means = df_results_complex.groupby('condition')[column].mean()
    stds = df_results_complex.groupby('condition')[column].std()
    print(means)
    for col in means.index:
        plt.errorbar(col, means[col], yerr=stds[col], fmt='o', color='red', capsize=5)

    plt.ylabel(f'{column}')
    plt.xlabel('')

    data_by_condition = [df_results_complex[df_results_complex['condition'] == cond][column].values for cond in df_results_complex['condition'].unique()]
    stat, p_value = kruskal(*data_by_condition)

    pairs = list(itertools.combinations(df_results_complex['condition'].unique(), 2))
    p_values = []
    for pair in pairs:

        cond1_name = df_results_complex[df_results_complex['condition'] == pair[0]][column]
        cond2_name = df_results_complex[df_results_complex['condition'] == pair[1]][column]
        stat, p = mannwhitneyu(cond1_name, cond2_name)
        p_values.append(p)

    x1, x2, x3 = 0, 1, 2
    
    y_max = df_results_complex[column].max()
    y_min = df_results_complex[column].min()
    y_range = y_max - y_min
    scaling_factor = y_range

    h = 0.04 * scaling_factor*2
    initial_y = y_max + 0.1 * scaling_factor*2
    col = 'k'
    

    def get_significance_marker(p):
        if p < 0.001:
            return '***'
        elif p < 0.01:
            return '**'
        elif p < 0.05:
            return '*'
        else:
            return 'ns'

    y = initial_y

    for (cond1_name, cond2_name), p in zip(pairs, p_values):
        idx1 = list(df_results_complex['condition'].unique()).index(cond1_name)
        idx2 = list(df_results_complex['condition'].unique()).index(cond2_name)
        
        marker = get_significance_marker(p)
        plt.plot([idx1, idx1, idx2, idx2], [y+ h/2, y + h, y + h, y], lw=1.5, c=col)
        plt.text((idx1 + idx2) * .5, y + h, f" {marker} (p={p:.3f})", ha='center', va='bottom', color=col)
       
    
        y += h + 0.05 * scaling_factor
    print(means)
    plt.show()

def apply_mask(arr, mask):
    return [x for x, m in zip(arr, mask) if m]

def compute_expectation_radius(df, column='der', smooth_window=5, 
                               min_total_intensity=0, min_index=0, max_index=None):
    intensities = np.stack(df[column].values)  # shape: (n_rows, n_points)

    # optional smoothing
    if smooth_window is not None and smooth_window > 1:
        smoothed = []
        for row in intensities:
            s = pd.Series(row).rolling(window=smooth_window, center=True, min_periods=1).mean()
            smoothed.append(s.to_numpy())
        intensities = np.vstack(smoothed)

    # crop to the requested index range
    intensities = intensities[:, min_index:max_index]

    # indices need to reflect the actual slice (min_index ... max_index-1)
    indices = np.arange(min_index, min_index + intensities.shape[1])

    total_intensity = intensities.sum(axis=1)
    weighted_sum = (intensities * indices).sum(axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        expectation = np.where(total_intensity >= min_total_intensity,
                               weighted_sum / total_intensity,
                               np.nan)

    return expectation