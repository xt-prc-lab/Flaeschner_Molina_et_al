import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import pandas as pd
import os
import re

def find_files_with_pattern(directory='.', pattern=r'C\d{2}_F1\.tif'):
    """
    Finds all filenames in the specified directory (or current directory by default) that match the specified regex pattern.
    
    Parameters:
        directory (str): The directory to search in. Defaults to the current working directory.
        pattern (str): The regex pattern to search for in filenames. Defaults to "CXX_F1.tif".
    
    Returns:
        list: A list of filenames that match the specified pattern.
    """
    matching_files = []
    
    # Compile the regex pattern
    regex = re.compile(pattern)
    
    # Iterate over all files in the specified directory
    for root, _, files in os.walk(directory):
        for file in files:
            if regex.search(file):
                matching_files.append(os.path.join(root, file))
    
    return matching_files


def analyze_image(image_path, threshold_value=40, max_value=255, blockSize=111, C=10, eps=30, min_samples=400, radii=np.arange(1, 70)):
    # Extract the base name of the file
    base_filename = os.path.basename(image_path)
    filename_without_extension = os.path.splitext(base_filename)[0]

    image = cv2.imread(image_path)
    
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary_image_single_threshold = cv2.threshold(gray_image, threshold_value, max_value, cv2.THRESH_BINARY)
    
    binary_image = cv2.adaptiveThreshold(
        gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, blockSize, C
    )
    
    binary_image = cv2.bitwise_not(binary_image)
    
    fig, ax = plt.subplots(figsize=(20, 20))
    ax.imshow(binary_image, cmap='gray')
    plot_filename = f"{filename_without_extension}_after_melting.png"
    plt.savefig(plot_filename)
    print("I have printed")
    plt.close()

    # Perform DBSCAN clustering
    coords = np.column_stack(np.where(binary_image > 0))
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(coords)
    
    # Initialize the DataFrame to hold the results
    results = []
    
    # Precompute the unique cluster labels (excluding noise)
    unique_clusters = np.unique(clusters)
    unique_clusters = unique_clusters[unique_clusters != -1]
    
    # Create a grid of coordinates for the image
    y, x = np.indices(binary_image_single_threshold.shape)
    
    # Loop over each cluster
    for label in unique_clusters:
        mask = clusters == label
        centroid = coords[mask].mean(axis=0).astype(int)
        
        # Compute distance from centroid for all points
        distances = np.sqrt((x - centroid[1])**2 + (y - centroid[0])**2)
        
        # Compute intensity sums for each radius
        intensity_sums = []
        area_sums = []
        
        for radius in radii:
            region_mask = distances <= radius
            intensity_sum = binary_image_single_threshold_counting[region_mask].sum()
            intensity_sums.append(intensity_sum)
            area_sums.append(region_mask.sum())
        

        # Append results to the DataFrame
        results.append({
            'Filename': base_filename,
            'Cluster': label,
            'Centroid_X': centroid[1],
            'Centroid_Y': centroid[0],
            'Intensities': intensity_sums,
            'Areas': area_sums,
        })
    
    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)
    
    # Plotting the clusters and centroids
    cluster_numbers = {}
    fig, ax = plt.subplots(figsize=(20, 20))
    ax.imshow(gray_image, cmap='gray')
    ax.set_title(f'Clusters Identified by DBSCAN and Circles Drawn - {base_filename}')
    ax.axis('off')
    
    for label in unique_clusters:
        if label == -1:
            continue
        
        mask = clusters == label
        centroid = coords[mask].mean(axis=0).astype(int)
        
        # Draw circles around the centroid
        circle = plt.Circle((centroid[1], centroid[0]), radii[-1], color='red', fill=False)
        ax.add_patch(circle)
        circle = plt.Circle((centroid[1], centroid[0]), radii[-1] / 2, color='red', fill=False)
        ax.add_patch(circle)
        
        # Plot the centroid
        ax.plot(centroid[1], centroid[0], 'ro', markersize=1)
        
        # Annotate the clusters with their number
        cluster_number = len(cluster_numbers)
        ax.annotate(str(cluster_number), (centroid[1], centroid[0]),
                    textcoords="offset points", xytext=(20, 10), ha='center', color='red')
        cluster_numbers[label] = cluster_number
    
    # Save the plot
    plot_filename = f"{filename_without_extension}_cluster_plot.png"
    plt.savefig(plot_filename)
    plt.close()

    return results_df




def analyze_image_new(image_path, threshold_value=1, max_value=255, blockSize=111, C=10, eps=35, min_samples=700, radii=np.arange(1, 70)):
    # Extract the base name of the file
    base_filename = os.path.basename(image_path)
    filename_without_extension = os.path.splitext(base_filename)[0]
    A = 50
    # Load the image
    image = cv2.imread(image_path)

    _, image_thresholded = cv2.threshold(image, threshold_value, max_value, cv2.THRESH_BINARY)

    gray_image_for_counting = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   
    gray_image_for_counting = gray_image_for_counting[A:-A, A:-A]

    _, binary_image_single_threshold_counting = cv2.threshold(gray_image_for_counting, threshold_value, max_value, cv2.THRESH_BINARY)
    
    # Convert to grayscale
    gray_image = cv2.cvtColor(image_thresholded, cv2.COLOR_BGR2GRAY)

    gray_image = gray_image[A:-A, A:-A]

    BLUR = 41
    blurred_image = cv2.GaussianBlur(gray_image, (BLUR, BLUR), 0)
    kernel = np.ones((5, 5), np.uint8)
    opened_image = cv2.morphologyEx(blurred_image, cv2.MORPH_OPEN, kernel, iterations=2)
    _, binary_image_corrected = cv2.threshold(opened_image, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((20, 20), np.uint8)
    binary_image_corrected = cv2.erode(binary_image_corrected, kernel, iterations=1)

    binary_image = binary_image_corrected
    
    fig, ax = plt.subplots(figsize=(20, 20))
    ax.imshow(binary_image, cmap='gray')
    plot_filename = f"{filename_without_extension}_after_melting.png"
    plt.savefig(plot_filename)
    plt.close()

    # Perform DBSCAN clustering
    coords = np.column_stack(np.where(binary_image > 0))
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(coords)
    
    # Initialize the DataFrame to hold the results
    results = []
    
    # Precompute the unique cluster labels (excluding noise)
    unique_clusters = np.unique(clusters)
    unique_clusters = unique_clusters[unique_clusters != -1]
    
    # Create a grid of coordinates for the image
    y, x = np.indices(binary_image_single_threshold_counting.shape)
    
    # Loop over each cluster
    for label in unique_clusters:
        mask = clusters == label
        centroid = coords[mask].mean(axis=0).astype(int)
        
        # Compute distance from centroid for all points
        distances = np.sqrt((x - centroid[1])**2 + (y - centroid[0])**2)
        
        # Compute intensity sums for each radius
        intensity_sums = []
        area_sums = []
        
        for radius in radii:
            region_mask = distances <= radius
            intensity_sum = binary_image_single_threshold_counting[region_mask].sum()
            intensity_sums.append(intensity_sum)
            area_sums.append(region_mask.sum())
    
        # Append results to the DataFrame
        results.append({
            'Filename': base_filename,
            'Cluster': label,
            'Centroid_X': centroid[1],
            'Centroid_Y': centroid[0],
            'Intensities': intensity_sums,
            'Areas': area_sums,
        })
    
    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)
    
    # Plotting the clusters and centroids
    cluster_numbers = {}
    fig, ax = plt.subplots(figsize=(20, 20))
    ax.imshow(gray_image, cmap='gray')
    ax.set_title(f'Clusters Identified by DBSCAN and Circles Drawn - {base_filename}')
    ax.axis('off')
    
    for label in unique_clusters:
        if label == -1:
            continue
        
        mask = clusters == label
        centroid = coords[mask].mean(axis=0).astype(int)
        
        # Draw circles around the centroid
        circle = plt.Circle((centroid[1], centroid[0]), radii[-1], color='red', fill=False)
        ax.add_patch(circle)
        circle = plt.Circle((centroid[1], centroid[0]), radii[-1] / 2, color='red', fill=False)
        ax.add_patch(circle)
        
        # Plot the centroid
        ax.plot(centroid[1], centroid[0], 'ro', markersize=1)
        
        # Annotate the clusters with their number
        cluster_number = len(cluster_numbers)
        ax.annotate(str(cluster_number), (centroid[1], centroid[0]),
                    textcoords="offset points", xytext=(20, 10), ha='center', color='red')
        cluster_numbers[label] = cluster_number
    
    # Save the plot
    plot_filename = f"{filename_without_extension}_cluster_plot.png"
    plt.savefig(plot_filename)
    plt.close()

    return results_df

def dummy_function(file_path):
    return 1