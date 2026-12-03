import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
import plotly.graph_objs as go
import plotly.offline as pyo
import re
import open3d as o3d
from scipy.spatial import KDTree
import os

##################################################################################################################
############################################### Image Processing #################################################
##################################################################################################################

def update_dataframe(df, cluster_number, least_squares_center, intensity_area_df):

    df.at[cluster_number, 'Least_Squares_Center_X'] = least_squares_center[0]
    df.at[cluster_number, 'Least_Squares_Center_Y'] = least_squares_center[1]
    df.at[cluster_number, 'Least_Squares_Radius'] = least_squares_center[2]

    for col in ['Least_Squares_Center']:
        df.at[cluster_number, f'{col}_Intensity'] = intensity_area_df[f'{col}_Intensity'].tolist()
        df.at[cluster_number, f'{col}_Area'] = intensity_area_df['Area'].tolist()

def extract_cluster_data(df, cluster_number, diameter=160):
    cluster_pixels = df.loc[cluster_number, 'ClusterPixels']
    cluster_pixels_array = np.array(cluster_pixels)
    cluster_image = cluster_pixels_array.reshape((diameter, diameter))
    return cluster_image

def compute_least_squares_circle(x_indices, y_indices, intensities):
    def calc_R(xc, yc):
        return np.sqrt((x_indices - xc)**2 + (y_indices - yc)**2)

    def algebraic_distance(c):
        Ri = calc_R(*c)
        return Ri - Ri.mean()

    x_m = np.mean(x_indices)
    y_m = np.mean(y_indices)
    initial_guess = [x_m, y_m]

    result = least_squares(algebraic_distance, initial_guess)
    xc, yc = result.x
    R = calc_R(xc, yc).mean()
    return xc, yc, R

def calculate_intensity_area_sums(cluster_image, center, radii):
    diameter = cluster_image.shape[0]
    intensity_sums = []
    area_sums = []
    for radius in radii:
        y, x = np.ogrid[:diameter, :diameter]
        distances = np.sqrt((x - center[0])**2 + (y - center[1])**2)
        region_mask = distances <= radius
        intensity_sum = cluster_image[region_mask].sum()
        area_sum = region_mask.sum()
        intensity_sums.append(intensity_sum)
        area_sums.append(area_sum)
    return intensity_sums, area_sums

def compute_weighted_centroid(cluster_image):
    y_indices, x_indices = np.nonzero(cluster_image)
    intensities = cluster_image[y_indices, x_indices]
    weighted_x = np.sum(x_indices * intensities) / np.sum(intensities)
    weighted_y = np.sum(y_indices * intensities) / np.sum(intensities)
    return weighted_x, weighted_y, x_indices, y_indices, intensities

def process_dataframe(df):
    radii = np.arange(0, 81, 1)
    

    df['Least_Squares_Center_X'] = np.nan
    df['Least_Squares_Center_Y'] = np.nan
    
    intensity_columns = ['Least_Squares_Center_Intensity'] 
    area_columns = ['Least_Squares_Center_Area']
    for col in intensity_columns + area_columns:
        df[col] = None

    for cluster_number in df.index:
        cluster_image = extract_cluster_data(df, cluster_number)

        weighted_x, weighted_y, x_indices, y_indices, intensities = compute_weighted_centroid(cluster_image)

        xc, yc, R = compute_least_squares_circle(x_indices, y_indices, intensities)
        intensity_area_df = pd.DataFrame(index=radii, columns=['Least_Squares_Center_Intensity', 'Area'])

        intensity_sums_ls, area_sums = calculate_intensity_area_sums(cluster_image, (xc, yc), radii)
        intensity_area_df['Least_Squares_Center_Intensity'] = intensity_sums_ls
        intensity_area_df['Area'] = area_sums
        update_dataframe(df, cluster_number, (xc, yc, R), intensity_area_df)

    return df

def load_and_preprocess_image(image_path, crop_size=50):
    base_filename = os.path.basename(image_path)
    filename_without_extension = os.path.splitext(base_filename)[0]
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image_cropped = image[crop_size:-crop_size, crop_size:-crop_size]

    return image_cropped, filename_without_extension

def dilate_image(image, kernel_size=5):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(image, kernel, iterations=1)

def filter_image(image, gray_threshold=40):
    threshold_mask = (image < gray_threshold) & (image != 0)
    filtered_image = np.zeros_like(image)
    filtered_image[~threshold_mask] = image[~threshold_mask]
    return filtered_image

def blur_and_binarize_image(image, blur_kernel_size=(91, 91)):
    blurred = cv2.GaussianBlur(image, blur_kernel_size, 0)
    _, binary_image = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_image

def clean_image(binary_image, kernel_size_open=(15, 15), kernel_size_dilate=(5, 5)):
    kernel_open = np.ones(kernel_size_open, np.uint8)
    kernel_dilate = np.ones(kernel_size_dilate, np.uint8)
    cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel_open, iterations=2)
    dilated = cv2.dilate(cleaned, kernel_dilate, iterations=1)
    return dilated

def get_connected_components(image):
    num_labels, labels_im = cv2.connectedComponents(image)
    return num_labels, labels_im

def filter_components(labels_im, num_labels, min_size=1700, max_size=16000):
    sizes = np.bincount(labels_im.ravel())
    
    valid_labels = np.where((sizes >= min_size) & (sizes <= max_size))[0]
    valid_mask = np.isin(labels_im, valid_labels)
    filtered_image = np.zeros_like(labels_im, dtype=np.uint8)
    filtered_image[valid_mask] = 255

    return sizes, filtered_image, valid_labels

def get_centroids(labels_im, valid_labels):
    centroids = []
    for label in valid_labels :
        mask = labels_im == label
        M = cv2.moments(mask.astype(np.uint8))

        if M['m00'] != 0:
            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])
            centroids.append((cX, cY))

    return centroids

def merge_clusters(centroids, image_path, dist_threshold=80, radius=80, min_cluster_size=110, image=None,):
    if 2 > len(centroids):
        centroids = [(0,0),(1,1)]
        
    Z = linkage(centroids, method='single')
    cluster_labels = fcluster(Z, t=dist_threshold, criterion='distance')
    merged_centroids = []
    merged_sizes = []
    pore_data = []


    for cluster_label in np.unique(cluster_labels):
        
        cluster_points = np.array([centroids[i] for i in range(len(centroids)) if cluster_labels[i] == cluster_label])
        new_cX = int(np.mean(cluster_points[:, 0]))
        new_cY = int(np.mean(cluster_points[:, 1]))
        
        
        mask = np.zeros_like(image, dtype=np.uint8)
        cv2.circle(mask, (new_cX, new_cY), radius, 255, -1)

        cluster_pixels = image[mask == 255]

        cluster_size = int(np.sum(cluster_pixels) / 1000)
        cluster_image = image[new_cY-radius:new_cY+radius, new_cX-radius:new_cX+radius]
            
        if cluster_size >= 10 and cluster_image.size == 4*radius*radius:
            merged_centroids.append((new_cX, new_cY))
            merged_sizes.append(cluster_size)
                
            cluster_pixels_list = cluster_image.tolist()
            pore_data.append([image_path, new_cX, new_cY, cluster_size, cluster_pixels_list])

    return merged_centroids, merged_sizes, pore_data

def annotate_image(image, centroids, sizes, radius=80):
    
    image_with_centroids = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    font_scale = 1
    font_thickness = 2

    for idx, (cX, cY) in enumerate(centroids):
        cv2.circle(image_with_centroids, (cX, cY), radius, (0, 255, 0), 2)
        cv2.circle(image_with_centroids, (cX, cY), 5, (0, 0, 255), -1)
        text = f'#{idx} ({sizes[idx]})'
        cv2.putText(image_with_centroids, text, (cX - 50, cY - 100), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
    
    return image_with_centroids

##################################################################################################################
############################################### Z - ANALYSIS #################################################
##################################################################################################################

def modify_path(file_path):
    path_parts = file_path.split(os.sep)
    folder_name = path_parts[-2]
    new_folder_name = folder_name + '_z'
    path_parts[-2] = new_folder_name
    new_file_path = os.sep.join(path_parts)
    
    return new_file_path

def crop_and_display_image(image, cx, cy, margin=80, display = True):
    cropped_image = image[cy-margin:cy+margin, cx-margin:cx+margin]
    
    if display:
        plt.imshow(cropped_image)
        plt.show()
    return(cropped_image)

def filter_xyz_values(image, xy_scaling=1, z_scaling=900/255, sigma_dev=1):
    non_zero_coordinates = np.nonzero(image)
    non_zero_values = image[non_zero_coordinates]
    
    points_3d = np.vstack((non_zero_coordinates[0] * xy_scaling, non_zero_coordinates[1] * xy_scaling, non_zero_values * z_scaling)).T
    
    # Filtering z values
    z_values = points_3d[:, 2]
    z_mean = np.nanmean(z_values)
    z_std = np.std(z_values)
    
    z_lower_bound = z_mean - sigma_dev * z_std
    z_upper_bound = z_mean + sigma_dev * z_std
    
    # Filtering x values
    x_values = points_3d[:, 0]
    x_mean = np.nanmean(x_values)
    x_std = np.std(x_values)
    
    x_lower_bound = x_mean - 2*sigma_dev * x_std
    x_upper_bound = x_mean + 2*sigma_dev * x_std
    
    # Filtering y values
    y_values = points_3d[:, 1]
    y_mean = np.nanmean(y_values)
    y_std = np.std(y_values)
    
    y_lower_bound = y_mean - 2*sigma_dev * y_std
    y_upper_bound = y_mean + 2*sigma_dev * y_std
    
    # Apply the filters
    valid_indices = np.where(
        (z_values >= z_lower_bound) & (z_values <= z_upper_bound) &
        (x_values >= x_lower_bound) & (x_values <= x_upper_bound) &
        (y_values >= y_lower_bound) & (y_values <= y_upper_bound)
    )
    
    filtered_points_3d = points_3d[valid_indices]
    
    # Calculate means and centered points
    points_mean = points_3d.mean(axis=0)
    points_centered = points_3d - points_mean
    
    filtered_points_mean = filtered_points_3d.mean(axis=0)
    filtered_points_centered = filtered_points_3d - filtered_points_mean
    
    return {
        'z_values': z_values,
        'filtered_z_values': z_values[valid_indices],
        'x_values': x_values,
        'filtered_x_values': x_values[valid_indices],
        'y_values': y_values,
        'filtered_y_values': y_values[valid_indices],
        'points_mean': points_mean,
        'points_centered': points_centered,
        'filtered_points_mean': filtered_points_mean,
        'filtered_points_centered': filtered_points_centered
    }

def angle_calc(filtered_points_centered, filtered_points_mean, result_name, plotting):

    filtered_points_3d = filtered_points_centered + filtered_points_mean

    origin = np.mean(filtered_points_3d, axis=0)
    z_axis = np.array([0, 0, 1])

    hull = ConvexHull(filtered_points_3d)
    vertices = filtered_points_3d[hull.vertices]

            
    eigenvalues, eigenvectors = np.linalg.eig(calculate_inertia_tensor(vertices-filtered_points_mean))
    angles_hull = [np.arccos(np.clip(np.abs(np.dot(eigenvectors[:, i], z_axis)), -1.0, 1.0)) for i in range(3)]
    min_hull_angle = np.min(angles_hull)

    eigenvalues_PCA, eigenvectors_PCA = calculate_pca(filtered_points_centered)
    angles =  [np.arccos(np.clip(np.abs(np.dot(eigenvectors_PCA[:, i], z_axis)), -1.0, 1.0)) for i in range(3)]
    min_angle = np.min(angles)

    hull_angle_deg = smallest_degree_angle(min_hull_angle)
    pca_angle_deg = smallest_degree_angle(min_angle)

    
    if plotting:
        vectors_PCA = []
        for i in range(3):
            eigenvector_PCA = eigenvectors_PCA[:, i]
            eigenvector_PCA_scaled = eigenvector_PCA * eigenvalues_PCA[i]
            min_anlge_index = np.argmin(angles)

            color = 'red' if i == min_anlge_index else 'black'
            
            X = [origin[0], origin[0] + eigenvector_PCA_scaled[0]]
            Y = [origin[1], origin[1] + eigenvector_PCA_scaled[1]]
            Z = [origin[2], origin[2] + eigenvector_PCA_scaled[2]]

            vectors_PCA.append(go.Scatter3d(
                x=X,
                y=Y,
                z=Z,
                mode='lines+text',  # Include 'text' for annotations
                line=dict(width=5, color=color, dash='dash'),
                textposition="top right",
                hoverinfo='text+name',  # Show text and name on hover
                name=f'PCA vec {i+1}'
        ))

        vectors = []
        for i in range(3):
            eigenvector = eigenvectors[:, i]
            eigenvector_scaled = eigenvector * np.sqrt(eigenvalues[i])
            min_angle_index = np.argmin(angles_hull)

            color = 'red' if i == min_angle_index else 'black'
            
            vectors.append(go.Scatter3d(
                x=[origin[0], origin[0] + eigenvector_scaled[0]],
                y=[origin[1], origin[1] + eigenvector_scaled[1]],
                z=[origin[2], origin[2] + eigenvector_scaled[2]],
                mode='lines',
                line=dict(width=5, color=color),
                name=f'Conv. Hull Eig. Vec {i+1}'
                ))
            
        mesh = go.Mesh3d(
        x=filtered_points_3d[:, 0], y=filtered_points_3d[:, 1], z=filtered_points_3d[:, 2],
        i=hull.simplices[:, 0],
        j=hull.simplices[:, 1],
        k=hull.simplices[:, 2],
        color='rgba(255, 0, 0, 0.5)',
        opacity=0.50
        )

        scatter = go.Scatter3d(
        name= 'Nup 62 Data',
        x=filtered_points_3d[:, 0],
        y=filtered_points_3d[:, 1],
        z=filtered_points_3d[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=filtered_points_3d[:, 2],
            colorscale='Viridis',
            opacity=0.8
                    )
        )

        max_distance = np.max(np.linalg.norm(filtered_points_3d - origin, axis=1))
        axis_range = [[origin[i] - max_distance, origin[i] + max_distance] for i in range(3)]

        layout = go.Layout(
            title='Filtered 3D Point Cloud',
            scene=dict(
                xaxis=dict(title='X', range=axis_range[0]),
                yaxis=dict(title='Y', range=axis_range[1]),
                zaxis=dict(title='Z', range=axis_range[2]),
                camera=dict( eye=dict(x=1.5, y=1.5, z=1.5)),
                aspectmode='cube'
            )
        )

        fig = go.Figure(data=[scatter, mesh] + vectors_PCA + vectors, layout=layout)
        fig.update_layout(
            height = 800,  # Increase the height of the plot
            width = 800,   # Increase the width of the plot
            title=f'Point Cloud - Hull Angle: {hull_angle_deg:.2f}°, PCA Angle: {pca_angle_deg:.2f}°'

        )

        plot_path = f"{result_name}.html"
        pyo.plot(fig, filename=plot_path, auto_open=False)

    return(hull_angle_deg, pca_angle_deg)

def smallest_degree_angle(radian_angle):
    degree_angle = np.rad2deg(radian_angle)
    if degree_angle > 90:
        degree_angle = 180 - degree_angle
    return degree_angle

def calculate_inertia_tensor(points):
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    I_xx = np.sum(y**2 + z**2)
    I_yy = np.sum(x**2 + z**2)
    I_zz = np.sum(x**2 + y**2)
    I_xy = -np.sum(x * y)
    I_xz = -np.sum(x * z)
    I_yz = -np.sum(y * z)
    
    inertia_tensor = np.array([
        [I_xx, I_xy, I_xz],
        [I_xy, I_yy, I_yz],
        [I_xz, I_yz, I_zz]
    ])
    
    return inertia_tensor

def calculate_pca(centered_points):
  
    covariance_matrix = np.cov(centered_points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    
    return eigenvalues, eigenvectors

##################################################################################################################
############################################### TILE - PROCESSING #################################################
##################################################################################################################

def sort_coordinates(coords):
    # Sort the coordinates first by x (ascending) then by y (ascending)
    sorted_coords = sorted(coords, key=lambda coord: (coord[0], coord[1]))
    return sorted_coords

def sort_coordinates_with_bins(coords, tolerance=5):
    # Convert list of tuples to a numpy array for easier manipulation
    coords_array = np.array(coords)
    
    # Get the unique x bins using tolerance
    min_x = coords_array[:, 0].min()
    bins = np.floor((coords_array[:, 0] - min_x) / tolerance).astype(int)
    
    # Combine bins and y values for sorting
    combined = np.column_stack((bins, coords_array[:, 1], coords_array))
    
    # Sort by bins (ascending) then by y (ascending)
    sorted_combined = combined[np.lexsort((combined[:, 1], combined[:, 0]))]
    
    # Extract sorted coordinates
    sorted_coords = sorted_combined[:, 2:].tolist()
    
    return sorted_coords

def crop_screenshot(image_path, color = True):
    if color:
        Origninal_image = cv2.imread(image_path)
    else:
        Origninal_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
    center_x, center_y = 220, 690  # Example central point
    x_pixels = 160  # Number of pixels to maintain to the left and right
    y_pixels = 160  # Number of pixels to maintain to the top and bottom
    
    #center_x, center_y = 330, 1000  # Example central point
    #x_pixels = 210  # Number of pixels to maintain to the left and right
    #y_pixels = 230  # Number of pixels to maintain to the top and bottom

    start_x = max(center_x - x_pixels, 0)
    end_x = min(center_x + x_pixels, Origninal_image.shape[1])
    start_y = max(center_y - y_pixels, 0)
    end_y = min(center_y + y_pixels, Origninal_image.shape[0])

    cropped_image = Origninal_image[start_y:end_y, start_x:end_x].copy()

    return(cropped_image)

def find_ellipse(image, ex_contours, path):

    mask = generate_contour_mask(image, ex_contours)
    image = image * mask

    threshold = np.percentile(image, 100.0)
    image[image >= threshold] = 0

    blurred_image = cv2.GaussianBlur(image, (15, 15), 0).copy()
    thres = int(np.max(blurred_image)/6.5)
    _, thresholded_image = cv2.threshold(blurred_image, thres, 255, cv2.THRESH_BINARY)
    _, contours, _ = cv2.findContours(thresholded_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if len(largest_contour) >= 5:  # Minimum of 5 points needed to fit ellipse
            ellipse = cv2.fitEllipse(largest_contour)
            # Draw the ellipse on the original image
            cropped_image_with_circle = image.copy()
            cv2.ellipse(cropped_image_with_circle, ellipse, (255, 255, 255), 2)  # Draw in green

    saving = os.path.join(path, 'ellipse.png')
    
    plt.figure(figsize=(10, 10))
    plt.imshow(cropped_image_with_circle)  # Convert BGR to RGB for displaying in matplotlib
    plt.title('Fitted Ellipse on Cropped Image')
    plt.axis('off')
    plt.savefig(saving)
    plt.close()
    return(ellipse)

def find_ellipse(image, ex_contours, path):

    mask = generate_contour_mask(image, ex_contours)
    image = image * mask

    threshold = np.percentile(image, 99.9)
    image[image >= threshold] = 0

    blurred_image = cv2.GaussianBlur(image, (15, 15), 0).copy()
    thres = int(np.max(blurred_image)/7)
    _, thresholded_image = cv2.threshold(blurred_image, thres, 255, cv2.THRESH_BINARY)
    _, contours, _ = cv2.findContours(thresholded_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # default in case no ellipse is found (prevents NameError on plotting)
    cropped_image_with_circle = image.copy()
    ellipse = None

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if len(largest_contour) >= 5:  # Minimum of 5 points needed to fit ellipse
            ellipse = cv2.fitEllipse(largest_contour)

            # Draw the ellipse on the original image
            cropped_image_with_circle = image.copy()
            cv2.ellipse(cropped_image_with_circle, ellipse, (255, 255, 255), 2)  # Draw in white

    saving = os.path.join(path, 'ellipse.png')
    plt.figure(figsize=(10, 10))
    plt.imshow(cropped_image_with_circle)
    plt.title('Fitted Ellipse on Cropped Image')
    plt.axis('off')
    plt.savefig(saving)
    plt.close()
    return ellipse


def create_binary_mask(image, largest_contour):
    mask = np.zeros(image.shape[:2], dtype=np.uint8)  # Create a black mask of the same size as the image
    if largest_contour is not None:
        cv2.drawContours(mask, [largest_contour], -1, (1), thickness=cv2.FILLED)  # Fill the largest contour with 1
    return mask

def find_and_shift_extreme_points(points, direction='right', tolerance=0.0, filter_tolerance=0.1):
    if not points:
        return []
    
    if direction == 'centered':
        return []

    elif direction == 'right':
        extreme_value = max(x for x, y in points)
        threshold = extreme_value * (1 - tolerance)
        extreme_points = [point for point in points if point[0] >= threshold]

        # Calculate the average x-distance between filtered points
        x_distances = [abs(points[i][0] - points[i-1][0]) for i in range(1, len(points))]
        x_distances = [x for x in x_distances if x < 1.1 * np.min(x_distances)]

        avg_x_distance = sum(x_distances) / len(x_distances)

        # Shift the extreme points to the right by the average x-distance
        shifted_points = [(x + avg_x_distance, y) for x, y in extreme_points]
        return shifted_points

    elif direction == 'left':
        extreme_value = min(x for x, y in points)
        threshold = extreme_value * (1 + tolerance)
        extreme_points = [point for point in points if point[0] <= threshold]

        # Calculate the average x-distance between filtered points
        x_distances = [abs(points[i][0] - points[i-1][0]) for i in range(1, len(points))]
        x_distances = [x for x in x_distances if x < 1.1 * np.min(x_distances)]

        avg_x_distance = sum(x_distances) / len(x_distances)

        # Shift the extreme points to the left by the average x-distance
        shifted_points = [(x - avg_x_distance, y) for x, y in extreme_points]
        return shifted_points

    elif direction == 'bottom':
        extreme_value = max(y for x, y in points)
        threshold = extreme_value * (1 - tolerance)
        extreme_points = [point for point in points if point[1] >= threshold]

        # Calculate the average y-distance between filtered points
        y_distances = [abs(points[i][1] - points[i-1][1]) for i in range(1, len(points))]
        print(y_distances)
        y_distances = [y for y in y_distances if y > 0.9* np.max(y_distances)]
        print(y_distances)
        avg_y_distance = sum(y_distances) / len(y_distances)

        # Shift the extreme points up by the average y-distance
        shifted_points = [(x, y + avg_y_distance) for x, y in extreme_points]
        return shifted_points

    elif direction == 'top':
        extreme_value = min(y for x, y in points)
        threshold = extreme_value * (1 + tolerance)
        extreme_points = [point for point in points if point[1] <= threshold]

        # Calculate the average y-distance between filtered points
        y_distances = [abs(points[i][1] - points[i-1][1]) for i in range(1, len(points))]
        y_distances = [y for y in y_distances if y > 0.9 * np.max(y_distances)]

        avg_y_distance = sum(y_distances) / len(y_distances)

        # Shift the extreme points down by the average y-distance
        shifted_points = [(x, y - avg_y_distance) for x, y in extreme_points]
        return shifted_points

    else:
        raise ValueError("Direction must be 'left', 'right', 'top', or 'bottom'")


def get_image_centers(cropped_imagew, path, expected_count=None):
    lower_magenta = np.array([150, 0, 150])
    upper_magenta = np.array([255, 150, 255])
    mask = cv2.inRange(cropped_imagew, lower_magenta, upper_magenta)

    # Find contours in the mask
    _, contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    _, external, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers = []
   
    for i, cnt in enumerate(contours):
        # We only want to process internal contours
        if hierarchy[0][i][3] != -1:  # This checks if the contour has a parent
            # Get the moments to calculate the center of the contour
            M = cv2.moments(cnt)
            cv2.drawContours(cropped_imagew, [cnt], -1, (0, 255, 0), 2)  # Green contour with thickness 2

            if M["m00"] != 0:
                center_x = int(M["m10"] / M["m00"])
                center_y = int(M["m01"] / M["m00"])
                centers.append((center_x, center_y))
                # Draw the center on the original image
                cv2.circle(cropped_imagew, (center_x, center_y), 3, (0, 0, 255), -1)

    mask = cv2.inRange(cropped_imagew, lower_magenta, upper_magenta)
    height, width = cropped_imagew.shape[:2]

    regions = {
        "left": mask[:, :width//2],
        "right": mask[:, width//2:],
        "top": mask[:height//2, :],
        "bottom": mask[height//2:, :]
    }

    max_r = max(regions, key=lambda k: np.sum(regions[k]))

    print(np.sum(regions[max_r]))
    if np.sum(regions[max_r]) < 30000: 
        max_r = "centered"  # Default to "centered" if the sum is below the limit

    ex = find_and_shift_extreme_points(centers, direction = max_r,  tolerance= 0.1)
    if ex:
        centers = np.concatenate([centers,ex])

    saving = os.path.join(path, 'tile_centers.png')    
    
    plt.imshow(cv2.cvtColor(cropped_imagew, cv2.COLOR_BGR2RGB))
    plt.scatter([c[0] for c in centers], [c[1] for c in centers], c='red', s=10)  # Red dots for centers
    plt.savefig(saving)
    plt.close()

    return external, centers

def find_files_with_pattern(directory='.', pattern=r'C\d{1,2}_F1\.tif'):
    matching_files = []
    patterns_found = []

    # Compile the regex pattern
    regex = re.compile(pattern)

    # Iterate over all files in the specified directory
    for root, _, files in os.walk(directory):
        for file in files:
            match = regex.search(file)
            if match:
                matching_files.append(os.path.join(root, file))
                
                # Extract the number after "C" and add to patterns_found
                number_after_C = re.search(r'C(\d{1,2})_F1', file)
                if number_after_C:
                    patterns_found.append(number_after_C.group(1))
    
    return matching_files, patterns_found

def generate_paths(base_path):
    # Extract the last folder
    last_folder = os.path.basename(base_path)
    
    # Create the new paths with the desired suffixes
    path_with_grids = os.path.join(base_path, f"{last_folder} w grid.png")
    path_without_grids = os.path.join(base_path, f"{last_folder} w o grid.png")
    if not os.path.exists(path_without_grids):
        path_without_grids = os.path.join(base_path, f"{last_folder} wo grid.png")
    return path_with_grids, path_without_grids

def generate_contour_mask(cropped_image, contours):
    mask = np.zeros_like(cropped_image, dtype=np.uint8)
    cv2.drawContours(mask, contours, -1, 1, thickness=-1)
    return mask

############################################################################################################
########################################## COMBINE IT ALL ##################################################
############################################################################################################

def analyze_image_new(image_path):

    image_cropped, filename_without_extension = load_and_preprocess_image(image_path)
    dilated_image = dilate_image(image_cropped)
    filtered_image = filter_image(dilated_image)
    binary_image = blur_and_binarize_image(filtered_image)
    cleaned_image = clean_image(binary_image)
    num_labels, labels_im = get_connected_components(cleaned_image)
    sizes, filtered_image_final, valid_labels = filter_components(labels_im, num_labels)
    centroids = get_centroids(labels_im, valid_labels)
    merged_centroids, merged_sizes, pore_data = merge_clusters(centroids, image_path, image=filtered_image)
   
    annotated_image = annotate_image(filtered_image, merged_centroids, merged_sizes)
    df = pd.DataFrame(pore_data, columns=['FileName', 'cX', 'cY', 'ClusterSize', 'ClusterPixels'])
    
    directory_path = os.path.dirname(image_path)

  ############# Z-ANALYSIS ############################################
    df['ModifiedFileName'] = df['FileName'].apply(modify_path)
    grouped = df.groupby('ModifiedFileName')

    results_directory = "z_analysis_results"
    results_directory = os.path.join(directory_path, results_directory)

    if not os.path.exists(results_directory):
        os.makedirs(results_directory)

    angles_hull = []
    angles_pca = []
    z_value = []
    z_extend = []

    for file_path, group in grouped:
        image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        image = image[50:-50, 50:-50]
        image[image==255]=0

        for index, row in group.iterrows():

            result_name = f"{results_directory}/{index}"

            cx, cy = row['cX'], row['cY']
            z_crop_image = crop_and_display_image(image, cx, cy, display = False)
            result = filter_xyz_values(z_crop_image, xy_scaling=1, z_scaling=900/255, sigma_dev=1)

            z_values = result['z_values']
            filtered_z_values = result['filtered_z_values']
            
            points_mean = result['points_mean']
            points_centered = result['points_centered']
            
            filtered_points_mean = result['filtered_points_mean']
            filtered_points_centered = result['filtered_points_centered']

            #plot_orig_vs_filter(z_values, filtered_z_values, result_name)
            
            if len(filtered_points_centered) > 10:
                hull_angle_deg, pca_angle_deg = angle_calc(filtered_points_centered, filtered_points_mean, result_name, plotting=False)
                angles_hull.append(hull_angle_deg)
                angles_pca.append(pca_angle_deg)
                z_value.append(np.mean(z_values))
                z_extend.append(np.std(z_values))
            else:
                angles_hull.append(np.nan)
                angles_pca.append(np.nan)
                z_value.append(np.nan)
                z_extend.append(np.nan)

    df["hull_angles"] = angles_hull
    df["pca_angles"] = angles_pca
    df["z_value"] = z_value
    df["z_extend"] = z_extend
    
    df = process_dataframe(df) # here is where least squares fitting
    #df_nn = save_results_and_calculate_derivatives(dt_n)

    plt.figure(figsize=(20, 20))
    plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
    plt.title(f'{filename_without_extension}')
    plot_filename = f"{filename_without_extension}_cluster_plot.png"
    full_image_path = os.path.join(directory_path, plot_filename)

    plt.savefig(full_image_path)
    plt.close()
    return(df)

###############################################################################################################################
###################################### NUCLEUS RECONSTRUCTION AND ANGLE ANALYSIS ##############################################
###############################################################################################################################

def extract_number(file_name):
    match = re.search(r'_C(\d+)_', file_name)
    if match:
        return int(match.group(1))
    return None


#def plot_ellipse_and_data(pore, ellipse_params):
    
    center_x, center_y, (a, b), angle, scale_factor = ellipse_params

    a *= scale_factor / 2
    b *= scale_factor / 2

    # Calculate the area of the ellipse
    ellipse_area = np.pi * a * b

    fig, ax = plt.subplots(figsize=(8, 8))

    theta = np.linspace(0, 2 * np.pi, 100)
    x_ellipse = a * np.cos(theta)
    y_ellipse = b * np.sin(theta)
    
    x_rotated = x_ellipse * np.cos(np.radians(angle)) - y_ellipse * np.sin(np.radians(angle)) + center_x
    y_rotated = x_ellipse * np.sin(np.radians(angle)) + y_ellipse * np.cos(np.radians(angle)) + center_y

    ax.plot(x_rotated, y_rotated, color='r', label='Ellipse')

    def is_inside_ellipse(x, y):
        x_rot = (x - center_x) * np.cos(np.radians(-angle)) - (y - center_y) * np.sin(np.radians(-angle))
        y_rot = (x - center_x) * np.sin(np.radians(-angle)) + (y - center_y) * np.cos(np.radians(-angle))
        return (x_rot**2 / a**2) + (y_rot**2 / b**2) <= 1, x_rot**2 / a**2, y_rot**2 / b**2

    results = pore.apply(lambda row: is_inside_ellipse(row['cX_rel'], row['cY_rel']), axis=1)

    inside_mask, x_rot_squared_over_a_squared, y_rot_squared_over_b_squared = zip(*results)

    inside_mask = np.array(inside_mask)
    x_rot_squared_over_a_squared = list(x_rot_squared_over_a_squared)
    y_rot_squared_over_b_squared = list(y_rot_squared_over_b_squared)

    pore['inside_mask'] = inside_mask
    pore['a_closeness'] = x_rot_squared_over_a_squared
    pore['b_closeness'] = y_rot_squared_over_b_squared

    ax.scatter(pore.loc[~inside_mask, 'cX_rel'], pore.loc[~inside_mask, 'cY_rel'], s=1, color='blue', label='Outside Ellipse')
    ax.scatter(pore.loc[inside_mask, 'cX_rel'], pore.loc[inside_mask, 'cY_rel'], s=1, color='red', label='Inside Ellipse')
    
    ax.scatter(pore['tile_x'], pore['tile_y'], s=10, color='red', label='tile_x and tile_y')
    
    ax.set_title('2D Scatter Plot of cX_rel and cY_rel')
    ax.set_xlabel('cX_rel')
    ax.set_ylabel('cY_rel')

    ax.set_xlim([0, 5000])
    ax.set_ylim([0, 5000])

    ax.invert_yaxis()
    ax.legend()
    plt.show()
    plt.close(fig)

    return pore, ellipse_area


#def plot_ellipse_and_data(pore, ellipse_params, path):

    center_x, center_y, (a, b), angle, scale_factor = ellipse_params

    # Original ellipse parameters
    a *= scale_factor / 2
    b *= scale_factor / 2

    # New ellipse parameters with additional scaling
    new_scale_factor = 1.
    new_a = a * new_scale_factor
    new_b = b * new_scale_factor

    # Calculate the area of the original ellipse
    ellipse_area = np.pi * a * b

    fig, ax = plt.subplots(figsize=(8, 8))

    # Original ellipse points
    theta = np.linspace(0, 2 * np.pi, 200)
    x_ellipse = a * np.cos(theta)
    y_ellipse = b * np.sin(theta)

    x_rotated = x_ellipse * np.cos(np.radians(angle)) - y_ellipse * np.sin(np.radians(angle)) + center_x
    y_rotated = x_ellipse * np.sin(np.radians(angle)) + y_ellipse * np.cos(np.radians(angle)) + center_y

    ax.plot(x_rotated, y_rotated, color='r', label='Original Ellipse')

    # New ellipse points
    x_new_ellipse = new_a * np.cos(theta)
    y_new_ellipse = new_b * np.sin(theta)

    x_new_rotated = x_new_ellipse * np.cos(np.radians(angle)) - y_new_ellipse * np.sin(np.radians(angle)) + center_x
    y_new_rotated = x_new_ellipse * np.sin(np.radians(angle)) + y_new_ellipse * np.cos(np.radians(angle)) + center_y

    # Plot new ellipse
    #ax.plot(x_new_rotated, y_new_rotated, alpha=0.5, color='g', linestyle='--', label='Scaled Ellipse')

    # Generate n=50 equally distributed points around the new ellipse
    num_points = 100
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)  # evenly spaced angles
    x_points = new_a * np.cos(angles)
    y_points = new_b * np.sin(angles)

    x_points_rotated = x_points * np.cos(np.radians(angle)) - y_points * np.sin(np.radians(angle)) + center_x
    y_points_rotated = x_points * np.sin(np.radians(angle)) + y_points * np.cos(np.radians(angle)) + center_y

    # Plot points on the new ellipse
    ax.scatter(x_points_rotated, y_points_rotated, alpha=0.5, color='g', s=4, label='Points on Scaled Ellipse')

    def is_inside_ellipse(x, y):
        x_rot = (x - center_x) * np.cos(np.radians(-angle)) - (y - center_y) * np.sin(np.radians(-angle))
        y_rot = (x - center_x) * np.sin(np.radians(-angle)) + (y - center_y) * np.cos(np.radians(-angle))
        return (x_rot**2 / a**2) + (y_rot**2 / b**2) <= 1, x_rot**2 / a**2, y_rot**2 / b**2

    results = pore.apply(lambda row: is_inside_ellipse(row['cX_rel'], row['cY_rel']), axis=1)

    inside_mask, x_rot_squared_over_a_squared, y_rot_squared_over_b_squared = zip(*results)

    inside_mask = np.array(inside_mask)
    x_rot_squared_over_a_squared = list(x_rot_squared_over_a_squared)
    y_rot_squared_over_b_squared = list(y_rot_squared_over_b_squared)

    pore['inside_mask'] = inside_mask
    pore['a_closeness'] = x_rot_squared_over_a_squared
    pore['b_closeness'] = y_rot_squared_over_b_squared

    ax.scatter(pore.loc[~inside_mask, 'cX_rel'], pore.loc[~inside_mask, 'cY_rel'], s=1, color='blue', label='Outside Ellipse')
    ax.scatter(pore.loc[inside_mask, 'cX_rel'], pore.loc[inside_mask, 'cY_rel'], s=1, color='red', label='Inside Ellipse')
    
    ax.scatter(pore['tile_x'], pore['tile_y'], s=10, color='red', label='tile_x and tile_y')
    
    ax.set_title('2D Scatter Plot of cX_rel and cY_rel')
    ax.set_xlabel('cX_rel')
    ax.set_ylabel('cY_rel')

    ax.set_xlim([0, 5000])
    ax.set_ylim([0, 5000])

    ax.invert_yaxis()
    ax.legend()
    
    saving = os.path.join(path, "overview.png")
    plt.savefig(saving)
    #plt.show()
    plt.close(fig)

    return pore, ellipse_area, x_points_rotated, y_points_rotated


def plot_ellipse_and_data(pore, ellipse_params, path):
    """
    Draws the fitted ellipse and draws+labels the two principal axes:
      - 'a' along the ellipse's local x-axis
      - 'b' along the ellipse's local y-axis
    Uses a,b,angle exactly as provided (no enforcing here).
    Additionally: highlights one random pore point (violet) and prints its closeness to a and b.
    Returns unchanged: (pore, ellipse_area, x_points_rotated, y_points_rotated)
    """

    center_x, center_y, (a, b), angle, scale_factor = ellipse_params

    # Convert provided axes to semi-axes used for geometry (as before)
    a *= scale_factor / 2.0
    b *= scale_factor / 2.0

    # Area (unchanged)
    ellipse_area = np.pi * a * b

    fig, ax = plt.subplots(figsize=(8, 8))

    # Original ellipse points
    theta = np.linspace(0, 2 * np.pi, 200)
    x_ellipse = a * np.cos(theta)
    y_ellipse = b * np.sin(theta)

    ca = np.cos(np.radians(angle))
    sa = np.sin(np.radians(angle))

    x_rotated = x_ellipse * ca - y_ellipse * sa + center_x
    y_rotated = x_ellipse * sa + y_ellipse * ca + center_y
    ax.plot(x_rotated, y_rotated, color='r', label='Original Ellipse')

    # --- draw principal axes and label them 'a' and 'b' (no enforcing) ---
    # Axis 'a' is along local +x / -x → world endpoints:
    a_pos = (center_x + a * ca, center_y + a * sa)
    a_neg = (center_x - a * ca, center_y - a * sa)
    ax.plot([a_neg[0], a_pos[0]], [a_neg[1], a_pos[1]], linestyle='--', linewidth=1.5, color='k')
    # label near +a end
    ax.text(a_pos[0] + 0.01 * (ax.get_xlim()[1] - ax.get_xlim()[0]),
            a_pos[1], 'a', fontsize=11, color='k', va='center')

    # Axis 'b' is along local +y / -y → rotate (0, ±b) by angle:
    b_pos = (center_x - b * sa, center_y + b * ca)
    b_neg = (center_x + b * sa, center_y - b * ca)
    ax.plot([b_neg[0], b_pos[0]], [b_neg[1], b_pos[1]], linestyle='--', linewidth=1.5, color='k')
    # label near +b end
    ax.text(b_pos[0] + 0.01 * (ax.get_xlim()[1] - ax.get_xlim()[0]),
            b_pos[1], 'b', fontsize=11, color='k', va='center')

    # New ellipse points (kept as before)
    new_scale_factor = 1.
    new_a = a * new_scale_factor
    new_b = b * new_scale_factor

    x_new_ellipse = new_a * np.cos(theta)
    y_new_ellipse = new_b * np.sin(theta)

    x_new_rotated = x_new_ellipse * ca - y_new_ellipse * sa + center_x
    y_new_rotated = x_new_ellipse * sa + y_new_ellipse * ca + center_y

    # Plot points on the new ellipse
    num_points = 100
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)  # evenly spaced angles
    x_points = new_a * np.cos(angles)
    y_points = new_b * np.sin(angles)

    x_points_rotated = x_points * ca - y_points * sa + center_x
    y_points_rotated = x_points * sa + y_points * ca + center_y
    ax.scatter(x_points_rotated, y_points_rotated, alpha=0.5, color='g', s=4, label='Points on Scaled Ellipse')

    # Local helper: rotate any (x,y) back into the ellipse’s local axes
    def is_inside_ellipse(x, y):
        x_rot = (x - center_x) * np.cos(np.radians(-angle)) - (y - center_y) * np.sin(np.radians(-angle))
        y_rot = (x - center_x) * np.sin(np.radians(-angle)) + (y - center_y) * np.cos(np.radians(-angle))
        return (x_rot**2 / a**2) + (y_rot**2 / b**2) <= 1, x_rot**2 / a**2, y_rot**2 / b**2

    results = pore.apply(lambda row: is_inside_ellipse(row['cX_rel'], row['cY_rel']), axis=1)

    inside_mask, x_rot_squared_over_a_squared, y_rot_squared_over_b_squared = zip(*results)

    inside_mask = np.array(inside_mask)
    x_rot_squared_over_a_squared = list(x_rot_squared_over_a_squared)
    y_rot_squared_over_b_squared = list(y_rot_squared_over_b_squared)

    pore['inside_mask'] = inside_mask
    pore['a_closeness'] = x_rot_squared_over_a_squared
    pore['b_closeness'] = y_rot_squared_over_b_squared

    # Scatter pores (as before)
    ax.scatter(pore.loc[~inside_mask, 'cX_rel'], pore.loc[~inside_mask, 'cY_rel'], s=1, color='blue', label='Outside Ellipse')
    ax.scatter(pore.loc[inside_mask, 'cX_rel'], pore.loc[inside_mask, 'cY_rel'], s=1, color='red', label='Inside Ellipse')
    ax.scatter(pore['tile_x'], pore['tile_y'], s=10, color='red', label='tile_x and tile_y')

    # --- NEW: highlight one random pore and print its closeness to a and b ---
    if len(pore) > 0:
        i_sel = np.random.randint(len(pore))
        x_sel = float(pore.iloc[i_sel]['cX_rel'])
        y_sel = float(pore.iloc[i_sel]['cY_rel'])

        # rotate selected point into local ellipse frame (inverse rotation)
        dx, dy = x_sel - center_x, y_sel - center_y
        x_rot_sel =  dx * ca + dy * sa
        y_rot_sel = -dx * sa + dy * ca

        clos_a_sq = (x_rot_sel**2) / (a**2)
        clos_b_sq = (y_rot_sel**2) / (b**2)
        clos_a = np.sqrt(clos_a_sq)  # |x|/a
        clos_b = np.sqrt(clos_b_sq)  # |y|/b

        # draw the point (blue-purple/violet) bigger
        ax.scatter([x_sel], [y_sel], s=50, color='violet', edgecolor='k', linewidth=0.6, zorder=5, label='Random pore')

        # annotate closeness near the point
        ax.annotate(f"|x|/a = {clos_a:.3f}\n|y|/b = {clos_b:.3f}",
                    xy=(x_sel, y_sel), xytext=(8, 8),
                    textcoords='offset points',
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85))

    ax.set_title('2D Scatter Plot of cX_rel and cY_rel')
    ax.set_xlabel('cX_rel')
    ax.set_ylabel('cY_rel')

    ax.set_xlim([0, 5000])
    ax.set_ylim([0, 5000])
    ax.invert_yaxis()
    ax.legend()

    saving = os.path.join(path, "overview.png")
    plt.savefig(saving)
    plt.close(fig)

    return pore, ellipse_area, x_points_rotated, y_points_rotated

def plot_ellipse_and_data(pore, ellipse_params, path):
    """
    Draws the fitted ellipse and draws+labels the two principal axes:
      - 'a' along the ellipse's local x-axis
      - 'b' along the ellipse's local y-axis
    Uses a,b,angle exactly as provided (no enforcing here).
    Additionally:
      • highlights one random pore (violet) and prints its closeness
      • exports signed, normalized positions u=x_local/a and v=y_local/b into `pore`
    Returns unchanged: (pore, ellipse_area, x_points_rotated, y_points_rotated)
    """

    center_x, center_y, (a, b), angle, scale_factor = ellipse_params

    # Convert provided axes to semi-axes used for geometry (as before)
    a *= scale_factor / 2.0
    b *= scale_factor / 2.0

    # Area (unchanged)
    ellipse_area = np.pi * a * b

    fig, ax = plt.subplots(figsize=(8, 8))

    # Original ellipse points
    theta = np.linspace(0, 2 * np.pi, 200)
    x_ellipse = a * np.cos(theta)
    y_ellipse = b * np.sin(theta)

    ca = np.cos(np.radians(angle))
    sa = np.sin(np.radians(angle))

    x_rotated = x_ellipse * ca - y_ellipse * sa + center_x
    y_rotated = x_ellipse * sa + y_ellipse * ca + center_y
    ax.plot(x_rotated, y_rotated, color='r', label='Original Ellipse')

    # --- draw principal axes and label them 'a' and 'b' (no enforcing) ---
    a_pos = (center_x + a * ca, center_y + a * sa)
    a_neg = (center_x - a * ca, center_y - a * sa)
    ax.plot([a_neg[0], a_pos[0]], [a_neg[1], a_pos[1]], linestyle='--', linewidth=1.5, color='k')
    ax.text(a_pos[0] + 0.01 * (ax.get_xlim()[1] - ax.get_xlim()[0]), a_pos[1],
            'a', fontsize=11, color='k', va='center')

    b_pos = (center_x - b * sa, center_y + b * ca)
    b_neg = (center_x + b * sa, center_y - b * ca)
    ax.plot([b_neg[0], b_pos[0]], [b_neg[1], b_pos[1]], linestyle='--', linewidth=1.5, color='k')
    ax.text(b_pos[0] + 0.01 * (ax.get_xlim()[1] - ax.get_xlim()[0]), b_pos[1],
            'b', fontsize=11, color='k', va='center')

    # New ellipse points (kept as before)
    new_scale_factor = 1.
    new_a = a * new_scale_factor
    new_b = b * new_scale_factor

    x_new_ellipse = new_a * np.cos(theta)
    y_new_ellipse = new_b * np.sin(theta)

    x_new_rotated = x_new_ellipse * ca - y_new_ellipse * sa + center_x
    y_new_rotated = x_new_ellipse * sa + y_new_ellipse * ca + center_y

    # Plot points on the new ellipse
    num_points = 100
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)  # evenly spaced angles
    x_points = new_a * np.cos(angles)
    y_points = new_b * np.sin(angles)

    x_points_rotated = x_points * ca - y_points * sa + center_x
    y_points_rotated = x_points * sa + y_points * ca + center_y
    ax.scatter(x_points_rotated, y_points_rotated, alpha=0.5, color='g', s=4, label='Points on Scaled Ellipse')

    # Local helper: rotate any (x,y) back into the ellipse’s local axes
    # Returns:
    #   inside_flag,
    #   x_rot^2/a^2 (a_closeness),
    #   y_rot^2/b^2 (b_closeness),
    #   u = x_rot/a   (signed, normalized along a-axis),
    #   v = y_rot/b   (signed, normalized along b-axis)
    def analyze_point(x, y):
        dx, dy = x - center_x, y - center_y
        # inverse rotation: rotate by -angle
        x_rot =  dx * ca + dy * sa
        y_rot = -dx * sa + dy * ca
        u = x_rot / a
        v = y_rot / b
        inside = (u*u + v*v) <= 1.0
        return inside, (x_rot**2)/(a**2), (y_rot**2)/(b**2), u, v

    # Evaluate mask, closeness measures, and signed normalized positions for all points
    results = pore.apply(lambda row: analyze_point(row['cX_rel'], row['cY_rel']), axis=1)
    inside_mask, a_close2, b_close2, u_pos, v_pos = zip(*results)

    # Convert to arrays/lists as in your original
    inside_mask = np.array(inside_mask)
    a_close2    = list(a_close2)
    b_close2    = list(b_close2)

    # Store into dataframe
    pore['inside_mask']  = inside_mask
    pore['a_closeness']  = a_close2                 # = (|x_local|/a)^2
    pore['b_closeness']  = b_close2                 # = (|y_local|/b)^2
    pore['a_norm_pos']   = list(u_pos)              # = x_local/a (signed, can be <-1 or >1 outside)
    pore['b_norm_pos']   = list(v_pos)              # = y_local/b (signed)
    # Optional convenience columns:
    pore['elliptical_radius'] = np.sqrt(np.array(pore['a_norm_pos'])**2 + np.array(pore['b_norm_pos'])**2)
    pore['elliptical_angle']  = np.arctan2(np.array(pore['b_norm_pos']), np.array(pore['a_norm_pos']))

    # Scatter pores (as before)
    ax.scatter(pore.loc[~inside_mask, 'cX_rel'], pore.loc[~inside_mask, 'cY_rel'], s=1, color='blue', label='Outside Ellipse')
    ax.scatter(pore.loc[inside_mask,  'cX_rel'], pore.loc[inside_mask,  'cY_rel'], s=1, color='red',  label='Inside Ellipse')
    ax.scatter(pore['tile_x'], pore['tile_y'], s=10, color='red', label='tile_x and tile_y')

    # --- highlight one random pore and print its closeness + signed coords ---
    if len(pore) > 0:
        i_sel = np.random.randint(len(pore))
        x_sel = float(pore.iloc[i_sel]['cX_rel'])
        y_sel = float(pore.iloc[i_sel]['cY_rel'])

        dx, dy = x_sel - center_x, y_sel - center_y
        x_rot_sel =  dx * ca + dy * sa
        y_rot_sel = -dx * sa + dy * ca

        clos_a_sq = (x_rot_sel**2) / (a**2)
        clos_b_sq = (y_rot_sel**2) / (b**2)
        clos_a    = np.sqrt(clos_a_sq)
        clos_b    = np.sqrt(clos_b_sq)
        u_sel     = x_rot_sel / a
        v_sel     = y_rot_sel / b

        ax.scatter([x_sel], [y_sel], s=50, color='violet', edgecolor='k', linewidth=0.6, zorder=5, label='Random pore')

        ax.annotate(f"|x|/a={clos_a:.3f}, |y|/b={clos_b:.3f}\n"
                    f"x/a={u_sel:.3f}, y/b={v_sel:.3f}",
                    xy=(x_sel, y_sel), xytext=(8, 8),
                    textcoords='offset points', fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85))

    ax.set_title('2D Scatter Plot of cX_rel and cY_rel')
    ax.set_xlabel('cX_rel')
    ax.set_ylabel('cY_rel')

    ax.set_xlim([0, 5000])
    ax.set_ylim([0, 5000])
    ax.invert_yaxis()
    ax.legend()

    saving = os.path.join(path, "overview.png")
    plt.savefig(saving)
    plt.close(fig)

    return pore, ellipse_area, x_points_rotated, y_points_rotated


def calculate_face_normal(v0, v1, v2):
    edge1 = v1 - v0
    edge2 = v2 - v0
    normal = np.cross(edge1, edge2)
    return normal / np.linalg.norm(normal)

def prepare_data(file_path):
    # Load the point cloud data
    points = np.load(file_path, allow_pickle=True)
    points = points.astype(np.float64)
    points = points[~np.isnan(points).any(axis=1)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=20, max_nn=30))

    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=15)

    mesh_simplified = mesh.simplify_quadric_decimation(15000)

    mesh_simplified = mesh_simplified.filter_smooth_simple(number_of_iterations=5)


    vertices = np.asarray(mesh_simplified.vertices)
    faces = np.asarray(mesh_simplified.triangles)

    kdtree = KDTree(vertices)

    surface_normals = []

    for point in points:
        _, nearest_vertex_idx = kdtree.query(point)

        associated_faces = np.where(np.isin(faces, nearest_vertex_idx))[0]

        face_normals = []
        for face_idx in associated_faces:
            v0 = vertices[faces[face_idx][0]]
            v1 = vertices[faces[face_idx][1]]
            v2 = vertices[faces[face_idx][2]]
            normal = calculate_face_normal(v0, v1, v2)
            face_normals.append(normal)
        
        if not face_normals:
            face_normals = [[-1, 0, 0]]
            print("face normals could not be calculated properly")
            
        average_normal = np.mean(face_normals, axis=0)
        surface_normals.append(average_normal)

    surface_normals = np.array(surface_normals)

    z_axis = np.array([0, 0, 1])
    angles = []

    for normal in surface_normals:
        cos_theta = np.dot(normal, z_axis) / np.linalg.norm(normal)
        angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))
        angles.append(np.degrees(angle))

    angles = np.array(angles)

    z_coords = vertices[:, 2]

    min_z = -200
    max_z = 200

    clamped_z_coords = np.clip(z_coords, min_z, max_z)

    return points, vertices, faces, surface_normals, clamped_z_coords, angles

def plot_data(points, vertices, faces, surface_normals, clamped_z_coords, path):
    fig = go.Figure()

    # Add point cloud
    fig.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode='markers',
        marker=dict(size=3, color='blue'),
        name='Points'
    ))

    # Add mesh
    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=clamped_z_coords,
        colorscale='Jet',
        colorbar=dict(title='Z Position'),
        opacity = 1.0,
        name='Mesh'
    ))

    normals_scale = 0.3

    fig.add_trace(go.Cone(
        x=points[:, 0], 
        y=points[:, 1], 
        z=points[:, 2],
        u=surface_normals[:, 0] * normals_scale, 
        v=surface_normals[:, 1] * normals_scale, 
        w=surface_normals[:, 2] * normals_scale,
        sizemode="absolute",
        sizeref = 0.9,
        anchor="tail",
        colorscale="Reds",
        showscale=False,
        name='Normals'
    ))

    # Calculate the range for each axis
    x_range = points[:, 0].max() - points[:, 0].min()
    y_range = points[:, 1].max() - points[:, 1].min()
    z_range = points[:, 2].max() - points[:, 2].min()

    # Calculate the aspect ratio
    max_range = max(x_range, y_range, z_range)
    aspect_ratio = dict(x=x_range / max_range, y=y_range / max_range, z=z_range / max_range)


    z_range = points[:, 2].max() - points[:, 2].min()
 
    aspect_ratio = dict(x=1, y=1, z=z_range / 5000)

    fig.update_layout(
        scene=dict(
            xaxis=dict(title='X', autorange='reversed'), 
            yaxis_title='Y',
            zaxis_title='Z',
            aspectratio=aspect_ratio  # Set the aspect ratio based on data ranges
        ),
        title='Nucleus reconstructed by pores, with their surface normals'
    )

    saving = os.path.join(path, "visualization_with_normals.html")
    fig.write_html(saving)

def extract3dData(pore_filtered, x_syn, y_syn, path):
    
    mean_z = pore_filtered['z_value'].mean()
    std = pore_filtered['z_value'].std()
    pore_filtered['z_value'] = pore_filtered['z_value'] - mean_z
    median_z = pore_filtered['z_value'].median()


    if median_z < 0:
        pore_filtered['z_value'] *= -1

    lowest_z = pore_filtered['z_value'].min()
    lowest_z = -500

    pore_filtered_masked = pore_filtered[pore_filtered['z_value'] < mean_z + 400* std]
    pore_filtered_masked = pore_filtered_masked[pore_filtered_masked['inside_mask']==True]
    points = pore_filtered[['cX_rel', 'cY_rel', 'z_value']].to_numpy()

    # Convert new points to numpy array
    new_points = np.array([x_syn, y_syn, [lowest_z]*len(y_syn)])
    #new_points2 = np.array([x_syn, y_syn, [-200]*len(y_syn)])
    #new_points3 = np.array([x_syn, y_syn, [-300]*len(y_syn)])
    # Combine with existing points
    all_points = np.vstack([points, new_points.T])

    saving_path = os.path.join(path,'3Dpoints.npy')
    np.save( saving_path , all_points)

def add_tile_position(pore, nuc, ellipse):

    ellipse_center_x, ellipse_center_y = ellipse[0]
    ellipse_axes = ellipse[1]
    ellipse_angle = ellipse[2]

    new_x_size = 5000
    new_y_size = 5000

    center_offset_x = new_x_size / 2  # we cannot display at 0,0 otherwise data will be cut, so put it into the middle of the new image
    center_offset_y = new_y_size / 2

    scale_x = new_x_size / 280 # This relates to the cutting of the screenshot
    scale_y = new_y_size / 280

    nuc["X_rel"] = (nuc.X - ellipse_center_x) * scale_x + center_offset_x
    nuc["Y_rel"] = (nuc.Y - ellipse_center_y) * scale_y + center_offset_y

    scaled_ellipse_axes = (ellipse_axes[0] * scale_x, ellipse_axes[1] * scale_y)

    pore['Tile']=pore['FileName'].apply(extract_number)
    position_dict = nuc.set_index('Label').T.to_dict('dict')

    pore["tile_x"]=pore['Tile'].apply(lambda x: position_dict[f'{x}']['X_rel'])
    pore["tile_y"]=pore['Tile'].apply(lambda x: position_dict[f'{x}']['Y_rel'])

    return(pore, nuc, center_offset_x, center_offset_y, scaled_ellipse_axes)

def scale_and_fill_tiles(pore, nuc, ellipse):
    x_rel_values = nuc['X_rel'].unique()
    x_rel_values.sort()

    x_distances = []
    for i in range(len(x_rel_values) - 1):
        x_distances.append(x_rel_values[i + 1] - x_rel_values[i])

    y_rel_values = nuc['Y_rel'].unique()
    y_rel_values.sort()

    y_distances = []
    for i in range(len(y_rel_values) - 1):
        y_distances.append(y_rel_values[i + 1] - y_rel_values[i])

    new_tile_size = np.average(pd.DataFrame({"distances": x_distances + y_distances}).nlargest(7, columns="distances"))
    old_tile_size = 5000 - 50

    pore["cX_rel"] = pore["cX"] * 2*new_tile_size/old_tile_size + pore["tile_x"] - new_tile_size
    pore["cY_rel"] = pore["cY"] * 2*new_tile_size/old_tile_size + pore["tile_y"] - new_tile_size
    
    return(pore)
