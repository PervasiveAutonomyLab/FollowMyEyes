import numpy as np
from sklearn.cluster import MeanShift
import pickle
import sys
import os

def convert_clusters():
    old_clusters_path = './data/clusters_original.npy'
    new_clusters_path = './data/clusters.npy'
    
    try:
        with open(old_clusters_path, 'rb') as f:
            version = np.lib.format.read_magic(f)
            header = np.lib.format.read_array_header_1_0(f) if version == (1, 0) else np.lib.format.read_array_header_2_0(f)
        
        new_clusters = {}
        ms = MeanShift()
        
        data = np.load(old_clusters_path, allow_pickle=True)
        if isinstance(data, np.ndarray):
            data = data.item()
        
        for key, value in data.items():
            if isinstance(value, dict) and 'cluster' in value and 'strings' in value:
                new_meanshift = MeanShift()
                old_cluster = value['cluster']
                
                if hasattr(old_cluster, 'cluster_centers_'):
                    new_meanshift.cluster_centers_ = old_cluster.cluster_centers_
                if hasattr(old_cluster, 'labels_'):
                    new_meanshift.labels_ = old_cluster.labels_
                
                new_clusters[key] = {
                    'cluster': new_meanshift,
                    'strings': value['strings']
                }
        
        np.save(new_clusters_path, new_clusters)        
        test_load = np.load(new_clusters_path, allow_pickle=True).item()

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    convert_clusters()