import numpy as np
import pandas as pd
from sklearn import datasets

class Node():
    def __init__(self, feature_index = None, treshold = None, left = None, right = None, target = None, info_gain = None, value = None):
        """ Constructor """
        
        # For decision nodes
        self.feature_index = feature_index
        self.treshold = treshold
        self.left = left
        self.right = right
        self.target = target
        self.info_gain = info_gain
        
        # for leaf node
        self.value = value

class Energy4tree():
    def __init__(self,min_samples_split=2, max_depth=2):
        """ Constructor """
        
        # intialize the root of the three
        self.root = None
        
        # stopping conditions
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        
    def build_tree(self, data, curr_depth = 0):
        """ Recursive function to build the tree"""
        
        X, y = data[:,:-1], data[:, -1]
        nb_samples, nb_features = np.shape(X)
        
        # split until stopping conditions are met
        if nb_samples>=self.min_samples_split and curr_depth<=self.max_depth:
            # find the best split
            best_split = self.get_best_split(data,nb_samples,nb_features)
            # check if is a node or a leaf
            if best_split["info_gain"] > 0:
                # recur left
                left_node = self.build_tree(best_split["data_left"], curr_depth+1)
                #recur right
                right_node = self.build_tree(best_split["data_right"], curr_depth+1)
                return Node(best_split["feature"], best_split["treshold"], left_node, right_node, best_split["target"], best_split["info_gain"])
                    
        #compute the type of the leaf node
        leaf_value = self.calculate_leaf_value(y)
        return Node(value=leaf_value, target = y)
    
    def get_best_split(self,data, nb_samples,nb_features):
        """ Function to find the best tree"""
        
        # dictionary to store the best split
        best_split = {}
        max_info_gain = -1
        
        #loop over all the features
        for feature in range(nb_features):
            feature_values = data[:,feature]
            all_unique_values = np.unique(feature_values)
            #loop over all the values of the feature
            for value in all_unique_values:
                #get current split
                data_left, data_right = self.split(data, feature, value)
                #check if childs are not null
                if len(data_left) > 0 and len(data_right) > 0:
                    y, y_left, y_right = data[:, -1], data_left[:, -1], data_right[:, -1]
                    #compute information gain
                    local_info_gain = self.info_gain(y, y_left, y_right)
                    #update the best split if needed
                    if local_info_gain > max_info_gain:
                        best_split["feature"] = feature
                        best_split["treshold"] = value
                        best_split["data_left"] = data_left
                        best_split["data_right"] = data_right
                        best_split["target"] = y
                        best_split["info_gain"] = local_info_gain
                        max_info_gain = local_info_gain
                        
        #return best split
        return best_split
    
    def split(self, data, feature, value):
        """ Function to split the data"""
        
        data_left = np.array([row for row in data if row[feature] <= value])
        data_right = np.array([row for row in data if row[feature] > value])
        return data_left, data_right
    
    def info_gain(self, parent, left_child, right_child):
        """ Function to compute information gain"""
        
        left_weight = len(left_child)/ len(parent)
        right_weight = len(right_child)/len(parent)
        
        gain = self.gini_index(parent) - (left_weight*self.gini_index(left_child) + right_weight*self.gini_index(right_child))
        
        return gain

    def gini_index(self, y):
        """ Function to compute entropy"""
        
        class_labels = np.unique(y)
        gini = 0
        for cls in class_labels:
            p_cls = len(y[y == cls]) / len(y)
            gini += p_cls**2
        return 1 - gini
    
    def calculate_leaf_value(self, Y):
        """ Function to compute leaf node"""
        
        Y = list(Y)
        return max(Y, key=Y.count)
    
    def create_tree(self, tree = None, indent = "    "):
        """ Function to create the tree"""
        tree_list = []
        
        if not tree:
            tree = self.root
        
        if tree.value is not None:
            tree_list.append((tree.value, tree.target))
        
        else:
            tree_list.append(('X_'+ str(tree.feature_index), '<=', tree.treshold, tree.info_gain, tree.target))
            tree_list.append(self.create_tree(tree.left, indent + indent))
            tree_list.append(self.create_tree(tree.right, indent + indent))
        
        return tree_list
    
    def fit(self, X, y):
        """ Function to train the tree"""

        data = np.concatenate((X,y[:, None]), axis=1)
        self.root = self.build_tree(data)