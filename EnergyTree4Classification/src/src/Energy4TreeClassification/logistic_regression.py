import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from src.Energy4TreeClassification.visualisation import *

class Node():
    """
    This class is used to create a node. It is used in the "Energy4tree" class to construct a tree from the beginning to the end.
    Therefore, this class only contains a constructor.
    """
    
    def __init__(self, feature_index = None, treshold = None, left = None, right = None, target = None, info_gain = None, value = None, scores = None, remaining = None):
        """ 
        This is the constructor of the class, with this constructor you can build three types of nodes: Decision nodes, leaf nodes and remaining nodes.
        When we create a decision node, the "value" and "remaining" parameters are the only one that are not used.
        When we create a leaf node, we use the "value" and "target" (to get the number of instances of value) parameters.
        Finally, when we create a remaining node, we only use the "remaining" parameter.
        
        Parameters:
        -----------
            (Integer, optional) feature_index: The number of the feature in which we have found the best split. Defaults to None.
            (Float, optional) treshold: The best value found to split the dataset. Defaults to None.
            (List, optional) left: All of the next nodes on the left side of the node. Defaults to None.
            (List, optional) right: All of the next nodes on the right side of the node. Defaults to None.
            (List, optional) target: The list of all the targets corresponding to the remaining instance in the dataset. Defaults to None.
            (Float, optional) info_gain: The gain we obtain when doing the best split found. Defaults to None.
            (Integer, optional) value: The value of the feature that remains in the leaf. Defaults to None.
            (List, optional) scores: The scores of accuracy of the parent,left and right logistic regression we have done to find the best split. Defaults to None.
            (List, optional) remaining: The remaining value that we cannot split anymore due to the tree stopping conditions. Defaults to None.
        """
        
        # For decision nodes
        self.feature_index = feature_index
        self.treshold = treshold
        self.left = left
        self.right = right
        self.target = target
        self.info_gain = info_gain
        self.scores = scores
        
        # For leaf node
        self.value = value
        
         #For remaining node
        self.remaining = remaining

class Energy4tree():
    """
    This class is the main one of the file, it contains all the functions used to find the best decision tree by computing the best gain
    (accordingly to the division of the data) possible, at each node with logistic regression. The algorithm used to build the tree builds first
    the left side of a node, then proceeds to build the right side of it. Consequently, the tree is build left to right.
    The class contains a constructor and several functions for the algorithm to work.
    """
    
    def __init__(self,min_samples_split=2, max_depth=2, c=1, instance= 1):
        """
        This is the constructor of the class, this is where we start building the tree by creating the root of it.
        It is also defining the different parameters (min_samples_split and max_depth) of the tree, the C parameter which is used further in the algorithm
        with the logistic regression and the number if instance between each information gain computations to speed up (with less accuracy) the algorithm.
        
        Parameters:
        -----------
            (Integer, optional) min_samples_split: The minimum number of samples allowed to do a split. Defaults to 2.
            (Integer, optional) max_depth: The maximum depth allowed for a split (the depth represents the number of the layer we are in the tree). Defaults to 2.
            (Float, optional) c: Inverse of regularization strength. Defaults to 1.
            (Integer, optional) instance: The number of instance between each information gain computation. Defaults to 1 (Compute at each instance).
        """
        
        # intialize the root of the three
        self.root = None
        
        # stopping conditions
        assert(min_samples_split > 0)
        assert(max_depth > 0)
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        
        # logistic regression parameter
        assert(c >= 0)
        self.C = c
        
        # Instance parameter
        assert(instance > 0)
        self.instance = instance

    def build_tree(self, data, curr_depth = 0):
        """
        This is the main function for the algorithm, we are using it a couple of times therefore it is a recursive one.
        If the stopping conditions are not met, the function is looking to find the best split for the node given in the parameters (self, data).
        Moreover, that is where we are calling the function again with the left side and then the right side of the node.
        If the stopping conditions are met, that means that we have a leaf or a remaining node, therefore we are just creating these nodes.
        The function always returns a Node.
        
        Parameters:
        -----------
            (List) data: The data we use to find the best split.
            (Integer, optional) current_depth: The depth of the node. Defaults to 0.
            
        Returns:
        --------
            The function returns either a decision, a leaf or a remaining Node.
        """
        
        # Splitting the data to the targets
        X, y = data[:,:-1], data[:, -1]
        
        # Compute the number of samples and features
        nb_samples, nb_features = np.shape(X)
        
        # split until stopping conditions are met
        if nb_samples>=self.min_samples_split and curr_depth<self.max_depth:
            # check if it is a leaf or not
            if len(np.unique(y)) != 1:
                # find the best split
                best_split = self.get_best_split(data,nb_features)
                # recur left
                left_node = self.build_tree(best_split["data_left"], curr_depth+1)
                #recur right
                right_node = self.build_tree(best_split["data_right"], curr_depth+1)
                return Node(best_split["feature"], best_split["treshold"], left_node, right_node, best_split["target"], best_split["info_gain"], scores = best_split["scores"])
                    
        #compute the type of the leaf node
        leaf_value = self.calculate_leaf_value(list(y))
        if isinstance( leaf_value, np.float64 ):
            return Node(value=leaf_value, target = y)
        return Node(remaining = leaf_value)
    
    def get_best_split(self,data,nb_features):
        """
        This is where we compute the best split of the node. For each possible split, we compute the information gain and then keep the best one.
        Once the function has found the best split, it returns all the split's characteristics.
        
        Parameters:
        -----------
            (List) data: The data we use to find the best split.
            (Integer) nb_features: The number of features remaining.
            
        Returns:
        --------
            (Dictionnary) best_split: The best split with all of his characteristics.
        """
        
        assert(nb_features > 0)
        
        # dictionary to store the best split
        best_split = {}
        # initialize max_info_gain
        max_info_gain = -1
        
        #loop over all the features
        for feature in range(nb_features):
            iteration = 0
            #collect all the values of the feature
            feature_values = data[:,feature]
            all_unique_values = np.unique(feature_values)
            #loop over all the unique values of the feature
            for value in all_unique_values:
                #get current split
                data_left, data_right = self.split(data, feature, value)
                #check if childs are not null
                if len(data_left) > 0 and len(data_right) > 0:
                    parent_target, y_left, y_right = data[:,-1], data_left[:, -1], data_right[:, -1]
                    
                    #Check if we are at the right instance for the split (according to the instance parameter)
                    if iteration%self.instance == 0:
                        #compute information gain
                        local_info_gain, score_parent, score_left, score_right = self.info_gain(np.delete(data,-1,-1),parent_target ,np.delete(data_left,-1,-1), y_left,np.delete(data_right,-1,-1), y_right)
                        #update the best split if needed
                        if local_info_gain > max_info_gain:
                            best_split["feature"] = feature
                            best_split["treshold"] = value
                            best_split["data_left"] = data_left
                            best_split["data_right"] = data_right
                            best_split["target"] = parent_target
                            best_split["info_gain"] = local_info_gain
                            best_split["scores"] = [round(score_parent,2),round(score_left,2),round(score_right,ndigits=2)]
                            max_info_gain = local_info_gain
                    iteration += 1
        #return best split
        return best_split
    
    def split(self, data, feature, value):
        """
        In this function, we are splitting the data given in the parameters with the value of the feature.
        
        Parameters:
        -----------
            (List) data: The data we use to find the best split.
            (Integer) feature: The number of the feature in which we do the split.
            (Float) value: The value where we split the data.
            
        Returns:
        --------
            (List) data_left: All of the data that have their value of the feature under or equal the value given.
            (List) data_right: All of the data that have their value of the feature over the value given.
        """
        assert(feature >= 0)
        assert(min(x[feature] for x in data) <= value <= max(x[feature] for x in data))
        
        # Split the data at the value
        data_left = np.array([row for row in data if row[feature] <= value])
        data_right = np.array([row for row in data if row[feature] > value])
        return data_left, data_right
    
    def info_gain(self, parent, parent_target, left_child, left_target, right_child, right_target):
        """
        This function computes the information gain at a given split. To do so, we are using logistic regression models from sklearn.
        As a result, we are creating a model for the parent node and the left and right childs. For each model, we train it and then try to predict the targets given.
        Thus, we have an accuracy score for each model and we can now compute the information gain of the split.
        The information gain is calculated as the entropy of the parent node subtracted entropy of the weighted average of the childs nodes.
        Finally, the function returns the information gain found given the parameters and the scores of the models used.
        
        Parameters:
        -----------
            (List) parent: The data of the parent node.
            (List) parent_target: The targets of the parent node's data.
            (List) left_child: The data of the left child node.
            (List) left_target: The targets of the left child node's data.
            (List) right_child: The data of the right child node.
            (List) right_target: The targets of the right child node's data.
        
        Returns:
        --------
            (Float) info_gain: The information gain.
            (Float) y_parent: The accuracy score of the parent node model.
            (Float) y_left: The accuracy score of the left child node model.
            (Float) y_right: The accuracy score of the right child node model.
        """
        assert(len(parent) == len(parent_target))
        assert(len(left_child) == len(left_target))
        assert(len(right_child) == len(right_target))
        
        # Creation of the model
        clf = LogisticRegression(penalty='l1', C=self.C, solver='liblinear', max_iter=10000)
        
        # Parent logistic regression
        if np.count_nonzero(parent_target == parent_target[0]) != len(parent_target):
            clf.fit(parent, parent_target)
            y_parent = clf.predict(parent)
            y_parent = accuracy_score(parent_target, y_parent)
        else:
            y_parent = 0
        
        # Left child logistic regression
        if np.count_nonzero(left_target == left_target[0]) != len(left_target):
            clf.fit(left_child, left_target)
            y_left = clf.predict(left_child)
            y_left = accuracy_score(left_target, y_left)
        else:
            y_left = 0
        
        # Right child logistic regression
        if np.count_nonzero(right_target == right_target[0]) != len(right_target):
            clf.fit(right_child, right_target)
            y_right = clf.predict(right_child)
            y_right = accuracy_score(right_target, y_right)
        else:
            y_right = 0

        # Weight of each children
        left_weight = len(left_child)/ len(parent)
        right_weight = len(right_child)/len(parent)
        
        # Gain of the split
        gain = y_parent - (left_weight*y_left + right_weight*y_right)
        return gain, y_parent, y_left, y_right
    
    def calculate_leaf_value(self, Y):
        """
        This function computes the value of the node (the maximum value appearing in the node) and if the node is a leaf (contains only one value)
        returns the value. On the other hand, if we don't have a leaf, it returns the list given in parameters.
        
        Parameters:
        -----------
            (List) Y: All of the elements of the node.
        
        Returns:
        --------
            (Integer) max_list: The value of the leaf node.
            (List) Y: All of the elements of the node.
        """
        assert(len(Y) > 0)
        
        max_list = max(Y, key=Y.count)
        if Y.count(max_list) == len(Y):
            return max_list
        return Y
    
    def create_tree(self, tree = None):
        """
        This function structures the tree data in a list to prepare the data to the visualisation part.
        The list is structured in this way: [(parent),[left child], [right child]].
        This is a recursive function as it call itself when it have to structure the childs nodes.
        
        Parameters:
        -----------
            (List, optional) tree: The node at the start of the tree. Defaults to None.
        
        Returns:
        --------
            (List) tree_list: The tree data structured in a list.
        """
        # Initiate the node
        tree_list = []
        
        # Initiate the tree if we are at the root
        if not tree:
            tree = self.root
        
        # If we have a leaf node
        if tree.value is not None:
            tree_list.append((tree.value, tree.target))
        
        # If we have a remaining node
        elif tree.remaining is not None:
            tree_list.append(tree.remaining)
            
        # If we have a decision node
        else:
            tree_list.append(('X_'+ str(tree.feature_index), '<=', tree.treshold, tree.info_gain, tree.target, tree.scores))
            tree_list.append(self.create_tree(tree.left))
            tree_list.append(self.create_tree(tree.right))
        
        return tree_list
    
    def fit(self, X, y):
        """
        This function is used to start the algorithm and therefore to compute the decision tree.
        The X list must be like this: [[feature1,feature2],[feature1,feature2],...]. Each list in the list represent one isntance of the dataset.
        Parameters:
        -----------
            (List) X: The data used to build the tree.
            (List) y: The targets of the tree data.
        """
        # Check if all the instance have the same amount of features
        for instance in X:
            assert(len(instance) == len(X[0]))
        # Check if the data and targets have the same length and not empty
        assert(len(X) == len(y) and len(X) > 0)

        data = np.concatenate((X,y[:, None]), axis=1)
        self.root = self.build_tree(data)