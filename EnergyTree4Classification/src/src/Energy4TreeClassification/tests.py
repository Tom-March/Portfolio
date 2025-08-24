import src.Energy4TreeClassification.logistic_regression as logistic_regression
from src.Energy4TreeClassification.logistic_regression import *
import unittest

class Tests(unittest.TestCase):
    """
    This class is the only class of the file.
    It contains all the tests of the Energy4tree class in the logistic_regression.py file.
    """
    
    def test_instances_differences(self):
        """
        Test if an error is raised when all instances in X don't have the same length (number of features)
        """
        X = [[2,2,2],
             [2,2]]
        t = [3,3]
        
        test = Energy4tree(min_samples_split=38, max_depth=3, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.fit(X,t)

    def test_length_data_and_target(self):
        """
        Test if an error is raised when X and y don't have the same lengths
        """
        X = [[2,2,2],
             [2,2,4]]
        t = [3,3,5,7]
        
        test = Energy4tree(min_samples_split=38, max_depth=3, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.fit(X,t)
    
    def test_min_samples_split_positive(self):
        """
        Test if an error is only raised when min_samples_split is 0 or negative
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=-2, max_depth=3, c=1, instance=1)
            
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=0, max_depth=3, c=1, instance=1)
        self.assertIsInstance(Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=39),Energy4tree)
        
    def test_max_depth_positive(self):
        """
        Test if an error is only raised when max_depth is 0 or negative
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=30, max_depth=-30, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=2, max_depth=0, c=1, instance=1)
        self.assertIsInstance(Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=39),Energy4tree)
    def test_C_positive(self):
        """
        Test if an error is only raised when C is negative
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=30, max_depth=30, c=-13, instance=1)
        self.assertIsInstance(Energy4tree(min_samples_split=30, max_depth=30, c=0, instance=39),Energy4tree)
        self.assertIsInstance(Energy4tree(min_samples_split=30, max_depth=30, c=10, instance=39),Energy4tree)
    
    def test_instance_positive(self):
        """
        Test if an error is only raised when instance is 0 or negative
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=0)
        with self.assertRaises(AssertionError):
            test = Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=-39)
        self.assertIsInstance(Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=39),Energy4tree)
    
    def test_right_child_target_length(self):
        """
        Test if an error is raised when right_child and right_target are not the same length
        """
        parent = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        target = [3,3,5,7]
        
        left = [[2,4,3],
                [5,8,0]]
        left_target = [2,0]
        
        right = [[3,3,3],
                 [9,8,5],
                 [2,3,4]]
        right_target = [5,2]
        
        test = Energy4tree(min_samples_split=30, max_depth=3, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.info_gain(parent, target, left, left_target, right, right_target)
       
    
    def test_parent_data_target_length(self):
        """
        Test if an error is raised when parent and parent_target are not the same length
        """
        parent = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        target = [3,3,5]
        
        left = [[2,4,3],
                [5,8,0]]
        left_target = [2,0]
        
        right = [[3,3,3],
                 [9,8,5],
                 [2,3,4]]
        right_target = [8,5,2]
        
        test = Energy4tree(min_samples_split=30, max_depth=3, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.info_gain(parent, target, left, left_target, right, right_target)
            
    def test_left_child_target_length(self):
        """
        Test if an error is raised when left_child and left_target are not the same length
        """
        parent = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        target = [3,3,5,7]
        
        left = [[2,4,3],
                [5,8,0]]
        left_target = [2,0]
        
        right = [[3,3,3],
                 [9,8,5]]
        right_target = [8,5,2]
        
        test = Energy4tree(min_samples_split=30, max_depth=3, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.info_gain(parent, target, left, left_target, right, right_target)
    
    def test_feature_positive(self):
        """
        Test if an error is raised when feature is negative
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        test = Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.split(X,-2,3)
    
    def test_value_between_min_max(self):
        """
        Test if an error is only raised when value is not between the min and max values of the feature
        """
        X = [[2,2,2],
             [2,2,4],
             [6,9,3],
             [3,0,3]]
        t = [3,3,5,7]
        
        test = Energy4tree(min_samples_split=30, max_depth=30, c=1, instance=1)
        with self.assertRaises(AssertionError):
            test.split(X,0,1)
        with self.assertRaises(AssertionError):
            test.split(X,1,18)
        self.assertTrue(test.split(X,0,2))
            
if __name__ == '__main__':
    unittest.main()