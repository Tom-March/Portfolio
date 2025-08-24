from sklearn import datasets
from collections import Counter
import numpy as  np

data = datasets.load_iris()

X = data['data']
t = data['target']

#assume target is last column
def gini_optimal(dataset,result):
    feature_opt = 0
    gini = 1
    local_index_gini_int = None
    nb_features = len(dataset[0])
    feature = 0
    while feature < nb_features:
        value = []
        
        for line in dataset:
            value.append(line[feature])
            
        type_feature = type(value[0])
        if type_feature == type(True):
            local_gini = gini_bool(value,result)
        else:
            local_gini, local_index_gini_int = gini_int(value,result)
           
        if local_gini <  gini:
            gini = local_gini
            index_gini_int = local_index_gini_int 
            feature_opt = feature
            
        feature += 1
    
    #Create new dataset w/o the data already used
    new_dataset = []
    answers_dataset = []
    new_target = []
    nb_elem = 0
    for element in dataset:
        i = 0
        while i < len(element):
            #if i != feature_opt:
               # new_element.append(element[i])
            if i == feature_opt:
                answers_dataset.append((element[i],element[len(element)-1],nb_elem))
            i += 1
        new_target.append(result[nb_elem])
        element = list(element)
        element.append(nb_elem)
        new_dataset.append(element)
        nb_elem += 1
    
    true_answers = []
    false_answers = []
    for answer in answers_dataset:
        if index_gini_int is None:
            if answer[0]:
                true_answers.append(answer[1:])
                
            else:
                false_answers.append(answer[1:])
        else:
            mean = (answers_dataset[index_gini_int][0] + answers_dataset[index_gini_int+1][0])/2
            if answer[0] < mean:
                true_answers.append(answer[1:])
                
            else:
                false_answers.append(answer[1:])
    
    left_target = []
    for answer in true_answers:
        left_target.append(answer[1])
    
    right_target = []
    for answer in false_answers:
        right_target.append(answer[1])
    
    left_dataset = []
    right_dataset = []
    for element in new_dataset:
        if element[-1] in left_target:
            left_dataset.append(element)
        if element[-1] in right_target:
            right_dataset.append(element)
    #Check if still impurity in new nodes
    
    #if check_impurity(true_answers,result) and check_impurity(false_answers,result):
     #   return gini,feature_opt, new_dataset, true_answers, false_answers
    #else:
     #   if check_impurity(true_answers,result):
      #      true_answers.reverse()
       #     for elem in true_answers:
        #        #new_dataset.pop(elem[1])
         #       new_target.pop(elem[1])
       # if check_impurity(false_answers,result):
        #    false_answers.reverse()
         #   for elem in false_answers:
                #new_dataset.pop(elem[1])
          #      new_target.pop(elem[1])
    
    return gini,feature_opt, left_dataset, right_dataset, left_target, right_target
    
def gini_bool(value,result):
    #Determine how much true/false value
    true_node = []
    false_node = []
    i = 0
    while i < len(value):
        if value[i]:
            true_node.append(result[i])
        else:
            false_node.append(result[i])
        i += 1
    true, false = nb_true_false(true_node)
    gini_true_node = 1-(true/(true+false))**2 - (false/(true+false))**2

    true, false = nb_true_false(false_node)
    gini_false_node = 1-(true/(true+false))**2 - (false/(true+false))**2

    gini = (len(true_node)/(len(true_node)+len(false_node)))*gini_true_node + (len(false_node)/(len(true_node)+len(false_node)))*gini_false_node
    
    return gini

def gini_int(value,result):
    value.sort()
    i = 0
    mean = []
    while i < len(value) - 1:
        #if value[i] == value[i+1]:
         #   value[i+1] = np.random.normal(loc= value[i], scale=1*(10**-12))    
        m = (value[i] + value[i+1])/2
        mean.append(m)
        i+=1

    results= []
    for m in mean:
        true_1 = 0
        false_1 = 0
        true_2 = 0
        false_2 = 0
        i = 0
        left = []
        right = []
        while i < len(value):
            if value[i] <= m:
                left.append(result[i])
            else:
                right.append(result[i])
            i+=1
        left_freq = dict(Counter(left))
        right_freq = dict(Counter(right))
        #print(right_freq)
        #len_1 = true_1 + false_1
        #len_2 = true_2 + false_2
        gini_1 = 1
        for key in left_freq:
            gini_1 -= (left_freq[key]/len(left))**2
        #gini_1 = 1 - (true_1/(true_1+false_1))**2 - (false_1/(true_1+false_1))**2
        gini_2 = 1
        for key in right_freq:
            gini_2 -= (right_freq[key]/len(right))**2
        #gini_2 = 1 - (true_2/(true_2+false_2))**2 - (false_2/(true_2+false_2))**2
        gini = (len(left)/(len(left)+len(right)))*gini_1 + (len(right)/(len(right)+len(left)))*gini_2
        results.append(gini)

    index = results.index(min(results))
    gini = min(results)
    
    
    return gini, index
   
def nb_true_false(node):
    true = 0
    false = 0
    for i in node:
        if i:
            true += 1
        else:
            false += 1
    return true,false

def check_impurity(data,target):
    target_class = target[data[0][1]]
    for elem in data:
        if target[elem[1]] != target_class:
            return False          
    return True


gini, feature_opt, left_dataset,right_dataset,left_target, right_target = gini_optimal(X,t)

print("We divided using the %s feature which has a gini of %f." %(feature_opt,gini))
print("True answers : %s" %len(left_dataset))
print("False answers : %s \n" %len(right_dataset))

print(len(right_target))
print(len(right_dataset))

gini, feature_opt, left_dataset,right_dataset, left_target, right_target = gini_optimal(right_dataset,right_target)

print("We divided using the %s feature which has a gini of %f." %(feature_opt,gini))
print("True answers : %s" %len(left_dataset))
print("False answers : %s \n" %len(right_dataset))

gini, feature_opt, left_dataset,right_dataset, left_target, right_target = gini_optimal(right_dataset,right_target)

print("We divided using the %s feature which has a gini of %f." %(feature_opt,gini))
print("True answers : %s" %len(left_dataset))
print("False answers : %s \n" %len(right_dataset))
