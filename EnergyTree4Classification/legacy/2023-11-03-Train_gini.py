# Loves popcorn, Loves sodan, Age, Loves cool as ice (try predict)
Dataset = [[True,True,7,False],
           [True,True,7,False],
           [True,False,12,False],
           [False,True,18,True],
           [False,True,35,True],
           [True,True,38,True],
           [True,False,50,False],
           [False,False,83,False],
           [False,False,83,False]]

#assume target is last column
def gini_optimal(dataset):
    feature_opt = 0
    gini = 1
    local_index_gini_int = None
    nb_features = len(dataset[0])
    feature = 0
    while feature < nb_features-1:
        value = []
        result = []
        for line in dataset:
            value.append(line[feature])
            result.append(line[nb_features-1])
        type_feature = type(value[0])
        if type_feature == type(True):
            local_gini = gini_bool(value,result)
        else:
            local_gini, local_index_gini_int = gini_int(value,result)
           
        if local_gini < gini:
            gini = local_gini
            index_gini_int = local_index_gini_int 
            feature_opt = feature
            
        feature += 1
    
    #Create new dataset w/o the data already used
    new_dataset = []
    answers_dataset = []
    nb_elem = 0
    for element in dataset:
        new_element = []
        i = 0
        while i < len(element):
            if i != feature_opt:
                new_element.append(element[i])
            else:
                answers_dataset.append((element[i],element[len(element)-1],nb_elem))
            i += 1
        new_dataset.append(new_element)    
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
            
    #Check if still impurity in new nodes
    if check_impurity(true_answers) and check_impurity(false_answers):
        return gini,feature_opt, new_dataset, true_answers, false_answers
    else:
        if check_impurity(true_answers):
            for elem in true_answers:
                new_dataset.pop(elem[1])
        if check_impurity(false_answers):
            false_answers.reverse()
            for elem in false_answers:
                new_dataset.pop(elem[1])
    
    return gini,feature_opt, new_dataset, true_answers, false_answers
    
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
        while i < len(value):
            if value[i] <= m:
                if result[i]:
                    true_1 += 1
                else:
                    false_1 += 1
            else:
                if result[i]:
                    true_2 +=1
                else:
                    false_2 += 1
            i+=1
        len_1 = true_1 + false_1
        len_2 = true_2 + false_2
        gini_1 = 1 - (true_1/(true_1+false_1))**2 - (false_1/(true_1+false_1))**2
        gini_2 = 1 - (true_2/(true_2+false_2))**2 - (false_2/(true_2+false_2))**2
        gini = (len_1/(len_1+len_2))*gini_1 + (len_2/(len_2+len_1))*gini_2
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

def check_impurity(data):
    value = data[0][0]
    for elem in data:
        if elem[0] != value:
            return False          
    return True


gini, feature_opt, new_dataset, true_answers,false_answers = gini_optimal(Dataset)

print("We divided using the %s feature which has a gini of %f." %(feature_opt,gini))
print("True answers : %s" %true_answers)
print("False answers : %s \n" %false_answers)

gini, feature_opt, new_dataset, true_answers,false_answers = gini_optimal(new_dataset)

print("We divided using the %s feature which has a gini of %f." %(feature_opt,gini))
print("True answers : %s" %true_answers)
print("False answers : %s \n" %false_answers)