import graphviz
import numpy as np
class tree_visualisation():
    """
    This class contains all the functions we need to visualize a decision tree. To do so, we use graphviz (https://graphviz.org/) which is an open source
    graph visualization software. This class offers the possibility to create a .gv file that contains our decision tree in the DOT language (used by graphviz)
    and the visualization of it in a pdf file.
    """
    
    def __init__(self, data, format_out= 'pdf'):
        """
        This is the constructor of the class, it creates the directed graph of the tree and collect the data.
        
        Parameters:
        -----------
            (List) data: The data of the tree.
            (String) format_out: define the format of the document given in output (you can find all the outputs to choose from at https://graphviz.org/docs/outputs/).
        """
        # Create the directed graph
        self.tree = graphviz.Digraph('./src/Classification_tree', node_attr={'shape': 'plaintext'}, format = format_out)
        
        # Collect the data
        self.data = data
        
        # Initiate the number of left/right nodes
        self.left = 0
        self.right = 0

    def build_graph(self,data, target_set = None, parent_node = 'root', accuracy = None):
        """
        This is the main function of the class, it visualizes each node of the tree. Therefore, this is a recursive function.
        Like the algorithm in the Energy4Tree class, it creates the tree left to right.

        Parameters:
        -----------
            (List) data: The data of the tree.
            (List, optional) target_set: The list of all distinct targets. Defaults to None.
            (String, optional) parent_node: The name of the parent node. Defaults to 'root'.
            (List, optional) accuracy: The scores of the model used to compute de information gain (see Energy4Tree class). Defaults to None.
        """
        
        # Separate the root, left side and right side data of the tree.
        left = data[1]
        right = data[2]
        
        # Add root
        if parent_node == 'root':
            root = data[0]
            target = list(root[4])
            target_set = set(target)
            html_cells = ""
            precision = str(root[5][0]).split(".")[1]
            for targ in target_set:
                occ = target.count(targ)
                html_cells += "<TD> {} </TD> \n".format(occ)    
            
            self.tree.node('root','''<
                           <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                           <TR>
                                <TD colspan = "{}"> {} &le; {} <BR/> accuracy of the logistic regression model = {}% <BR/> gain = {} </TD>
                           </TR>
                           <TR> 
                                {}
                           </TR>
                           </TABLE>>'''.format(len(target_set),root[0],root[2] ,precision, round(root[3],3) , html_cells))
                           
            
        # Add left side
        # If they are no nodes remaining after this node
        if len(left) == 1:
            html_cells = ""
            # If we don't have a leaf
            if type(left[0]) == list:
                for target in target_set:
                    occ = np.count_nonzero(left[0] == target)
                    html_cells += "<TD> {} </TD> \n".format(occ)
                self.tree.node('left_'+str(self.left),'''<
                            <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                            <TR>
                                <TD colspan = "{}"> accuracy of the logistic regression model = {}% </TD>
                            </TR>
                            <TR>
                                    {}
                            </TR>
                            </TABLE>>'''.format(len(target_set),str(format(accuracy[1],'.2f')).split(".")[1],html_cells))
            # If we have a leaf
            else:
                occurence = list(left[0][1])
                if len(left[0][1]) == 1 :
                    html_cells += "We have a leaf of class {} <BR/> appearing {} time".format(left[0][0], occurence.count(left[0][0]))
                else :
                    html_cells += "We have a leaf of class {} <BR/> appearing {} times".format(left[0][0], occurence.count(left[0][0]))
                self.tree.node('left_'+str(self.left),'''<
                            <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                            <TR>
                                    <TD> {} </TD>
                            </TR>
                            </TABLE>>'''.format(html_cells))
            self.tree.edge(parent_node,'left_'+str(self.left))
            self.left += 1
        # If there are other nodes after this node
        else:
            target = list(left[0][4])
            html_cells = ""
            test = left[0][5][0]
            precision = str(format(left[0][5][0],'.2f')).split(".")[1]
            for targ in target_set:
                occ = target.count(targ)
                html_cells += "<TD> {} </TD> \n".format(occ)  
            self.tree.node('left_'+str(self.left),'''<
                           <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                           <TR>
                                <TD colspan = "{}"> {} &le; {} <BR/> accuracy of the logistic regression model = {}% <BR/> gain = {} </TD>
                           </TR>
                           <TR>
                                {}
                           </TR>
                           </TABLE>>'''.format(len(target_set),left[0][0],left[0][2] ,precision , round(left[0][3],3),html_cells))
            self.tree.edge(parent_node,'left_'+str(self.left))
            self.left += 1
            self.build_graph(left,parent_node = 'left_'+str(self.left-1), target_set = target_set, accuracy = left[0][5])
        
        # Add right side
        if len(right) == 1:
            html_cells = ""
            # If we don't have a leaf
            if type(right[0]) == list:
                for target in target_set:
                    occ = np.count_nonzero(right[0] == target)
                    html_cells += "<TD> {} </TD> \n".format(occ)
                self.tree.node('right_'+str(self.right),'''<
                            <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                            <TR> 
                                <TD colspan = "{}"> accuracy of the logistic regression model = {}% </TD>
                            </TR>
                            <TR>
                                    {}
                            </TR>
                            </TABLE>>'''.format(len(target_set),str(format(accuracy[2], '.2f')).split(".")[1],html_cells))
            # If we have a leaf
            else:
                occurence = list(right[0][1])
                if len(right[0][1]) == 1 :
                    html_cells += "We have a leaf of class {} <BR/> appearing {} time".format(right[0][0], occurence.count(right[0][0]))
                else :
                    html_cells += "We have a leaf of class {} <BR/> appearing {} times".format(right[0][0], occurence.count(right[0][0]))
                self.tree.node('right_'+str(self.right),'''<
                            <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                            <TR>
                                    <TD> {} </TD>
                            </TR>
                            </TABLE>>'''.format(html_cells))
            self.tree.edge(parent_node,'right_'+str(self.right))
            self.right += 1
        # If there are other nodes after this node
        else:
            target = list(right[0][4])
            html_cells = ""
            precision = str(format(right[0][5][0],'.2f')).split(".")[1]
            for targ in target_set:
                occ = target.count(targ)
                html_cells += "<TD> {} </TD> \n".format(occ)  
            self.tree.node('right_'+str(self.right),'''<
                           <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
                           <TR>
                                <TD colspan = "{}"> {} &le; {} <BR/> accuracy of the logistic regression model = {}% <BR/> gain = {} </TD>
                           </TR>
                           <TR>
                                {}
                           </TR>
                           </TABLE>>'''.format(len(target_set),right[0][0],right[0][2] ,precision, round(right[0][3],3), html_cells))
            self.tree.edge(parent_node,'right_'+str(self.right))
            self.right += 1
            a = right[0][5]
            self.build_graph(right,parent_node = 'right_'+ str(self.right-1), target_set = target_set, accuracy = right[0][5])
        

    def view(self):
        """
        This function is used to visualize the .gv file created according to the tree data.
        """
        self.tree.view()