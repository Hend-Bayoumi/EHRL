# -*- coding: utf-8 -*-


from __future__ import print_function
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np




# DNN network for memory
class MemoryDNN:
    def __init__(
        self,
        net,
        learning_rate = 0.001,
        training_interval=10, 
        batch_size=100,  # the amount of memory required to store a single batch of data during the training
        memory_size=1000,
        output_graph=False
    ):

        self.net = net  # the size of the DNN
        self.training_interval = training_interval      # learn every #training_interval
        self.lr = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        
        # store all binary actions
        self.enumerate_actions = []

        # stored # memory entry
        self.memory_counter = 1

        # store training cost
        self.cost_his = []

        # initialize zero memory [h, m]
        self.memory = np.zeros((self.memory_size, self.net[0] + self.net[-1]))

        # construct memory network
        self._build_net()
#--------------------------building DNN network---------------------------#
    def _build_net(self):
        self.model = keras.Sequential([
                    layers.Dense(self.net[1], activation='ReLU'),  # the first hidden layer
                    layers.Dense(self.net[2], activation='ReLU'),  # the second hidden layer
                    layers.Dense(self.net[-1], activation='sigmoid')  # the output layer
                ])
# adam is an optimization algorithm that is used to train DNN, it adjusts the learning rate for each parameter of the DNN based on the gradient of the loss function. 
        #self.model.compile(optimizer=keras.optimizers.Adam(lr=self.lr), loss=tf.losses.binary_crossentropy, metrics=['accuracy'])
        self.model.compile(optimizer=keras.optimizers.Nadam(lr=self.lr), loss=tf.losses.binary_crossentropy, metrics=['accuracy'])
#--------------------- replace the old memory with new memory-------------#
    def remember(self, h, m):
        # replace the old memory with new memory
        idx = self.memory_counter % self.memory_size #This calculates the index of the oldest memory in the buffer.
        self.memory[idx, :] = np.hstack((h, m)) #The np.hstack() function stacks the hidden state and memory state"h,m" into a single array.

        self.memory_counter += 1
#-----------------------adding new entries to the model's memory---------#
    def encode(self, h, m):  #responsible for adding new entries to the model's memory
        # encoding the entry
        self.remember(h, m)
        # train the DNN every 10 step
#        if self.memory_counter> self.memory_size / 2 and self.memory_counter % self.training_interval == 0:
        if self.memory_counter % self.training_interval == 0:
            self.learn()
#--------------------------random batch and training-----------------------#
    def learn(self):
        # sample batch memory from all memory
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]
        
        h_train = batch_memory[:, 0: self.net[0]] #slices the batch_memory array into two arrays h_train, m_train
        m_train = batch_memory[:, self.net[0]:]
        
        # print(h_train)          # (128, 10)
        # print(m_train)          # (128, 10)

        # train the DNN
        hist = self.model.fit(h_train, m_train, verbose=0) #The verbose=0 parameter specifies that the model should not print any output during training.
        self.cost = hist.history['loss'][0]
        assert(self.cost > 0)
        self.cost_his.append(self.cost)
#-------------------------- decoding h,k,mode---------------#
    def decode(self, h, k = 1, mode = 'OP'):
        # to have batch dimension when feed into tf placeholder
        h = h[np.newaxis, :]

        m_pred = self.model.predict(h)
# used to decode the output of a neural network model. The method takes an input array h, the number of output values k, and the decoding mode mode as parameters. The method adds a new axis to the input array and uses the predict() method of the neural network model to obtain the predicted output values.
        if mode == 'OP':
            return self.knm(m_pred[0], k)
        elif mode == 'KNN':
            return self.knn(m_pred[0], k)
        elif mode == 'off':
            return self.off(m_pred[0], k)
        else:
            print("The action selection must be 'OP' or 'KNN'")
    #------------------ code for order preserving quantization--------------#
    def knm(self, m, k = 1):
        # return k order-preserving binary actions
        m_list = []
        # generate the ﬁrst binary ofﬂoading decision with respect to equation (9)
        m_list.append(1*(m>0.5))
        
        if k > 1:
            # generate the remaining K-1 binary ofﬂoading decisions with respect to equation (10)
            m_abs = abs(m-0.5)
            idx_list = np.argsort(m_abs)[:k-1]
            for i in range(k-1):
                if m[idx_list[i]] >0.5:
                    # set the \hat{x}_{t,(k-1)} to 0
                    m_list.append(1*(m - m[idx_list[i]] > 0))
                else:
                    # set the \hat{x}_{t,(k-1)} to 1
                    m_list.append(1*(m - m[idx_list[i]] >= 0))

        return m_list
    #------------------ code for KNN quantization--------------#
    def knn(self, m, k = 1):
        # list all 2^N binary offloading actions
        if len(self.enumerate_actions) == 0:
            import itertools
            self.enumerate_actions = np.array(list(map(list, itertools.product([0, 1], repeat=self.net[0]))))

        # the 2-norm
        sqd = ((self.enumerate_actions - m)**2).sum(1)
        idx = np.argsort(sqd)
        return self.enumerate_actions[idx[:k]]
        
    def off(self, m, k = 1):
        # return k order-preserving binary actions
        m_list = []
        # generate the ﬁrst binary ofﬂoading decision with respect to equation (9)
        m_list.append(0)
        
        if k > 1:
        
                    m_list.append(0)

        return m_list
#----------------------method to plot figure 1-------------------#
    def plot_cost(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(15,8))
        ax.set_facecolor('white')
        plt.plot(np.arange(len(self.cost_his))*self.training_interval, self.cost_his,'g')
        plt.ylabel('Training Loss', fontsize=20)
        plt.xlabel('Time Frames', fontsize=20)
        plt.xticks(fontsize=18)  # X-axis tick label size
        plt.yticks(fontsize=18)  # Y-axis tick label size
        plt.grid(False)
        ax.spines['top'].set_linewidth(1)  # Top border
        ax.spines['right'].set_linewidth(1)  # Right border
        ax.spines['bottom'].set_linewidth(1)  # Bottom border
        ax.spines['left'].set_linewidth(1)  # Left border
     
        # Set border color
        ax.spines['top'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.spines['bottom'].set_color('black')
        ax.spines['left'].set_color('black')
        plt.show()
