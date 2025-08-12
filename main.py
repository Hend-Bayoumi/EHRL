# -*- coding: utf-8 -*-


import scipy.io as sio                    
import numpy as np                         
from memory import MemoryDNN
from optimization import newtons_raphson
import time
import matplotlib.pyplot as plt

    #------------- method to plot latency------------------------#

def plt_latency():       
    plt.figure(figsize=(8,6))
    plt.plot(sorted_latency*1000, cdf, color='blue', linewidth=2, label='Latency CDF')
    plt.xlabel('Latency (approx, 1 / computation rate) ms', fontsize=14)
    plt.ylabel('CDF', fontsize=14)
    plt.grid(True)
    plt.title('Latency CDF', fontsize=16)
    #plt.xlim(0, 0.5)
    plt.show()
    
    #------------- method to plot energy utilization------------------------#

def plt_energyutil():
    plt.figure(figsize=(8,6))
    plt.plot(energy_util_list, label='WPT Time Fraction (β)')
    plt.xlabel('Time Frame', fontsize=14)
    plt.ylabel('Energy Utilization Proxy', fontsize=14)
    plt.title('Harvested Energy Utilization over Time', fontsize=16)
    plt.grid(True)
    plt.legend()
    plt.show()

#------------- method to plot figure 3------------------------#
def plot_rate( rate_his, rolling_intv =50):
    import matplotlib.pyplot as plt 
    import pandas as pd        
    import matplotlib as mpl

  
    rate_array =np.asarray(rate_his)
    df = pd.DataFrame(rate_his)


    mpl.style.use('seaborn')
    fig, ax = plt.subplots(figsize=(15,8))

    ax.set_facecolor('white')
  
    plt.plot(np.arange(len(rate_array))+1, np.hstack((df.rolling(rolling_intv, min_periods=1).mean().values)), 'r') # 'r' is the value of the graph color
    plt.ylabel('Normalized Computation Rate', fontsize=20)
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
#------------------------ method to save data into text file----------------#
def save_to_txt(rate_his, file_path):
    with open(file_path, 'w') as f:
        for rate in rate_his:
            f.write("%s \n" % rate)

            


if __name__ == "__main__":

    
    N =10           # number of users
    n =3000         # number of time frames
    K = N                   # initialize K = N
    decoder_mode = 'OP'    # the quantization  'OP' (Order-preserving) 
    Memory = 1024          # capacity of memory structure
    Delta =32        # Update interval for adaptive K "update the variable K every 32 steps"

    print('#user = %d, #channel=%d, K=%d, decoder = %s, Memory = %d, Delta = %d'%(N,n,K,decoder_mode, Memory, Delta))
    # Load data
    channel = sio.loadmat('./data/data_%d' %N)['input_h'] #used to load a specific variable"input_h (wireless channel gain)" from a MATLAB file into a Python variable"channel" using the loadmat() function from the scipy.io module.
    rate = sio.loadmat('./data/data_%d' %N)['output_obj'] # used to load a specific variable"output_obj (weighted sum computation rate)" from a MATLAB file into a Python variable"rate" using the loadmat() function from the scipy.io module.this rate is only used to plot figures; never used to train DROO.

    # increase h to close to 1 for better training; it is a trick widely adopted in deep learning
    channel = channel * 1000000
    split_idx = int(.8* len(channel))
    num_test = min(len(channel) - split_idx, n - int(.8* n))

    mem = MemoryDNN(net = [N, 120, 80, N],
                    learning_rate = 0.001,
                    training_interval=10,
                    batch_size=128,
                    memory_size=Memory
                    )

    start_time=time.time()
    rate_his = []
    rate_his_ratio = []
    mode_his = [] 
    k_idx_his = [] 
    K_his = []
    latency_list = []       # to store latency values for each frame
    energy_util_list = []   # to store β (energy utilization proxy)

    for i in range(n):
        if i % (n//10) == 0:
            print("%0.1f"%(i/n))  
        if i> 0 and i % Delta == 0:
            # index counts from 0
            if Delta > 1:
                max_k = max(k_idx_his[-Delta:-1]) +1;
            else:
                max_k = k_idx_his[-1] +1;
            K = min(max_k +1, N)

        if i < n - num_test:
            # training
            i_idx = i % split_idx
        else:
            # testing
            i_idx = i - n + num_test + split_idx

        g = channel[i_idx,:] 

        m_list = mem.decode(g, K, decoder_mode)
       
        

        r_list = []
        for m in m_list:
            r_list.append(newtons_raphson(g/1000000, m)[0]) 
            best_index = np.argmax(r_list)
            best_m = m_list[best_index]
            sum_rate_val, beta_val, taus_val = newtons_raphson(g/1e6, best_m)
            latency_list.append((5e6/ sum_rate_val)*1000) # approximate latency
            energy_util_list.append(beta_val)  # fraction of time for WPT (proxy for energy usage)
             
        
        mem.encode(g, m_list[np.argmax(r_list)])
        
        rate_his.append(np.max(r_list))
        rate_his_ratio.append(rate_his[-1] / rate[i_idx][0])
        k_idx_his.append(np.argmax(r_list))
        K_his.append(K)
        mode_his.append(m_list[np.argmax(r_list)])
        result=[]
        for val in rate_his:
            result.append((val/max(r_list)))
    
    sorted_latency = np.sort(latency_list)
    cdf = np.arange(1, len(sorted_latency) + 1) / len(sorted_latency)
    
    total_time=time.time()-start_time
    mem.plot_cost()
    plot_rate(result)
    plt_latency()
    plt_energyutil()

    print("Averaged normalized computation rate:",(sum(rate_his_ratio[-num_test: -1]))/num_test)
    print("last computation rate:",(rate_his_ratio[num_test]))
    print('Total time consumed:%s'%total_time)
    print('Average time per channel:%s'%(total_time/n))
    print("maximum computation rate= ", max(r_list) /10**12)

    # save data into txt
    save_to_txt(k_idx_his, "k_idx_his.txt")
    save_to_txt(K_his, "K_his.txt")
    save_to_txt(mem.cost_his, "cost_his.txt")
    save_to_txt(rate_his_ratio, "rate_his_ratio.txt")
    save_to_txt(mode_his, "mode_his.txt")
