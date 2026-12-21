import pandas as pd
import numpy as np

# using pandas to read csv file
data = pd.read_csv('levellab.csv')
# using npy to save as numpy
np.save('levellab.npy', data)