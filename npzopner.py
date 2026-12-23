import numpy as np

x= 'experiments/stage2_multi_record_pilot/projector_best.npz'
# Load the .npz file
with np.load(x) as data:
  # 1. List all array names inside the archive
  print('Keys:', data.files)

  # 2. Access a specific array using its key name
  first_array = data['weight']  # Replace 'arr_0' with your actual key name
  print(first_array)
