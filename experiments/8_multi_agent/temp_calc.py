import numpy as np
import matplotlib.pyplot as plt
tau = 500000
init_temperature = 1.0
final_temperature = 0.05
Episodes = np.arange(1, 100001)
Episode_length = 13
policy_frequency = 1
number_of_agents = 1
t = Episodes * Episode_length * policy_frequency * number_of_agents
current_temperature = final_temperature + (init_temperature - final_temperature) * np.exp(-t / tau)
print(current_temperature)
plt.plot(Episodes, current_temperature)
plt.xlabel('Episodes')
plt.ylabel('Temperature')
plt.title('Temperature Decay over Episodes')
plt.grid()
plt.savefig('temperature_decay.png')
print("Temperature decay plot saved as 'temperature_decay.png'")