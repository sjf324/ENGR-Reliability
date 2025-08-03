import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import weibull_min, norm

beta = 4  # Shape parameter
eta = 800  # Scale parameter


mu = 600  # Mean load
sigma = 100  # Standard deviation of the load

num_samples = 1_000_000
strength_samples = weibull_min.rvs(c=beta, scale=eta, size=num_samples)
load_samples = norm.rvs(loc=mu, scale=sigma, size=num_samples)


reliability = np.mean(strength_samples > load_samples)
probability_of_failure = 1 - reliability

print(f"Reliability of the system: {reliability:.4f}")
print(f"Probability of failure: {probability_of_failure:.4f}")


x = np.linspace(0, 1500, 1000)


pdf_strength = weibull_min.pdf(x, c=beta, scale=eta)
pdf_load = norm.pdf(x, loc=mu, scale=sigma)


plt.figure(figsize=(12, 8))
plt.plot(x, pdf_strength, label='Insulator Strength (Weibull)')
plt.plot(x, pdf_load, label='Bending Load (Normal)')


intersection_idx = np.argmin(np.abs(pdf_strength - pdf_load))
intersection_x = x[intersection_idx]


plt.fill_between(x, 0, np.minimum(pdf_strength, pdf_load), color='gray', alpha=0.5, label='Region of Interference')


plt.title(f'Reliability Analysis of Ceramic Insulator\nReliability = {reliability:.4f}', fontsize=16)
plt.xlabel('Force (N)', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True)
plt.show()