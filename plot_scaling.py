import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
parameter_df = pd.read_csv("parameter_sweep.csv")
data_df = pd.read_csv("data_sweep.csv")
parameters=parameter_df["parameters"].values
parameter_loss=parameter_df["best_validation_loss"].values
tokens=data_df["training tokens"].values
data_loss=data_df["best_validation_loss"].values
log_tokens=np.log(tokens)
log_data_loss=np.log(data_loss)
log_parameters=np.log(parameters)
log_parameter_loss=np.log(parameter_loss)
slope_N,intercept_N=np.polyfit(log_parameters,log_parameter_loss,1)
alpha_N=-slope_N
slope_D,intercept_D=np.polyfit(log_tokens,log_data_loss,1)
alpha_D=-slope_D
gamma=alpha_N/alpha_D
plt.figure(figsize=(8,6))

plt.scatter(
    log_parameters,
    log_parameter_loss,
    label="Measured Data"
)
parameter_fit=slope_N*log_parameters+intercept_N
data_fit=slope_D*log_tokens+intercept_D
plt.plot(
    log_parameters,
    parameter_fit,
    label="Best Fit"
)
plt.xlabel("log(Parameter Count)")
plt.ylabel("log(Validation Loss)")
plt.title("Parameter Scaling Law")
plt.legend()
plt.savefig("parameter_scaling.png")
plt.grid(True)
plt.figure(figsize=(8,6))
plt.scatter(log_tokens,log_data_loss,label="Measured Data")
plt.plot(log_tokens,data_fit,label="Best Fit")
plt.xlabel("log(Training Tokens)")
plt.ylabel("log(Validation Loss)")
plt.title("Data Scaling Law")
plt.legend()
plt.savefig("data_scaling.png")
plt.grid(True)