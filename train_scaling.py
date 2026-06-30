import math
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from models import GPT
from models import train_loader
from models import val_loader
from models import vocab_size
from models import train_tokens,ShakespeareDataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

batch_size = 32
learning_rate = 3e-4
max_steps = 3000
eval_interval = 100
dropout = 0.1

def count_non_embedding_params(model):

    total = 0

    for name, parameter in model.named_parameters():

        if "embed" not in name and "lm_head" not in name:
            total += parameter.numel()

    return total

MODEL_CONFIGS={
    "Tiny":{
        "num_layers": 2,
        "d_model": 64,
        "num_heads": 2,
        "context_length": 128},
    "Small":{
        "num_layers": 4,
        "d_model": 128,
        "num_heads": 4,
        "context_length": 256},
    "Medium":{ 
        "num_layers": 6,
        "d_model": 256,
        "num_heads": 8,
        "context_length": 256}}


def evaluate(model,dataloader):
    model.eval()
    total_loss=0
    with torch.no_grad():
        for x,y in dataloader:
            x=x.to(device)
            y=y.to(device)
            logits=model(x)
            logits=logits.reshape(-1,logits.size(-1)) # for cross entropy
            targets=y.reshape(-1)
            loss=F.cross_entropy(logits,targets)
            total_loss+=loss.item()
    average_loss=total_loss/len(dataloader)
    model.train()
    return average_loss


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    max_steps,
eval_interval):
    model.train()
    best_val_loss=float("inf")
    train_losses=[] #for plotting
    val_losses=[]# for plotting
    steps=0
    while steps< max_steps:
        for x,y in train_loader:
            x=x.to(device)
            y=y.to(device)
            optimizer.zero_grad()
            logits=model(x)
            logits=logits.reshape(-1,logits.size(-1))
            targets=y.reshape(-1)
            loss=F.cross_entropy(logits,targets)
            loss.backward()       
            optimizer.step()        
            train_losses.append(loss.item())
            steps+=1
            if steps>max_steps:
                break
            if steps%eval_interval==0:
                val_loss=evaluate(model,val_loader)
                val_losses.append(val_loss)
                if val_loss<best_val_loss:
                    best_val_loss=val_loss
                print(f"step{steps}/{max_steps}\n train_loss:{loss.item()} \n validation_loss:{val_loss}")
        
        
    return {"best_val_loss":best_val_loss,"train_losses":train_losses,"val_losses":val_losses}
            
parameter_results=[]

for model_name,config in MODEL_CONFIGS.items():
    print(f"training {model_name} model")
    print("-"*50)
    model=GPT(vocab_size=vocab_size,context_length=config["context_length"],d_model=config["d_model"],num_heads=config["num_heads"],num_layers=config["num_layers"],dropout=0.1)
    model=model.to(device)
    non_embedding=count_non_embedding_params(model)
    print(f"non embedding parameters:{non_embedding}")
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    results=train_model(model=model,train_loader=train_loader,val_loader=val_loader,optimizer=optimizer,max_steps=3000,eval_interval=100)
    parameter_results.append({"model":model_name,"parameters":non_embedding,"best_validation_loss":results["best_val_loss"]})
df=pd.DataFrame(parameter_results)
df.to_csv("parameter_sweep.csv",index=False)


data_results=[]

data_percentage=[10,25,50,100]
def get_data(tokens,percentage):
    size=int(len(tokens)*percentage/100)
    return tokens[:size]

for p in data_percentage:
    part_data=get_data(train_tokens,p)
    train_dataset_sweep=ShakespeareDataset(part_data,context_length=256)
    train_loader_sweep=DataLoader(train_dataset_sweep,batch_size=32,shuffle=True)
    small_model= GPT(
        vocab_size=vocab_size,
        context_length=256,
        d_model=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1)
    small_model=small_model.to(device)
    optimizer=torch.optim.Adam(small_model.parameters(),lr=3e-4)
    results=train_model(model=small_model,train_loader=train_loader_sweep,val_loader=val_loader,optimizer=optimizer,max_steps=3000,eval_interval=100)
    data_results.append({"dataset percentage":p,"training tokens":len(part_data),"best_validation_loss":results["best_val_loss"]})
df=pd.DataFrame(data_results)
df.to_csv("data_sweep.csv",index=False)