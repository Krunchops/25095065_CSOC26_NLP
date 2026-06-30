import torch
import torch.nn as nn
import math
import torch.nn.functional as F


#vocab_size is the number of unique tokens in the model's vocab.
#d_model is the dimension of embedding of each token.
class TokenEmbedding(nn.Module):
    def __init__(self,vocab_size,d_model):   
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,d_model)
    def forward(self,x):
        return self.embedding(x)

#FOR THE MODEL TO HAVE A SENSE OF SEQUENCE WE USE POSITIONAL ENCODINGS.
class PositionalEmbedding(nn.Module):
    def __init__(self,context_length,d_model):
        super().__init__()
        self.embedding= nn.Embedding(context_length,d_model)
    def forward(self,x):
        B,T=x.shape #B->Batch size, T-> sequencelength
        positions=torch.arange(T,device=x.device)
        return self.embedding(positions)
    

# NOW WE ADD BOTH THE EMBEDDINGS (TOKEN + POSITIONAL)
class InputEmbedding(nn.Module):
    def __init__(self,vocab_size,context_length,d_model,dropout):
        super().__init__()
        self.token_embedding=TokenEmbedding(vocab_size,d_model)
        self.positional_embedding=PositionalEmbedding(context_length,d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):
        token=self.token_embedding(x)
        position=self.positional_embedding(x)
        x=token+position
        x=self.dropout(x)
        return x
    

class LayerNorm(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.layer_norm=nn.LayerNorm(d_model)
    def forward(self,x):
        return self.layer_norm(x)



# head_dim-> each head focuses on different realtionships of the data
#bias is False because 

class Head(nn.Module):
    def __init__(self,d_model,head_size,context_length,dropout):
        super().__init__()
        self.head_size=head_size
        self.query=nn.Linear(d_model,head_size,bias=False)
        self.key=nn.Linear(d_model,head_size,bias=False)
        self.value=nn.Linear(d_model,head_size,bias=False)
        self.register_buffer("tril",torch.tril(torch.ones(context_length,context_length)))
        self.attn_dropout=nn.Dropout(dropout)
        self.proj=nn.Linear(d_model,d_model)
        self.resid_dropout=nn.Dropout(dropout)
    def forward(self,x,return_attention=False):
        Q=self.query(x)
        K=self.key(x)
        V=self.value(x)
        scores=Q@K.transpose(-2,-1)
        scores=scores/math.sqrt(self.head_size)
        T=x.shape[1]
        scores=scores.masked_fill(self.tril[:T,:T]==0,float("-inf")) #replaces 0 with - inf and it becomes zero after softmax so we use -inf here
        weights=torch.softmax(scores,dim=-1)
        weights=self.attn_dropout(weights)
        
        out=weights@V
        if return_attention:
            return out,weights
        return out



#here we just combine multiple number of heads in ModuleList (i had to use it as then i would not have to write all the heads manually again and again.

class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads,d_model,context_length,dropout):
        super().__init__()
        head_size=d_model//num_heads
        self.heads=nn.ModuleList([Head(d_model,head_size,context_length,dropout) for _ in range(num_heads)])
        self.proj=nn.Linear(d_model,d_model)
        self.resid_dropout=nn.Dropout(dropout)
    def forward(self,x):
        out=torch.cat([head(x) for head in self.heads],dim=-1)
        out=self.proj(out)
        out=self.resid_dropout(out)
        return out


# this is the layer of vanilla transformer as given in the paper.
#we do 4*d_model so that it can extract more features. 
#GELU instead of RELU as it is more smooth. RELU is rigid.
class FeedForward(nn.Module):
    def __init__(self,d_model,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d_model,4*d_model),nn.GELU(),nn.Linear(4*d_model,d_model),nn.Dropout(dropout))
    def forward(self,x):
        return self.net(x)
    

#we use pre layer norm here (normalizing the input) (ln1)
#By adding the original x(residual connection/skip connection) to the output of the attention layer, we allow the model to retain original information
#ln2 normalizes the output of the attention stage
class TransformerBlock(nn.Module):
    def __init__(self,d_model,num_heads,context_length,dropout):
        super().__init__()
        self.ln1=LayerNorm(d_model)
        self.attention=MultiHeadAttention(num_heads,d_model,context_length,dropout)
        self.ln2=LayerNorm(d_model)
        self.ffn=FeedForward(d_model,dropout)
    def forward(self,x):
        x=x+self.attention(self.ln1(x))
        x=x+self.ffn(self.ln2(x))
        return x
    

#WITHOUT WEIGHT TYING , WE WOULD HAVE TWO DIFFERENT MATRICES-> ONE FOR INPUT AND ONE FOR OUTPUT. AND THE PARAMETERS WOULD ALSO HAVE INCREASED WITHOUT WEIGHT TYING. BUT THE LEARNING COULD BE MORE FLEXIBLE , IT COULD LEARN MORE REPRESENTATIONS OF AN EMBEDDING.
#weight tying to enforce similarity between the embeddings of the input and searching for the correct output.

class GPT(nn.Module):
    def __init__(self,vocab_size,context_length,d_model,num_heads,num_layers,dropout):
        super().__init__()
        self.embedding = InputEmbedding(vocab_size,context_length,d_model,dropout)
        self.blocks=nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(
                TransformerBlock(d_model,num_heads,context_length,dropout))
        self.ln=LayerNorm(d_model)
        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        self.lm_head.weight = self.embedding.token_embedding.embedding.weight #weight tying
    def forward(self,x):
        x=self.embedding(x)
        for block in self.blocks:
            x=block(x)
        x=self.ln(x)
        logits=self.lm_head(x)
        return logits
    
#CUSTOM DATA PIPELINE USING TINYSHAKESPEARE DATASET.
with open("input.txt","r" ,encoding="utf-8") as f:
    text=f.read()
#THESE ARE ALL THE UNIQUE CHARACTERS IN THE DATASET
chars=sorted(list(set(text)))
vocab_size=len(chars)
print(vocab_size)

stoi={ch:i for i ,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}

def encode(text):
    return [stoi[c] for c in text]
def decode(tokens):
    return "".join([itos[i] for i in tokens])

tokens=encode(text)
tokens=torch.tensor(tokens,dtype=torch.long)

split=int(0.9 * len(tokens))
train_tokens=tokens[:split]
val_tokens=tokens[split:]

from torch.utils.data import Dataset
class ShakespeareDataset(Dataset):
    def __init__(self,tokens,context_length):
        self.tokens=tokens
        self.context_length=context_length
    def __len__(self):
        return len(self.tokens) - self.context_length
    def __getitem__(self,idx):
        x=self.tokens[idx:idx +self.context_length]
        y=self.tokens[idx+1 : idx+self.context_length+1]
        return x,y
    
dataset=ShakespeareDataset(train_tokens,context_length=8)

from torch.utils.data import DataLoader
train_loader=DataLoader(dataset,batch_size=32,shuffle=True)
val_dataset=ShakespeareDataset(val_tokens,context_length=8)
val_loader=DataLoader(val_dataset,batch_size=32,shuffle=True)

x,y=next(iter(train_loader))

model=GPT(vocab_size=vocab_size,context_length=16,d_model=64,num_heads=4,num_layers=2,dropout=0.1)
optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
for step in range(1000):
    optimizer.zero_grad()
    logits=model(x)
    loss=F.cross_entropy(logits.view(-1,vocab_size),y.view(-1))
    loss.backward()
    optimizer.step()
    if step %100==0:
        print(step,loss.item())