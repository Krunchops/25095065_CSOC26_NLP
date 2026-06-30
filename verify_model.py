import torch
import math
import torch.nn.functional as F
import torch.nn as nn
from models import InputEmbedding
from models import Head
from models import MultiHeadAttention
from models import FeedForward
from models import TransformerBlock
from models import GPT
#embedding shape verification
def test_embedding():
    embedding=InputEmbedding(
        vocab_size=100,
        context_length=16,
        d_model=64,
        dropout=0.1)
    x=torch.randint(0,100,(2,16))
    out=embedding(x)
    assert out.shape==(2,16,64)
    print("embedding passed")
#attention head shape verification
def test_head():
    head=Head(
        d_model=64,
        head_size=16,
        context_length=16,
        dropout=0.1)
    x=torch.randn(2,16,64)
    out=head(x)
    assert out.shape==(2,16,16)
    print("head passed")
#multi head test
def test_mha():
    mha=MultiHeadAttention(
        num_heads=4,
        d_model=64,
        context_length=16,
        dropout=0.1)
    x=torch.randn(2,16,64)
    out=mha(x)
    assert out.shape==(2,16,64)
    print("multi head passed")
#feed forward test
def test_ffn():
    ffn=FeedForward(
        d_model=64,
        dropout=0.1)
    x=torch.randn(2,16,64)
    out=ffn(x)
    assert out.shape==(2,16,64)
    print("ffn test passed")
#transformer teste
def test_transformer():
    block=TransformerBlock(
        d_model=64,
        num_heads=4,
        context_length=16,
        dropout=0.1)
    x=torch.randn(2,16,64)
    out=block(x)
    assert out.shape==(2,16,64)
    print("transformer block passed")
#gpt test
def test_gpt():
    model = GPT(
        vocab_size=100,
        context_length=16,
        d_model=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1)
    x=torch.randint(0,100,(2,16))
    out=model(x)
    assert out.shape==(2,16,100)
    print("gpt test passed")

head=Head(
    d_model=8,
    head_size=4,
    context_length=4,
    dropout=0.0)

#GRADIENT VERIFICATION (AS ASKED IN LEVEL 1)
#for example(basic idea) -> if the input is abcd then for output(c) the gradient should never propagate after c i.e. the gradient should never go to 'd'.
#The tokens after the token on which backpropagation is currently computing, get no attention.
#gradient of the future tokens wrt input should be zero.
def check_causal_compliance(head,seq_len=4):
    x=torch.randn(1,seq_len,8,requires_grad=True)
    output=head(x)
    for t in range (seq_len):
        x.grad=None
        loss=output[0,t].sum()
        loss.backward(retain_graph=True)
        for future in range(t+1,seq_len):
            assert torch.allclose(x.grad[0,future],torch.zeros_like(x.grad[0,future]),atol=1e-6)
        print("causal compliance verified")


def verify_mask(head):
    x=torch.randn(1,4,8)
    output,weights=head(x,return_attention=True)
    return (weights[0])
    
test_embedding()

test_head()

test_mha()

test_ffn()

test_transformer()

test_gpt()

verify_mask(head)

check_causal_compliance(head)

