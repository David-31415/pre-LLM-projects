import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist

(X_train,Y_train),(X_test,Y_test) = mnist.load_data()

X_train=X_train.reshape(60000,784)
X_train=X_train.T
X_train=X_train/255
print(X_train.shape)
X_test=X_test.reshape(10000,784)
X_test=X_test.T
X_test=X_test/255
print(X_test.shape)

print(Y_train.shape)
print(Y_test.shape)

def init_params():
  W1=np.random.randn(10,784)
  b1=np.random.randn(10,1)
  W2=np.random.randn(10,10)
  b2=np.random.randn(10,1)
  return W1,b1,W2,b2

def ReLU(z):
  return np.maximum(0,z)

def softmax(z):
    return np.exp(z)/np.sum(np.exp(z),axis=0)

def forward_prop(W1,b1,W2,b2,X):
  Z1=np.dot(W1,X)+b1
  A1=ReLU(Z1)
  Z2=np.dot(W2,A1)+b2
  A2=softmax(Z2)
  return Z1,A1,Z2,A2

def one_hot(Y):
  one_hot_Y=np.zeros((Y.size,Y.max()+1))
  one_hot_Y[np.arange(Y.size),Y]=1
  return one_hot_Y.T

def deriv_ReLU(z):
  return z>0

def back_prop(Z1,A1,Z2,A2,W2,X,Y):
  one_hot_Y=one_hot(Y)
  m=Y.size

  dZ2=A2-one_hot_Y
  dW2=1/m*np.dot(dZ2,A1.T)
  db2=1/m*np.sum(dZ2,1)
  dZ1=np.dot(W2.T,dZ2)*deriv_ReLU(Z1)
  dW1=1/m*np.dot(dZ2,X.T)
  db1=1/m*np.sum(dZ1,1)
  return dW1,db1,dW2,db2

def update_params(W1,b1,W2,b2,dW1,db1,dW2,db2,learning_rate):
  W1=W1-learning_rate*dW1
  b1=b1-learning_rate*np.reshape(db1,(10,1))
  W2=W2-learning_rate*dW2
  b2=b2-learning_rate*np.reshape(db2,(10,1))
  return W1,b1,W2,b2

def get_accuracy(A2,Y):
  predictions=np.argmax(A2,0)
  correct_predictions=0
  for i in range(len(predictions)):
    if(predictions[i]==Y[i]):
      correct_predictions+=1
  return correct_predictions/Y.size

def train(X,Y,iterations,learning_rate):
  W1,b1,W2,b2=init_params()
  for i in range(iterations):
    Z1,A1,Z2,A2=forward_prop(W1,b1,W2,b2,X)
    dW1,db1,dW2,db2=back_prop(Z1,A1,Z2,A2,W2,X,Y)
    W1,b1,W2,b2=update_params(W1,b1,W2,b2,dW1,db1,dW2,db2,learning_rate)
    if(i%50==0):
      print("Iteration",i)
      print("accurary is", get_accuracy(A2,Y))
  return W1,b1,W2,b2

W1,b1,W2,b2=train(X_train,Y_train,1000,.1)

#test the model
def predict(test_number):
  img=X_test[:,test_number].reshape(28,28)
  plt.imshow(img, cmap='gray'); plt.show()
  Z1,A1,Z2,A2=forward_prop(W1,b1,W2,b2,X_test[:,test_number].reshape(784,1))
  print("prediction:",np.argmax(A2,0))


predict(np.random.randint(10000))

"""**Using PYTORCH**









# New Section
"""

# Import the libraries we need for this lab

# Using the following line code to install the torchvision library
# !mamba install -y torchvision

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as dsets
import torch.nn.functional as F
import matplotlib.pylab as plt
import numpy as np

# Define a Neural Network class

class Net(nn.Module):

    # Constructor
    def __init__(self, D_in, H, D_out):
        super(Net, self).__init__()
        self.linear1 = nn.Linear(D_in, H)
        self.linear2 = nn.Linear(H, D_out)

    # Prediction
    def forward(self, x):
        x = torch.sigmoid(self.linear1(x))
        x = self.linear2(x)
        return x

# Define a training function to train the model

def train(model, criterion, train_loader, validation_loader, optimizer, epochs=100):
    i = 0
    useful_stuff = {'training_loss': [],'validation_accuracy': []}
    for epoch in range(epochs):
        for i, (x, y) in enumerate(train_loader):
            optimizer.zero_grad()
            z = model(x.view(-1, 28 * 28))
            loss = criterion(z, y)
            loss.backward()
            optimizer.step()
             #loss for every iteration
            useful_stuff['training_loss'].append(loss.data.item())
        correct = 0
        for x, y in validation_loader:
            #validation
            z = model(x.view(-1, 28 * 28))
            _, label = torch.max(z, 1)
            correct += (label == y).sum().item()
        accuracy = 100 * (correct / len(validation_dataset))
        useful_stuff['validation_accuracy'].append(accuracy)
        print("epoch:",epoch)
    return useful_stuff

# Create training dataset

train_dataset = dsets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

# Create validating dataset

validation_dataset = dsets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

# Create criterion function

criterion = nn.CrossEntropyLoss()

# Create data loader for both train dataset and valdiate dataset

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=2000, shuffle=True)
validation_loader = torch.utils.data.DataLoader(dataset=validation_dataset, batch_size=5000, shuffle=False)

# Create the model with 100 neurons

input_dim = 28 * 28
hidden_dim = 100
output_dim = 10

model = Net(input_dim, hidden_dim, output_dim)

# Print the parameters for model
def print_model_parameters(model):
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))
  
print_model_parameters(model)

# Set the learning rate and the optimizer

learning_rate = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

# Train the model

training_results = train(model, criterion, train_loader, validation_loader, optimizer, epochs=30)

# Plot the accuracy and loss
def plot_accuracy_loss(r):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(r['training_loss']); a.set_title('training loss (per batch)')
    b.plot(r['validation_accuracy']); b.set_title('validation accuracy (per epoch)')
    plt.show()

plot_accuracy_loss(training_results)
