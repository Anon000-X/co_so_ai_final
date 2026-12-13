from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        converged = False
        while not converged:
            converged = True
            for data in dataloader:
                x = data['x']
                y = data['label']
                predicton = model.get_prediction(x)
                if(predicton != y):
                    converged = False
                    model.w += x * y



def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    "*** YOUR CODE HERE ***"
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    while True:
        total_loss = 0

        for data in dataloader:
            x = data['x']
            y = data['label']

            optimizer.zero_grad()

            predicted = model(x)
            loss = regression_loss(predicted, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(x)

        average_loss = total_loss / len(dataset)

        if average_loss <= 0.02:
            return


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    while True:
        for data in dataloader:
            x = data['x']
            y = data['label']

            optimizer.zero_grad()

            predicted = model(x)
            loss = digitclassifier_loss(predicted, y)

            loss.backward()
            optimizer.step()

        if dataset.get_validation_accuracy() >= 0.98:
            break



def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    "*** YOUR CODE HERE ***"
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(50):
        model.train()
        total_loss = 0.0

        for data in dataloader:
            x = data['x']
            y = data['label']

            x = movedim(x, 0, 1)

            optimizer.zero_grad()

            predicted = model(x)
            loss = languageid_loss(predicted, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        accuracy = dataset.get_validation_accuracy()
        avg_loss = total_loss / len(dataloader)

        print(
            f"Epoch {epoch + 1}: "
            f"Loss = {avg_loss:.4f}, "
            f"Validation Accuracy = {accuracy:.4f}"
        )

        if accuracy >= 0.85:
            break




def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    """ YOUR CODE HERE """
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        model.train()

        for data in dataloader:
            x = data['x']
            y = data['label']

            optimizer.zero_grad()

            predicted = model(x)
            loss = digitconvolution_Loss(predicted, y)

            loss.backward()
            optimizer.step()
