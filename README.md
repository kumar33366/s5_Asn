#This project implements a Convolutional Neural Network (CNN) in PyTorch to classify handwritten digits from the MNIST dataset.

**With less than 14,136 Parameters,19 epoch,several convolutional layers, batch normalization, dropout,max pooling, and a Global Average Pooling (GAP) layer and achieved the test accuracy of 99.46%**

## Architecture

The model, named `Net2`, is a custom CNN designed for image classification. It consists of several convolutional layers, batch normalization, dropout, max pooling, and a Global Average Pooling (GAP) layer.

Here's a breakdown of the network architecture:

1.  **Convolutional Block 1**:
    *   `Conv2d(1, 12, 3, padding=1)`: Transforms input from 1 channel (grayscale) to 12 channels.
    *   `BatchNorm2d(12)`: Normalizes the output of the first convolutional layer.
    *   `ReLU`: Activation function.
    *   `Conv2d(12, 16, 3, padding=1)`: Further processes the features, increasing channels to 16.
    *   `BatchNorm2d(16)`: Normalizes the output.
    *   `ReLU`: Activation function.
    *   `Dropout(0.10)`: Applies 10% dropout for regularization.

  **Max Pooling 1**:
    *   `MaxPool2d(2, 2)`: Reduces the spatial dimensions by half (e.g., 28x28 to 14x14).

2.  **Convolutional Block 2**:
    *   `Conv2d(16, 16, 3, padding=1)`: Processes 16 input channels to 16 output channels.
    *   `BatchNorm2d(16)`: Normalizes the output.
    *   `ReLU`: Activation function.
    *   `Conv2d(16, 16, 3, padding=1)`: Further processes features, maintaining 16 channels.
    *   `BatchNorm2d(16)`: Normalizes the output.
    *   `ReLU`: Activation function.
    *   `Dropout(0.10)`: Applies 10% dropout.

  **Max Pooling 2**:
    *   `MaxPool2d(2, 2)`: Reduces spatial dimensions by half again (e.g., 14x14 to 7x7).

3.  **Convolutional Block 3 (Transition)**:
    *   `Conv2d(16, 32, 3)`: Increases channels to 32, preparing for final classification.
    *   `BatchNorm2d(32)`: Normalizes the output.
    *   `ReLU`: Activation function.
    *   `Conv2d(32, 10, 3)`: Final convolutional layer, reducing channels to 10 (corresponding to 10 MNIST classes).
    *   `BatchNorm2d(10)`: Normalizes the output.
    *   `ReLU`: Activation function.

4.  **Global Average Pooling (GAP)**:
    *   `AdaptiveAvgPool2d(1)`: Reduces each 7x7 feature map to a single value, resulting in a 1x1x10 output. This replaces traditional fully connected layers at the end, reducing parameters and preventing overfitting.

5.  **Total Number of parameters**:
Total params: 14,136
Trainable params: 14,136
Non-trainable params: 0
----------------------------------------------------------------
     *  ----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1           [-1, 12, 28, 28]             108
       BatchNorm2d-2           [-1, 12, 28, 28]              24
            Conv2d-3           [-1, 16, 28, 28]           1,728
       BatchNorm2d-4           [-1, 16, 28, 28]              32
           Dropout-5           [-1, 16, 28, 28]               0
         MaxPool2d-6           [-1, 16, 14, 14]               0
            Conv2d-7           [-1, 16, 14, 14]           2,304
       BatchNorm2d-8           [-1, 16, 14, 14]              32
            Conv2d-9           [-1, 16, 14, 14]           2,304
      BatchNorm2d-10           [-1, 16, 14, 14]              32
          Dropout-11           [-1, 16, 14, 14]               0
        MaxPool2d-12             [-1, 16, 7, 7]               0
           Conv2d-13             [-1, 32, 5, 5]           4,608
      BatchNorm2d-14             [-1, 32, 5, 5]              64
           Conv2d-15             [-1, 10, 3, 3]           2,880
      BatchNorm2d-16             [-1, 10, 3, 3]              20
AdaptiveAvgPool2d-17             [-1, 10, 1, 1]               0
================================================================

6.  **Output**:
    *   `view(-1, 10)`: Flattens the 1x1x10 output to a 10-element vector.
    *   `log_softmax(x, dim=-1)`: Applies log-softmax to produce log-probabilities for each class, suitable for negative log-likelihood loss.

## Logging

Epoch 1
loss=0.05642131343483925 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.44it/s]
Test set: Average loss: 0.0658, Accuracy: 9862/10000 (98.62%)
Epoch 2
loss=0.04538935422897339 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.47it/s]
Test set: Average loss: 0.0488, Accuracy: 9884/10000 (98.84%)
Epoch 3
loss=0.026442311704158783 batch_id=468: 100%|██████████| 469/469 [01:27<00:00,  5.36it/s]
Test set: Average loss: 0.0405, Accuracy: 9901/10000 (99.01%)
Epoch 4
loss=0.024134403094649315 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.41it/s]
Test set: Average loss: 0.0295, Accuracy: 9911/10000 (99.11%)
Epoch 5
loss=0.01920824870467186 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.41it/s]
Test set: Average loss: 0.0282, Accuracy: 9907/10000 (99.07%)
Epoch 6
loss=0.012315545231103897 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.47it/s]
Test set: Average loss: 0.0242, Accuracy: 9933/10000 (99.33%)
Epoch 7
loss=0.06872248649597168 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.41it/s]
Test set: Average loss: 0.0238, Accuracy: 9936/10000 (99.36%)
Epoch 8
loss=0.04667336866259575 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.46it/s]
Test set: Average loss: 0.0250, Accuracy: 9921/10000 (99.21%)
Epoch 9
loss=0.03791708126664162 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.40it/s]
Test set: Average loss: 0.0250, Accuracy: 9924/10000 (99.24%)
Epoch 10
loss=0.005559395998716354 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.44it/s]
Test set: Average loss: 0.0198, Accuracy: 9944/10000 (99.44%)
Epoch 11
loss=0.018053926527500153 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.43it/s]
Test set: Average loss: 0.0201, Accuracy: 9939/10000 (99.39%)
Epoch 12
loss=0.008873219601809978 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.42it/s]
Test set: Average loss: 0.0224, Accuracy: 9937/10000 (99.37%)
Epoch 13
loss=0.009956073947250843 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.49it/s]
Test set: Average loss: 0.0200, Accuracy: 9947/10000 (99.47%)
Epoch 14
loss=0.029176434502005577 batch_id=468: 100%|██████████| 469/469 [01:26<00:00,  5.45it/s]
Test set: Average loss: 0.0193, Accuracy: 9939/10000 (99.39%)
Epoch 15
loss=0.004049899056553841 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.48it/s]
Test set: Average loss: 0.0213, Accuracy: 9931/10000 (99.31%)
Epoch 16
loss=0.008065608330070972 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.51it/s]
Test set: Average loss: 0.0246, Accuracy: 9928/10000 (99.28%)
Epoch 17
loss=0.01703922264277935 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.50it/s]
Test set: Average loss: 0.0223, Accuracy: 9936/10000 (99.36%)
Epoch 18
loss=0.0134895583614707 batch_id=468: 100%|██████████| 469/469 [01:25<00:00,  5.51it/s]
Test set: Average loss: 0.0195, Accuracy: 9940/10000 (99.40%)
Epoch 19
loss=0.0025853558909147978 batch_id=468: 100%|██████████| 469/469 [01:24<00:00,  5.52it/s]
Test set: Average loss: 0.0198, Accuracy: 9946/10000 (99.46%)


### Test Log

After each training epoch, the model is evaluated on the test set, and the results are printed to the console. The output includes the average test loss and the accuracy:

```
Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)
```

Example:

```
Test set: Average loss: 0.0475, Accuracy: 9851/10000 (98.51%)
```
