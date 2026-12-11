# Concept Notes

## Self-attention
Self-attention lets every token in a sequence look at every other token and build its new representation as a weighted average of their value vectors. The weights come from a softmax over the scaled dot products between the token's query and all the keys, softmax(QK^T / sqrt(d_k)) V. Tokens that are relevant to each other get large weights, wherever they are in the sequence.

## Why divide by the square root of d_k
The dot product of two random vectors with independent unit-variance entries has variance d_k, so for large d_k the scores become large and the softmax saturates, giving almost one-hot weights and tiny gradients. Dividing by sqrt(d_k) brings the variance back to one.

## Softmax and cross-entropy
Softmax turns a vector of scores into probabilities by exponentiating and normalising. Cross-entropy is the negative log-probability of the correct class. Their combined gradient with respect to the scores is the predicted probability vector minus the one-hot target.

## Backpropagation
Backpropagation computes the gradient of the loss with respect to every parameter by applying the chain rule from the output back to the input, reusing the intermediate gradients. Its cost is about the same as one forward pass.

## Overfitting
A model overfits when it fits the training data, noise included, so well that its error on new data grows. Signs are a training loss that keeps falling while the validation loss rises. Remedies include more data, augmentation, regularisation, dropout and early stopping.

## Dropout
Dropout sets each hidden unit to zero with probability p during training and rescales the survivors by 1/(1-p). At test time all units are used. It acts like training an ensemble of thinned networks and reduces overfitting.

## Convolution
A convolutional layer slides a small filter over the image and computes a dot product at every position. The same weights are used at every position, which gives translation equivariance and far fewer parameters than a fully connected layer.

## Residual connections
A residual block computes x + F(x). Its Jacobian is the identity plus the Jacobian of F, so gradients can flow through the identity path even in very deep networks.

## Graph convolution
A graph convolutional layer updates each node from the normalised sum of its neighbours' vectors and its own, H' = sigma(A_hat H W), with A_hat = D^{-1/2}(A + I)D^{-1/2}.

## LoRA
LoRA fine-tunes a large model by freezing the pretrained weight matrix W0 and learning a low-rank update BA, so the layer uses W0 + BA. With rank r much smaller than the layer width, only a small fraction of the parameters is trained.

## Cosine similarity
Cosine similarity measures the angle between two vectors: their dot product divided by the product of their lengths. It is 1 for vectors pointing the same way and 0 for orthogonal vectors, and it ignores length.

## Retrieval-augmented generation
Retrieval-augmented generation answers a question by first retrieving relevant passages from a document collection and then asking a language model to answer using those passages, ideally with citations.
