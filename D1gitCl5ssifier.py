import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv, LinAlgError
import copy


path = "trainingData.txt"
testPath = "testData.txt"

#Transforms into 3rd-order polynomial
def transformO3(X):
    x1 = X[:, 1]
    x2 = X[:, 2]

    return np.column_stack([
        np.ones(len(X)),
        x1, x2,
        x1**2, x1*x2, x2**2,
        x1**3, (x1**2)*x2, x1*(x2**2), x2**3
    ])

def getData(path):
    data = []
    labels = []
    #parse lines
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            toks = line.split()
            label = int(float(toks[0]))
            pix = np.array(toks[1:], dtype=float)
            
            label = 1 if label == 1 else -1

            data.append(pix)
            labels.append(label)

    return data, labels
def showTwoImages(path):
    images, labels = getData(path)

    plt.figure(figsize=(10,5))

    image1 = np.array(images[0]).reshape(16,16)
    plt.subplot(1, 2, 1)
    plt.imshow(image1, cmap='gray')

    image2 = np.array(images[1]).reshape(16,16)
    plt.subplot(1,2,2)
    plt.imshow(image2, cmap='gray')

    plt.show()
#Calculates the features
def getFeatures(data):
    image = np.array(data).reshape(16,16)

    feature1 = image.mean() #Average intensity
    feature2 = np.mean(np.abs(image - np.fliplr(image)))    #symmetry
    return [1, feature1, feature2]
#Calculate initial weights with linear regression
def linearRegression(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.pinv(X) @ y
#pocket algorithm to improve weights even more
def pocket(weights, X, y):
    updates = 0         #counts the number of updates made
    efficient = False   #to keep the loop running

    #Holds the minimum Ein with the weights the correspond to it
    minE = [Ein(weights, X, y), weights]

    w = weights.copy()
    loopCount = 0
    #loop
    while(not efficient):
        loopCount += 1
        if(loopCount > 1000):
            break
        efficient = True
        #Go through each X to find a misclassified point
        for i in range(len(X)):
            classifiedCorrectly = valid(w, X, y, i)
            #If misclassified, update and compare Ein
            if(classifiedCorrectly == -1):
                #update into new weights
                w = w + y[i] * X[i]

                #calculate new error
                error = Ein(w, X, y)
                #Replace min Ein if new error is smaller
                #print(error, minE[0])
                if(error < minE[0]):
                    print(minE, error, w)
                    minE = [error, w.copy()]
                
                updates += 1
                efficient = False
                break
    print("End of pocket")
    return minE[1]
#Returns if the model calssifies point i correctly
def valid(weights, X, y, i):
    val = float(X[i] @ weights)
    sign = 1 if val >= 0 else -1

    if sign != y[i]:
        return -1
    return 1
#Calculates the error
def Ein(weights, X, y):
    return np.mean(np.sign(X @ weights) != y)

#   --- Logistic regression GD ---
def logisticRegressionGD(X, y, eta=.01, tolerance=1e-6, maxIterations=10000):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])

    #start loop
    for i in range(maxIterations):
        #Calculate gradient
        term = y * (X @ w)
        #term = np.clip(term, -50, 50)
        vec = y / (1.0 + np.exp(term))
        gradient = -(1.0 / X.shape[0]) * (X.T @ vec)
        
        #Update weights
        w = w - eta * gradient

        #See if gradient is below tolerance
        if np.linalg.norm(gradient) < tolerance:
            break
    return w

#   --- Logistic regression SGD ---
def logisticRegressionSGD(X, y, eta=.01, tolerance=1e-6, maxIterations=100):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    N = X.shape[0]

    #start loop
    for i in range(maxIterations):
        for j in range(N):
            #Get a random sample
            index = np.random.randint(0, N)
            xi = X[index]
            yi = y[index]

            term = yi * (xi @ w)
            gradient = -(yi*xi) / (1.0 + np.exp(term))
            w = w - eta *gradient
    return w


#Plots data and shows rough visual of the separator       
def plotData(X, y, w, title):
    plt.figure()
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', s=15, label='Digit 1')
    plt.scatter(X[y == -1, 0], X[y == -1, 1], c='red', s=15, label='Digit 5')

    #for plotting points to show the "curve"
    x_vals = np.linspace(X[:,0].min(), X[:,0].max(), 30)
    y_vals = np.linspace(X[:,1].min(), X[:,1].max(), 30)

    for x in x_vals:
        for yVal in y_vals:
            o3 = transformO3(np.array([[1, x, yVal]]))
            if(np.sign(o3 @ w) > 0):
                plt.scatter(x, yVal, c='darkorange', s=10, alpha=.75)
            else:
                plt.scatter(x, yVal, c='darkgreen', s=10, alpha=.75)

    plt.xlabel("Average Intensity")
    plt.ylabel("Symmetry")
    plt.title(title)
    plt.legend()



#Training/Testing/Plotting
#Training stuff
data, labels = getData(path)
features = np.array([getFeatures(img) for img in data], dtype=float)
labels = np.asarray(labels, dtype=float)
x1x2 = features[:, 1:3]

#Test stuff
testData, testLabels = getData(testPath)
testFeatures = np.array([getFeatures(img) for img in testData], dtype=float)
testLabels = np.asarray(testLabels, dtype=float)
x1x2Test = testFeatures[:, 1:3]

#3rd order transformation
thirdO = transformO3(features)
thirdOTest = transformO3(testFeatures)

#Train Lin Regression + Pocket
weightsLin = linearRegression(thirdO, labels)
weightsPocket = pocket(weightsLin, thirdO, labels)

#Train Logistic regression GD
weightsLGD = logisticRegressionGD(thirdO, labels)

#Train Logistic regression SGD
weightsLSGD = logisticRegressionSGD(thirdO, labels)


#Printing errors
print("Pocket Ein:", Ein(weightsPocket, thirdO, labels))
print("Pocket Etest:", Ein(weightsPocket, thirdOTest, testLabels))

print("LGD Ein:", Ein(weightsLGD, thirdO, labels))
print("LGD Etest:", Ein(weightsLGD, thirdOTest, testLabels))

print("LSGD Ein:", Ein(weightsLSGD, thirdO, labels))
print("LSGD Etest:", Ein(weightsLSGD, thirdOTest, testLabels))


#Plotting
plotData(x1x2, labels, weightsPocket, "Pocket Train")
#plotData(x1x2Test, testLabels, weightsPocket, "Pocket Test")

#plotData(x1x2, labels, weightsLGD, "LGD Train")
#plotData(x1x2Test, testLabels, weightsLGD, "LGD Test")

#plotData(x1x2, labels, weightsLSGD, "LSGD Train")
#plotData(x1x2Test, testLabels, weightsLSGD, "LSGD Test")

plt.show()