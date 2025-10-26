**- Handwritten Digit Classifier (1 vs 5) -**

This distinguishes between the numbers "1" and "5" by taking input data on the pictures pixels.
Each picture is a 16x6 grid of pixels. 



**- Features -**

*Intensity* - Overall average **ink** usage. (Average of the sum of pixel values)

*Symmetry* - Difference in pixel values by comparing one half's pixels with the mirrored side.



**- Models -**

* *Linear Regression into Pocket* 

&nbsp;	- First linear regression is run to determine optimal weights. Then the pocket algorithm is ran to slightly improve our in sample error.

* *Logistic Regression with Gradient Descent*
* *Logistic Regression with Stochastic Gradient Descent*



I also allowed these algorithms to support 3rd order transformations.

