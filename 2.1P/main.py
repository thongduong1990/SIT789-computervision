#!/usr/bin/env python
# coding: utf-8

# ### Gaussian filter

# In[8]:


import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img = cv.imread('empire.jpg') #load image
img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

Gaussian_kernel = 1.0 / 256 * np.array([[1, 4, 6, 4, 1],
                                        [4, 16, 24, 16, 4],
                                        [6, 24, 36, 24, 6],
                                        [4, 16, 24, 16, 4],
                                        [1, 4, 6, 4, 1]])

Gaussian_result = cv.filter2D(img_gray, -1, Gaussian_kernel)  # 2nd parameter is always set to -1

plt.imshow(Gaussian_result, 'gray')


# ## Corner

# In[9]:


import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img = cv.imread('empire.jpg') #load image
img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

corner_kernel = 1.0 / 4 * np.array([[1, -2, 1],
                                      [-2, 4, -2],
                                      [1, -2, 1]])

corner_result = cv.filter2D(img_gray, -1, corner_kernel)  # 2nd parameter is always set to -1

plt.imshow(corner_result, 'gray')


# ### Median filtering

# In[12]:


img_noise  = cv.imread('empire_shotnoise.jpg')
img_noise_gray = cv.cvtColor(img_noise, cv.COLOR_BGR2GRAY)

ksize = 5
med_result = cv.medianBlur(img_noise_gray, ksize)
plt.imshow(med_result, 'gray')


# ### bilateral filter

# In[13]:


rad = 5 #radius to determine neighbourhood
sigma_s = 10 #standard deviation for spatial distance (slide 21 in week 2 handouts)
sigma_c = 30 #standard deviation for colour difference (slide 21 in week 2 handouts)
bil_result = cv.bilateralFilter(img_noise_gray, rad, sigma_c, sigma_s)
plt.imshow(bil_result, 'gray')


# ### Horizontal derivative image

# In[14]:


D_x = np.float32([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
der_x = cv.filter2D(img_gray, cv.CV_32F, D_x) # CV_32F is used to store negative values
plt.imshow(der_x, 'gray')


# ### Vertical derivative image

# In[15]:


D_y = np.float32([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8
der_y = cv.filter2D(img_gray, cv.CV_32F, D_y) # CV_32F is used to store negative values
plt.imshow(der_y, 'gray')


# ### Gradient magnitude

# In[ ]:


import math
height, width = img_gray.shape
mag_img_gray = np.zeros((height, width), np.float32) # initialise the gradient magnitude image with 0s

for i in range(0, height):
    for j in range(0, width):
        square_der_x = float(der_x[i, j]) * float(der_x[i, j])
        square_der_y = float(der_y[i, j]) * float(der_y[i, j])
        mag_img_gray[i, j] = int(math.sqrt(square_der_x + square_der_y)) 
plt.imshow(mag_img_gray,'gray')


# ###  Canny edge

# In[17]:


minVal = 100 # minVal used in hysteresis thresholding
maxVal = 200 # maxVal used in hysteresis thresholding
Canny_edges = cv.Canny(img_gray, minVal, maxVal)
plt.imshow(Canny_edges, 'gray')

