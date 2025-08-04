#!/usr/bin/env python
# coding: utf-8

# # Task 1.1P
# 
# Name: DUONG SON THONG
# 
# Student Number: 223593948
# 
# Email: s223593948@deakin.edu.au
# 
# Postgraduate (SIT789)

# # Introduction
# In this task, we'll learn how to use openCV to process image including: Image IO, Colour conversion and Geometric transformations

# ## 1. Image IO with OpenCV
# 

# In[3]:


import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img = cv.imread('Lenna.png')

height, width = img.shape[:2]
print (height, width)
plt.imshow(img)


# **Revert BGR to RGB**

# In[4]:


rgb_image = cv.cvtColor(img, cv.COLOR_BGR2RGB)
plt.imshow(rgb_image)


# **Compress PNG format to JPEG**

# In[5]:


cv.imwrite('Lenna.jpeg', img)


# - PNG format

# ![PNG](Lenna.png)

# - JPEG format

# ![JPEG](Lenna.jpeg)

# ## 2. Colour conversion

# **Convert to HSV space**
# 
# - The HSV color space is a way of representing colors that aligns more closely with how humans perceive and describe color than the traditional RGB (Red, Green, Blue) model

# In[6]:


img_hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
plt.imshow(img_hsv, cmap='hsv')


# **Convert img into a gray-scale**

# In[8]:


img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
plt.imshow(img_gray, cmap='gray')


# ## 3. Geometric transformations

# **3.1. Scaling**

# In[ ]:


height, width = img.shape[:2]
h_scale = 0.5 # horizontal scale (=width)
v_scale = 0.4 # vertical scale (=height)
new_height = (int) (height * v_scale) # (int) is used to make new_height an integer
new_width = (int) (width * h_scale) # (int) is used to make new_width an integer
img_resize = cv.resize(img, (new_width, new_height), interpolation = cv.INTER_LINEAR)
plt.imshow(cv.cvtColor(img_resize, cv.COLOR_BGR2RGB))


# **3.2. Translation**

# In[10]:


t_x = 100
t_y = 200
M = np.float32([[1, 0, t_x], [0, 1, t_y]])
height, width = img.shape[:2] # height/width: the number of rows/columns in img
img_translation = cv.warpAffine(img, M, (width, height))
plt.imshow(cv.cvtColor(img_translation, cv.COLOR_BGR2RGB))


# **3.3. Rotation**

# In[11]:


theta = 45 # rotate 45 degrees in anti-clockwise
c_x = (width - 1) / 2.0 # column index varies in [0, width-1]
c_y = (height - 1) / 2.0 # row index varies in [0, height-1]
c = (c_x, c_y) # A point is defined by x and y coordinate
print(c)
s = 1
M = cv.getRotationMatrix2D(c, theta, s)
print(M)


# Display the result

# In[12]:


img_rotation = cv.warpAffine(img, M, (width, height))
plt.imshow(cv.cvtColor(img_rotation, cv.COLOR_BGR2RGB))


# **3.4. Affine**

# In[13]:


m00 = 0.5
m01 = 0.3
m02 = -47.18
m10 = -0.4
m11 = 0.5
m12 = 95.32
M = np.float32([[m00, m01, m02], [m10, m11, m12]])
height, width = img.shape[:2]
img_affine = cv.warpAffine(img, M, (width, height))
plt.imshow(cv.cvtColor(img_affine, cv.COLOR_BGR2RGB))


# ## Open question: Can we use cv.warpAffine to replace cv.resize?

# **Answer**: yes we can use cv.warpAffine to replace the cv.resize by setting the scalling values in the matrix M of warpAffine and setting other values to zero

# In[20]:


m00 = 0.5
m01 = 0
m02 = 0
m10 = 0
m11 = 0.4
m12 = 0
M = np.float32([[m00, m01, m02], [m10, m11, m12]])
height, width = img.shape[:2]
new_width = int(width * m00)
new_height = int(height * m11)
img_affine = cv.warpAffine(img, M, (new_width, new_height))
plt.imshow(cv.cvtColor(img_affine, cv.COLOR_BGR2RGB))


# **Compare with cv.resize**

# In[21]:


plt.imshow(cv.cvtColor(img_resize, cv.COLOR_BGR2RGB))

