#!/usr/bin/env python
# coding: utf-8

# # Task 1.2C
# 
# Name: DUONG SON THONG
# 
# Student Number: 223593948
# 
# Email: s223593948@deakin.edu.au
# 
# Postgraduate (SIT789)

# # Introduction
# In this task, we'll learn how to calculate and plot image histograms and apply histogram equalisation technique to improve image contrast

# ## Import Modules

# In[64]:


import numpy as np 
import cv2 as cv
from matplotlib import pyplot as plt
import math 


# # 1. Calculate

# ### a. The histograms for the green and red channels of the image Lenna.png

# In[65]:


img = cv.imread('Lenna.png')
hist_green = cv.calcHist([img], [1], None, [256], [0, 256])
hist_red = cv.calcHist([img], [2], None, [256], [0, 256])

plt.plot(hist_green, color = 'g')


# In[66]:


plt.plot(hist_red, color = 'r')


# ### b. The intensity histogram and cumulative intensity distribution of img_gray for img2.jpg and img3.jpg

# Intensity Histogram of img_gray for img2.jpg

# In[67]:


img2 = cv.imread('img2.jpg')
img_gray2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)
hist_gray_img2 = cv.calcHist([img_gray2],[0],None,[256],[0,256])
plt.plot(hist_gray_img2)
plt.xlim([0,256])
plt.show()


# Cumulative intensity distribution of img_gray for img2.jpg
# 
# - Cumulative instensity distribution will tell you how many pixels have intensity less than or equal to i

# In[68]:


def getCumulativeDis(hist):
    c = [] # cumulative distribute
    s = 0
    for i in range(0, len(hist)):
        s = s + hist[i]
        c.append(s)
    return c

c = getCumulativeDis(hist_gray_img2)
plt.plot(c, label = 'cumulative distribution of img2', color = 'r')
plt.legend(loc = 'upper left')
plt.xlim([0, 256])


# Intensity Histogram of img_gray for img3.jpg

# In[69]:


img3 = cv.imread('img3.jpg')
img_gray3 = cv.cvtColor(img3, cv.COLOR_BGR2GRAY)
hist_gray3 = cv.calcHist([img_gray3],[0],None,[256],[0,256])
plt.plot(hist_gray3)
plt.xlim([0,256])
plt.show()


# Cumulative intensity distribution of img_gray for img2.jpg

# In[70]:


c = getCumulativeDis(hist_gray3)
plt.plot(c, label = 'cumulative distribution of img3', color = 'r')
plt.legend(loc = 'upper left')
plt.xlim([0, 256])


# ### c. The result (i.e., img_equ) of the histogram equalisation method when applied to img2.jpg and img3.jpg

# Histogram equalisation apply to img2.jpg

# In[71]:


img2_equ = cv.equalizeHist(img_gray2)
plt.imshow(img2_equ, cmap='gray')


# Histogram equalisation apply to img2.jpg

# In[72]:


img3_equ = cv.equalizeHist(img_gray3)
plt.imshow(img3_equ, cmap='gray')


# ### d. The intensity histogram and cumulative intensity distribution of img_equ for img2.jpg and img3.jpg

# Intensity histogram of img_equ for img2.jpg

# In[73]:


img2_equ_hist = cv.calcHist([img2_equ], [0], None, [256], [0, 256])

plt.plot(img2_equ_hist, label = "instensity histogram of imag_equ for img2.jpg")
plt.legend(loc = 'upper left')
plt.xlim([0, 255])
plt.show()


# Intensity histogram of img_equ for img3.jpg

# In[74]:


img3_equ_hist = cv.calcHist([img3_equ], [0], None, [256], [0, 256])

plt.plot(img3_equ_hist, label = "instensity histogram of imag_equ for img3.jpg")
plt.legend(loc = 'upper left')
plt.xlim([0, 255])
plt.show()


# Cumulative intensity distribution of img_equ for img2.jpg

# In[75]:


img2_equ_cumulative = getCumulativeDis(img2_equ_hist)

plt.plot(img2_equ_cumulative, label = "cumulative intensity distribution of img_equ for img2.jpg", color = 'r')
plt.legend(loc = 'upper left')
plt.xlim([0, 255])
plt.show()


# Cumulative intensity distribution of img_equ for img3.jpg

# In[76]:


img3_equ_cumulative = getCumulativeDis(img3_equ_hist)

plt.plot(img3_equ_cumulative, label = "cumulative intensity distribution of img_equ for img3.jpg", color = 'r')
plt.legend(loc = 'upper left')
plt.xlim([0, 255])
plt.show()


# ## 2. Calculate the χ2 distance and KL-divergence between the original image (i.e., img_gray) and its histogram equalised version (i.e., img_equ) for img2.jpg and img3.jpg

# - χ2 distance between img_gray and img_equ for img2.jpg

# In[77]:


x2_distance_img2 = 0
h1 = hist_gray_img2 
h2 = img2_equ_hist 
for i in range(0, 256):
    x2_distance_img2 = x2_distance_img2 + ((h1[i][0] - h2[i][0])**2/(h1[i][0] + h2[i][0] + 1e-10))

print(x2_distance_img2)


# - KL-divergence between img_gray and img_equ for img2.jpg

# In[81]:


# define KL divergence function to reuse
def klDivergence(h1, h2):
    kl_divergence = 0
    for i in range(len(h1)):
        kl_divergence += h1[i] * math.log((h1[i])  / ( h2[i]))
    return kl_divergence

h1 = hist_gray_img2.flatten()
h2 = img2_equ_hist.flatten()
h1_normalize_img2 = (h1 / np.sum(h1)) + 1e-10
h2_normalize_img2 = (h2 / np.sum(h2)) + 1e-10
kl_divergence = klDivergence(h1_normalize_img2, h2_normalize_img2) + klDivergence(h2_normalize_img2, h1_normalize_img2)
print(kl_divergence)


# - χ2 distance between img_gray and img_equ for img3.jpg

# In[79]:


x2_distance_img3 = 0
h1 = hist_gray3 
h2 = img3_equ_hist 
for i in range(0, 256):
    x2_distance_img3 = x2_distance_img3 + ((h1[i][0] - h2[i][0])**2/(h1[i][0] + h2[i][0] + 1e-10))

print(x2_distance_img3)


# - KL-divergence between img_gray and img_equ for img3.jpg

# In[82]:


h1 = hist_gray3.flatten()
h2 = img3_equ_hist.flatten()
h1_normalize_img3 = (h1 / np.sum(h1)) + 1e-10
h2_normalize_img3 = (h2 / np.sum(h2)) + 1e-10
kl_divergence = klDivergence(h1_normalize_img3, h2_normalize_img3) + klDivergence(h2_normalize_img3, h1_normalize_img3)
print(kl_divergence)

