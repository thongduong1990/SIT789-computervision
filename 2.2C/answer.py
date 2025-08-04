#!/usr/bin/env python
# coding: utf-8

# ### Histogram of the edge orientations of fisherman.jpg

# In[91]:


import numpy as np 
import cv2 as cv
from matplotlib import pyplot as plt
import math 


# In[92]:


def show_histogram(img_name):
    img = cv.imread(img_name)
    img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    D_x = np.float32([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    der_x = cv.filter2D(img_gray, cv.CV_32F, D_x) # CV_32F is used to store negative values

    D_y = np.float32([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8
    der_y = cv.filter2D(img_gray, cv.CV_32F, D_y) # CV_32F is used to store negative values

    height, width = img_gray.shape
    ori_img_gray = np.zeros((height, width), np.float32) # gradient orientation of img_gray

    for i in range(0, height):
        for j in range(0, width):
            if der_x[i,j]==0 and der_y[i,j]==0:
                ori_img_gray[i,j] = math.inf
            else:
                ori_img_gray[i,j] = math.atan2(der_y[i,j], der_x[i,j])  # in radians
                ori_img_gray[i,j] *= 180 / math.pi  # convert from radians to degrees
                ori_img_gray[i,j] = ori_img_gray[i,j] + 90  # get edge orientation from gradient orientation
                if ori_img_gray[i,j] < 0:
                    ori_img_gray[i,j] += 360

    hist_orientation = cv.calcHist([ori_img_gray], [0], None, [361], [0,361])
    plt.plot(hist_orientation, color = 'b')
    plt.xlim([0,361])
    plt.show()

show_histogram('fisherman.jpg')


# ### Historgram of empire image

# In[93]:


show_histogram('empire.jpg')


# ### Binary image doc

# In[94]:


doc = cv.imread('doc_1.jpg', 0)
threshold = 200
ret, doc_bin = cv.threshold(doc, threshold, 255, cv.THRESH_BINARY)
plt.imshow(doc_bin, 'gray')


# In[95]:


hist_gray = cv.calcHist([doc], [0], None, [256], [0,256])
plt.plot(hist_gray, color = 'b')
plt.xlim([0,256])
plt.show()


# ### Morphology for document skew estimation

# #### closing 

# In[96]:


closing_se = np.ones((15, 1), int) # structuring element for closing
doc_bin = 255 - doc_bin 
closing = cv.morphologyEx(doc_bin, cv.MORPH_CLOSE, closing_se)
plt.imshow(closing, 'gray')


# #### Opening

# In[97]:


opening_se = np.ones((8, 8), int) # structuring element for opening 
opening = cv.morphologyEx(closing, cv.MORPH_OPEN, opening_se) 
plt.imshow(opening, 'gray') 


# In[98]:


num_labels, labels_im = cv.connectedComponents(opening)


# In[99]:


def ExtractConnectedComponents(num_labels, labels_im):
    connected_components = [[] for i in range(0, num_labels)]

    height, width = labels_im.shape
    for i in range(0, height):
        for j in range(0, width):
            if labels_im[i, j] >= 0:
                connected_components[labels_im[i, j]].append((j, i))

    return connected_components

connected_components = ExtractConnectedComponents(num_labels, labels_im) 


# #### Find the orientation for connected components

# In[100]:


import math

def FindOrientation(cc):
    mx = 0
    my = 0
    mxx = 0
    myy = 0
    mxy = 0

    for i in range(0, len(cc)):
        mx += cc[i][0]  # cc[i][0] is used to store the x coordinate of pixel cc[i]
        my += cc[i][1]  # cc[i][1] is used to store the y coordinate of pixel cc[i]
    mx /= len(cc)
    my /= len(cc)

    for i in range(0, len(cc)):
        dx = cc[i][0] - mx
        dy = cc[i][1] - my
        mxx += (dx * dx)
        myy += (dy * dy)
        mxy += (dx * dy)

    mxx /= len(cc)
    myy /= len(cc)
    mxy /= len(cc)

    theta = - math.atan2(2 * mxy, mxx - myy) / 2
    return theta


# In[101]:


orientations = np.zeros(num_labels, np.float32) 
for i in range(0, num_labels):     
    orientations[i] = FindOrientation(connected_components[i])



# ### Deskewing 

# In[102]:


import statistics
orientation = statistics.median(orientations) 

# rotate image
height, width = doc.shape

c_x = (width - 1) / 2.0  # column index varies in [0, width-1]
c_y = (height - 1) / 2.0 # row index varies in [0, height-1]
c = (c_x, c_y)  # A point is defined by x and y coordinate

M = cv.getRotationMatrix2D(c, -orientation * 180 / math.pi, 1)
doc_deskewed = cv.warpAffine(doc, M, (width, height))
plt.imshow(doc_deskewed, 'gray')

