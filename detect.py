import pandas as pd
import numpy as np
import cv2
import json
import os
os.environ["KERAS_BACKEND"] = "torch"
import matplotlib.pyplot as plt
import random
import seaborn as sns
from keras.models import Sequential
from keras import optimizers
from keras import backend as K
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from sklearn.model_selection import train_test_split
# Replace your line 15 with this:
from keras.src.legacy.preprocessing.image import ImageDataGenerator
directory = "/Users/sanakulkarni/Downloads/archive/Medical mask/Medical mask/Medical Mask/annotations"
image_directory = "/Users/sanakulkarni/Downloads/archive/Medical mask/Medical mask/Medical Mask/images"
df = pd.read_csv("/Users/sanakulkarni/Downloads/archive/train.csv")
df.head()
df_test = pd.read_csv("/Users/sanakulkarni/Downloads/archive/submission.csv")

prototxt_path = "/Users/sanakulkarni/Downloads/deploy.prototxt" 
weights_path = "/Users/sanakulkarni/Downloads/weights.caffemodel"

cvNet = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)

def getJSON(fileName):
    with open(fileName,'r') as file:
        return json.load(file)
def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)])
    return cv2.LUT(image.astype(np.uint8), table.astype(np.uint8))

jsonfiles= []
for i in os.listdir(directory):
    jsonfiles.append(getJSON(os.path.join(directory,i)))

data = []
img_size = 124
mask = ['face_with_mask']
non_mask = ["face_no_mask"]
labels={'mask':0,'without mask':1}
for i in df["name"].unique():
    f = i+".json"
    for j in getJSON(os.path.join(directory,f)).get("Annotations"):
        if j["classname"] in mask:
            x,y,w,h = j["BoundingBox"]
            img = cv2.imread(os.path.join(image_directory,i),1)
            img = img[y:h,x:w]
            img = cv2.resize(img,(img_size,img_size))
            data.append([img,labels["mask"]])
        if j["classname"] in non_mask:
            x,y,w,h = j["BoundingBox"]
            img = cv2.imread(os.path.join(image_directory,i),1)
            img = img[y:h,x:w]
            img = cv2.resize(img,(img_size,img_size))    
            data.append([img,labels["without mask"]])
random.shuffle(data)

p = []
for face in data:
    if(face[1] == 0):
        p.append("Mask")
    else:
        p.append("No Mask")
sns.countplot(p)