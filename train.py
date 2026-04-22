from tensorflow.keras.preprocessing.image import ImageDataGenerator 
from model import build_model 
import json 
gen = ImageDataGenerator(rescale=1./255) 
train = gen.flow_from_directory( 
   "dataset/train", 
    target_size=(128,128), 
    color_mode="grayscale", 
    class_mode="categorical" 
) 
# save class labels 
with open("class_labels.json", "w") as f: 
    json.dump(train.class_indices, f) 
print("Class indices:", train.class_indices) 
model = build_model() 
model.fit(train, epochs=8) 
model.save("sar_model.h5")