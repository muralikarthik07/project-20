from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense 
def build_model(): 
    model = Sequential([ 
      Conv2D(32,(3,3),activation='relu',input_shape=(128,128,1)), 
      MaxPooling2D(), 

      Conv2D(64,(3,3),activation='relu'), 
      MaxPooling2D(), 
      Flatten(), 
      Dense(128,activation='relu'), 
      Dense(4,activation='softmax')  
    ]) 
    model.compile(optimizer='adam', 
        loss='categorical_crossentropy', 
        metrics=['accuracy']) 
    return model