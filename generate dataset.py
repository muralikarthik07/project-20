import cv2, os, numpy as np 
classes = ["urban","forest","barren","flooded"] 
def create_image(label): 

    img = np.random.randint(0,255,(128,128),dtype=np.uint8) 
    if label=="urban": 
        cv2.rectangle(img,(30,30),(90,90),255,-1) 
    elif label=="forest": 
        cv2.circle(img,(64,64),30,200,-1) 

    elif label=="flooded":

       img = cv2.GaussianBlur(img,(21,21),0) 
    return img 
    for split in ["train","test"]: 
        for cls in classes: 
           path=f"dataset/{split}/{cls}" 
           os.makedirs(path,exist_ok=True) 
        for i in range(50): 
            cv2.imwrite(f"{path}/{i}.png",create_image(cls))