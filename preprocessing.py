import os
import shutil
from scipy.io import loadmat
from tqdm import tqdm

img_dir='./Flower102/jpg/'
label_dir='./Flower102/imagelabels.mat'
setid_dir='./Flower102/setid.mat'

output_dir='./flower102_processed/'

labels=loadmat(label_dir)['labels'][0]
setid=loadmat(setid_dir)

train_id=setid['trnid'][0]
val_id=setid['valid'][0]
test_id=setid['tstid'][0]

print("length of train id:", len(train_id))
print("length of validation id:", len(val_id))
print("length of test id:", len(test_id))

for spilt in ['train','val','test']:
    os.makedirs(os.path.join(output_dir, spilt), exist_ok=True)

def organize_data(image_id,split_name):
    print(f"Processing {split_name} data...")
    for img_id in tqdm(image_id):
        label=labels[img_id-1]
        img_name=f'image_{img_id:05d}.jpg'
        src_path=os.path.join(img_dir,img_name)
        class_folder=os.path.join(output_dir,split_name,str(label))
        os.makedirs(class_folder,exist_ok=True)
        dst_path=os.path.join(class_folder,img_name)
        shutil.copy2(src_path,dst_path)

organize_data(train_id,'train')
organize_data(val_id,'val')
organize_data(test_id,'test')

print("Data preprocessing completed. Organized data is saved in the 'flower102_processed' directory.")


