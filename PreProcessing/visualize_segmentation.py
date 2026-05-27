import os
from PIL import Image
import cxas.visualize as cxas_vis

out_dir = r'D:\Data\Jmszxyy\test\result_246197'

print('Set of files before storing:', os.listdir(out_dir))

_ = cxas_vis.visualize_from_file(
    class_names = [
                   'posterior 1st rib',
                   'posterior 2nd rib',
                   'posterior 3rd rib',
                   'posterior 4th rib',
                   'posterior 5th rib',
                   'posterior 6th rib',
                   'posterior 7th rib',
                   'posterior 8th rib',
                   'posterior 9th rib',
                   'posterior 10th rib',
                   'posterior 11th rib',
                   'anterior 1st rib',
                   'anterior 2nd rib',
                   'anterior 3rd rib',
                   'anterior 4th rib',
                   'anterior 5th rib',
                   'anterior 6th rib',
                   'anterior 7th rib',
                   'anterior 8th rib',
                   'anterior 9th rib',
                   'anterior 10th rib',
                   'anterior 11th rib',
                   'clavicles',
                   'spine'
                   ],
    img_path = r'D:\Data\Jmszxyy\骨松四分类\Dataset\茂名市人民医院\Original\962517.png',
    label_path = r'F:\CAXS_Predicts\茂名市人民医院\962517.npy',
    img_size = 512,
    cat      = True,
    axis     = 1,
    do_store = True,
    out_dir  = out_dir,
)

print('Set of files after storing:',os.listdir(out_dir))

Image.open(os.path.join(out_dir, os.listdir(out_dir)[0]))
